import asyncio
import logging
import datetime
import re
from typing import Optional, List, Dict, Any, Union
from fastapi import APIRouter, Request, HTTPException, Query, BackgroundTasks, Depends
from pydantic import BaseModel, Field

from app.infrastructure.cache import clear_cache, get_cached_value, set_cached_value
from app.infrastructure.limiter import limiter
from app.services.weather.weather_service import get_weather_service
from app.services.prediction.ml_storage import (
    ensure_ml_reports_loaded,
    ensure_nn_artifacts_loaded,
)
from app.services.prediction.neural_network import (
    get_prediction_manager,
    is_torch_available,
)
from app.services.prediction.backtester import get_walk_forward_backtester
from app.services.prediction.auto_tuner import get_auto_tuner_manager
from app.services.prediction.hyperparams_service import (
    get_active_hyperparams_bundle,
    get_hyperparams_history,
    load_active_hyperparams_from_db,
    reset_hyperparams_to_default,
)
from app.services.prediction.prediction_config import WEEKEND_LOOKBACK_DAYS
from app.services.prediction.calendar_service import get_next_upcoming_competition
from app.services.prediction.retrain_state import clear_model_needs_retrain, get_model_retrain_state
from app.services.prediction.start_list_service import (
    detect_qualified_fis_codes_from_qua,
)
from app.services.competition_metadata import is_generic_tour_place
from app.services.season_utils import get_current_fis_season_code
from app.services.prediction.pk_gem import (
    build_fc_gem_profile,
    fetch_fc_gem_stats_map,
    fetch_pk_discipline_cards_map,
    fetch_pk_prices_map,
)
from app.auth import require_role
from app.services.auth_service import Role
from app.services.scrapers.sync_coordinator import (
    get_sync_coordinator,
    run_in_ml_executor,
    run_in_scraper_executor,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/prediction",
    tags=["Prediction"],
    dependencies=[Depends(require_role(Role.USER_PRO, Role.ADMIN))]
)


# --- MODELE PYDANTIC ---

class WeatherPayload(BaseModel):
    temperature: float = -2.0
    wind_speed: float = 1.5
    wind_direction: float = 180.0
    wind_gusts: float = 2.5
    surface_pressure: float = 960.0
    relative_humidity: float = 75.0
    precipitation: float = 0.0
    headwind_component: float = 0.5
    wind_trend_slope: Optional[float] = 0.0
    wind_volatility_index: Optional[float] = None
    temperature_drift: Optional[float] = 0.0
    direction_shift: Optional[float] = 0.0


class PredictionRequest(BaseModel):
    hill_place: str
    hill_size: float = 130.0
    hill_type: str = "LARGE"  # NORMAL, LARGE, FLYING
    hill_id: Optional[str] = None
    competition_type: Optional[str] = "WC"  # WC, GP, COC, FC
    date: Optional[str] = None
    time: Optional[str] = "15:00"
    weather: Optional[WeatherPayload] = None
    fis_codes: Optional[List[Union[int, str]]] = Field(default=None, max_length=500)  # Własna lista startowa (jeśli podano)
    use_official_start_list: bool = True
    num_simulations: int = Field(default=100, ge=10, le=400)


# --- ENDPOINTY ---

@router.get("/next-competition")
@limiter.limit("60/minute")
async def get_next_competition(
    request: Request,
    category: str = Query("WC", description="Kategoria zawodów (WC, GP, COC)"),
    gender: str = Query("M", description="Płeć (M lub W)"),
    force_refresh: bool = Query(False, description="Wymuś pobranie z serwerów FIS")
):
    """
    Automatycznie wykrywa i podpowiada najbliższe nadchodzące zawody (np. Ruka, Wisła)
    wraz z datą, godziną, parametrami skoczni i statusem kwalifikacji na bazie kalendarza FIS.
    """
    db = request.app.database
    return await get_next_upcoming_competition(db, target_category=category, gender=gender, force_refresh=force_refresh)


async def _get_weather_cached_async(place: str, date_str: Optional[str], time_str: Optional[str]) -> Dict[str, Any]:
    cache_key = f"weather_{(place or '').strip().lower()}_{date_str or ''}_{time_str or '15:00'}"
    cached = get_cached_value("short", cache_key)
    if cached is not None:
        return cached
    ws = get_weather_service()
    res = await run_in_scraper_executor(ws.get_weather, place, date_str=date_str, time_str=time_str)
    set_cached_value("short", cache_key, res)
    return res


@router.get("/weather")
@limiter.limit("60/minute")
async def get_hill_weather(
    request: Request,
    place: str = Query(..., description="Nazwa miejscowości skoczni (np. Zakopane, Planica)"),
    date: Optional[str] = Query(None, description="Data w formacie YYYY-MM-DD"),
    time: Optional[str] = Query("15:00", description="Godzina w formacie HH:MM")
):
    """Pobiera prognozę lub dane historyczne z darmowego API Open-Meteo (cache 1 min)."""
    return await _get_weather_cached_async(place, date, time)


_EXCLUDED_STARTLIST_STATUSES = {"DNS", "NPS", "SCR"}


def _is_team_session_doc(session_doc: Dict[str, Any]) -> bool:
    comp_type = str(session_doc.get("type") or "").strip().upper()
    title_low = str(session_doc.get("title") or "").strip().lower()
    if comp_type in {"TEAM", "MIXED", "MIXED_TEAM", "SUPER_TEAM"}:
        return True
    return any(tok in title_low for tok in ("team", "mixed", "duet", "drużyn"))


def _extract_codes_from_session_results(rows: Any) -> List[str]:
    if not isinstance(rows, list):
        return []
    out: List[str] = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        status_up = str(row.get("status") or "").strip().upper()
        if status_up in _EXCLUDED_STARTLIST_STATUSES:
            continue
        raw_fc = row.get("fis_code")
        if raw_fc is None:
            continue
        fc_str = str(raw_fc).strip()
        if not fc_str or fc_str in seen:
            continue
        seen.add(fc_str)
        out.append(fc_str)
    return out


async def list_season_startlists_from_db(
    db,
    season: Optional[str] = None,
    category: str = "WC",
) -> Dict[str, Any]:
    """
    Zwraca rozegrane weekendy i konkursy z bieżącego sezonu (od najświeższego na górze)
    wraz z liczbą dostępnych aktywnych skoczków dla pełnej stawki weekendu oraz konkursu.
    """
    target_season = str(season or "").strip() or get_current_fis_season_code()
    target_cat = (category or "WC").upper().strip()

    season_vals: List[Any] = [target_season]
    if target_season.isdigit():
        season_vals.append(int(target_season))

    query: Dict[str, Any] = {
        "season": {"$in": season_vals} if len(season_vals) > 1 else target_season,
        "category_code": target_cat,
        "session_type": {"$in": ["COMPETITION", "QUA", "QUALIFICATION", "TRAINING", "TRIAL"]},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
        "results_data.results.0": {"$exists": True},
    }
    projection = {
        "_id": 1,
        "event_id": 1,
        "event_place": 1,
        "event_country": 1,
        "date": 1,
        "time": 1,
        "session_type": 1,
        "type": 1,
        "title": 1,
        "hillSize": 1,
        "hillType": 1,
        "season": 1,
        "category_code": 1,
        "results_data.results.fis_code": 1,
        "results_data.results.status": 1,
    }

    sessions = await db["sessions"].find(query, projection).sort([("date", -1), ("time", -1)]).to_list(length=500)
    if not sessions:
        return {"season": target_season, "category": target_cat, "weekends": []}

    active_docs = await db["athletes"].find(
        {"status": "Active", "isDisabled": {"$ne": True}},
        {"_id": 0, "fis_code": 1},
    ).to_list(length=3000)
    active_codes = {str(a.get("fis_code")).strip() for a in active_docs if a.get("fis_code") is not None}

    buckets: List[Dict[str, Any]] = []
    by_event_id: Dict[str, Dict[str, Any]] = {}

    for s in sessions:
        place = str(s.get("event_place") or "").strip()
        if is_generic_tour_place(place) or _is_team_session_doc(s):
            continue

        raw_codes = _extract_codes_from_session_results((s.get("results_data") or {}).get("results"))
        valid_codes = [c for c in raw_codes if c in active_codes]
        if not valid_codes:
            continue

        ev_id = str(s.get("event_id") or "").strip()
        country = str(s.get("event_country") or "").strip()
        s_date = str(s.get("date") or "").strip()[:10]
        s_time = str(s.get("time") or "").strip()
        s_type = str(s.get("session_type") or "").strip().upper()
        sid = str(s.get("_id"))

        target_bucket = None
        if ev_id and ev_id in by_event_id:
            target_bucket = by_event_id[ev_id]
        else:
            for b in buckets:
                if b["place"].lower() != place.lower():
                    continue
                if not s_date or not b["min_date"]:
                    target_bucket = b
                    break
                try:
                    d1 = datetime.date.fromisoformat(s_date)
                    d2 = datetime.date.fromisoformat(b["min_date"])
                    if abs((d1 - d2).days) <= 5:
                        target_bucket = b
                        break
                except ValueError:
                    pass

        if target_bucket is None:
            key = f"ev_{ev_id}" if ev_id else f"pl_{place.lower()}_{s_date or len(buckets)}"
            target_bucket = {
                "weekend_key": key,
                "event_id": ev_id,
                "place": place,
                "country": country,
                "min_date": s_date,
                "max_date": s_date,
                "weekend_session_id": sid,
                "_weekend_session_prio": -1,
                "_weekend_codes": set(),
                "competitions": [],
            }
            buckets.append(target_bucket)

        if ev_id:
            if not target_bucket["event_id"]:
                target_bucket["event_id"] = ev_id
            by_event_id.setdefault(ev_id, target_bucket)

        if s_date:
            if not target_bucket["min_date"] or s_date < target_bucket["min_date"]:
                target_bucket["min_date"] = s_date
            if not target_bucket["max_date"] or s_date > target_bucket["max_date"]:
                target_bucket["max_date"] = s_date
        if not target_bucket["country"] and country:
            target_bucket["country"] = country

        prio = 3 if s_type == "COMPETITION" else (2 if s_type in {"QUA", "QUALIFICATION"} else 1)
        if prio > target_bucket["_weekend_session_prio"]:
            target_bucket["_weekend_session_prio"] = prio
            target_bucket["weekend_session_id"] = sid

        target_bucket["_weekend_codes"].update(valid_codes)

        if s_type == "COMPETITION":
            target_bucket["competitions"].append({
                "session_id": sid,
                "date": s_date,
                "time": s_time,
                "title": str(s.get("title") or "Competition").strip(),
                "hill_size": s.get("hillSize"),
                "hill_type": str(s.get("hillType") or "").strip(),
                "athletes_count": len(valid_codes),
            })

    weekends_out: List[Dict[str, Any]] = []
    for b in buckets:
        comps = sorted(
            b["competitions"],
            key=lambda c: (c.get("date") or "", c.get("time") or ""),
            reverse=True,
        )
        weekends_out.append({
            "weekend_key": b["weekend_key"],
            "event_id": b["event_id"],
            "place": b["place"],
            "country": b["country"],
            "min_date": b["min_date"],
            "max_date": b["max_date"],
            "weekend_session_id": b["weekend_session_id"],
            "weekend_count": len(b["_weekend_codes"]),
            "competitions": comps,
        })

    weekends_out.sort(
        key=lambda w: (w.get("max_date") or "", w.get("min_date") or ""),
        reverse=True,
    )
    return {
        "season": target_season,
        "category": target_cat,
        "weekends": weekends_out,
    }


async def resolve_historical_startlist_codes(
    db,
    source_session_id: str,
    source_mode: str,
) -> tuple[List[str], str]:
    """
    Rozwiązuje kody FIS dla wybranej historycznej sesji konkursowej ('competition')
    lub pełnej stawki weekendu ('weekend').
    """
    mode = (source_mode or "competition").strip().lower()
    anchor_projection: Dict[str, int] = {
        "_id": 1,
        "event_place": 1,
        "date": 1,
        "category_code": 1,
        "event_id": 1,
        "title": 1,
    }
    if mode != "weekend":
        anchor_projection["results_data.results.fis_code"] = 1
        anchor_projection["results_data.results.status"] = 1

    anchor = await db["sessions"].find_one({"_id": source_session_id}, anchor_projection)
    if not anchor:
        return [], ""

    place = str(anchor.get("event_place") or "").strip()
    s_date = str(anchor.get("date") or "").strip()[:10]

    if mode == "competition":
        codes = _extract_codes_from_session_results((anchor.get("results_data") or {}).get("results"))
        if not codes:
            return [], ""
        title = str(anchor.get("title") or "").strip()
        label = f"{place} {s_date}".strip()
        if title:
            label = f"{label} · {title}"
        return codes, label

    # Tryb 'weekend': zbierz wszystkich aktywnych startujących ze wszystkich sesji weekendu
    anchor_cat = str(anchor.get("category_code") or "").strip().upper()
    ev_id = str(anchor.get("event_id") or "").strip()

    q: Dict[str, Any] = {
        "session_type": {"$in": ["COMPETITION", "QUA", "QUALIFICATION", "TRAINING", "TRIAL"]},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
        "results_data.results.0": {"$exists": True},
    }
    if anchor_cat:
        q["category_code"] = anchor_cat

    if ev_id:
        q["event_id"] = ev_id
    elif place and s_date:
        try:
            dt = datetime.date.fromisoformat(s_date)
            q["event_place"] = {"$regex": f"^{re.escape(place)}$", "$options": "i"}
            q["date"] = {
                "$gte": (dt - datetime.timedelta(days=4)).isoformat(),
                "$lte": (dt + datetime.timedelta(days=4)).isoformat(),
            }
        except ValueError:
            q["_id"] = source_session_id
    else:
        q["_id"] = source_session_id

    weekend_sessions = await db["sessions"].find(
        q,
        {
            "_id": 1,
            "date": 1,
            "time": 1,
            "type": 1,
            "title": 1,
            "event_place": 1,
            "results_data.results.fis_code": 1,
            "results_data.results.status": 1,
        },
    ).sort([("date", -1), ("time", -1)]).to_list(length=30)

    if not weekend_sessions:
        weekend_sessions = [anchor]

    merged: List[str] = []
    seen = set()
    dates: List[str] = []
    for ws in weekend_sessions:
        if _is_team_session_doc(ws):
            continue
        ws_date = str(ws.get("date") or "").strip()[:10]
        if ws_date:
            dates.append(ws_date)
        for c in _extract_codes_from_session_results((ws.get("results_data") or {}).get("results")):
            if c not in seen:
                seen.add(c)
                merged.append(c)

    if not merged:
        return [], ""

    min_d = min(dates) if dates else s_date
    max_d = max(dates) if dates else s_date
    date_span = f"{min_d}–{max_d}" if (min_d and max_d and min_d != max_d) else (min_d or s_date)
    label = f"{place} {date_span} (weekend)".strip()
    return merged, label


@router.get("/season-startlists")
@limiter.limit("60/minute")
async def get_season_startlists(
    request: Request,
    season: Optional[str] = Query(None, description="Sezon FIS (domyślnie aktualny)"),
    category: str = Query("WC", description="Kategoria zawodów (WC, GP, COC, FC)"),
):
    """Zwraca listę rozegranych weekendów i konkursów z bieżącego sezonu (od najnowszego)."""
    db = request.app.database
    return await list_season_startlists_from_db(db, season=season, category=category)


@router.get("/start-list")
@limiter.limit("60/minute")
async def get_official_start_list(
    request: Request,
    hill_place: Optional[str] = Query(None, description="Nazwa miejscowości skoczni"),
    date: Optional[str] = Query(None, description="Data konkursu w formacie YYYY-MM-DD"),
    competition_type: str = Query("WC", description="Kategoria zawodów (WC, GP, COC, FC)"),
    hill_type: str = Query("LARGE", description="Typ skoczni (NORMAL, LARGE, FLYING)"),
    source_session_id: Optional[str] = Query(None, description="ID wybranej sesji z bieżącego sezonu"),
    source_mode: str = Query("auto", description="Tryb źródła: auto | competition | weekend"),
):
    """
    Zwraca listę aktywnych zawodników dla prognozy:
    - tryb 'auto': na podstawie wyników kwalifikacji QUA (TOP 50 lub TOP 40 na mamucie),
    - tryb 'competition' / 'weekend': z wybranego historycznego konkursu lub weekendu bieżącego sezonu.
    """
    db = request.app.database
    norm_mode = (source_mode or "auto").strip().lower()
    detected_codes: List[Any] = []
    detected_src = ""

    if source_session_id and norm_mode in {"competition", "weekend"}:
        detected_codes, detected_src = await resolve_historical_startlist_codes(
            db,
            source_session_id=source_session_id,
            source_mode=norm_mode,
        )
    elif hill_place and date:
        detected_codes, detected_src = await detect_qualified_fis_codes_from_qua(
            db,
            hill_place=hill_place,
            target_date_str=date,
            competition_type=(competition_type or "WC").upper().strip(),
            hill_type=(hill_type or "LARGE").upper().strip(),
        )
    if not detected_codes:
        return {
            "found": False,
            "source_label": "",
            "count": 0,
            "athletes": [],
        }

    int_codes: List[int] = []
    str_codes: List[str] = []
    for c in detected_codes:
        try:
            int_codes.append(int(c))
        except (ValueError, TypeError):
            pass
        str_codes.append(str(c).strip())

    raw_athletes = await db["athletes"].find(
        {
            "status": "Active",
            "isDisabled": {"$ne": True},
            "$or": [
                {"fis_code": {"$in": int_codes}},
                {"fis_code": {"$in": str_codes}},
            ],
        },
        {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1, "price": 1},
    ).to_list(length=500)

    target_cat = (competition_type or "WC").upper().strip()
    is_coc = target_cat == "COC"
    pk_prices_map = await fetch_pk_prices_map(db, detected_codes) if is_coc else {}

    code_to_ath = {str(a.get("fis_code")): a for a in raw_athletes}
    ordered_athletes: List[Dict[str, Any]] = []
    seen = set()
    for c in detected_codes:
        str_c = str(c).strip()
        if str_c in seen or str_c not in code_to_ath:
            continue
        seen.add(str_c)
        ath = code_to_ath[str_c]
        price_val = pk_prices_map.get(str_c, {}).get("price") if is_coc else ath.get("price")
        ordered_athletes.append({
            "fis_code": ath.get("fis_code"),
            "full_name": ath.get("full_name") or f"#{str_c}",
            "country_code": ath.get("country_code") or "",
            "price": price_val,
            "has_price": price_val is not None,
        })

    if not ordered_athletes:
        return {
            "found": False,
            "source_label": "",
            "count": 0,
            "athletes": [],
        }

    return {
        "found": True,
        "source_label": detected_src,
        "count": len(ordered_athletes),
        "athletes": ordered_athletes,
    }


@router.get("/available-athletes")
@limiter.limit("60/minute")
async def get_available_athletes(
    request: Request,
    competition_type: str = Query("WC", description="Kategoria zawodów (WC, GP, COC, FC)"),
):
    """
    Zwraca listę aktywnych skoczków wraz z parametrem ceny (price), flagą Pucharu Świata
    oraz informacją, czy zawodnik punktował w AKTUALNYM sezonie (TOP 30 w konkursie).
    Dla `competition_type=COC` ceny i punktujący pochodzą wyłącznie z kontekstu PK (`pk_athletes_prices` + `COC`).
    """
    db = request.app.database
    target_cat = (competition_type or "WC").upper().strip()
    cache_key = f"prediction_available_athletes_{target_cat}"
    cached = get_cached_value("medium", cache_key)
    if cached is not None:
        return cached

    await ensure_nn_artifacts_loaded(db)
    is_coc = target_cat == "COC"
    manager = get_prediction_manager()
    wc_set = manager.feature_extractor.wc_athletes_fis

    pk_prices_map = await fetch_pk_prices_map(db) if is_coc else {}

    # Znajdź zawodników, którzy zdobyli punkty (TOP 30) w bieżącym sezonie zimowym
    scored_set = set()
    try:
        cursor_lat = db["sessions"].find({"date": {"$ne": None}}, {"_id": 0, "date": 1}).sort("date", -1).limit(1)
        lat_list = await cursor_lat.to_list(1)
        if lat_list:
            latest_date = str(lat_list[0].get("date") or "2026-11-22")
            season_year = int(latest_date[:4])
            month = int(latest_date[5:7]) if len(latest_date) >= 7 else 11
            winter_start = f"{season_year}-11-01" if month >= 10 else f"{season_year-1}-11-01"

            scored_query: Dict[str, Any] = {
                "date": {"$gte": winter_start},
                "session_type": "COMPETITION",
                "results_data.results": {"$exists": True, "$ne": []}
            }
            if is_coc:
                scored_query["category_code"] = "COC"

            comp_sessions = await db["sessions"].find(
                scored_query,
                {"_id": 0, "results_data.results.rank": 1, "results_data.results.fis_code": 1},
            ).to_list(100)

            for s in comp_sessions:
                for r in s.get("results_data", {}).get("results", []):
                    try:
                        if 1 <= int(r.get("rank", 999)) <= 30 and r.get("fis_code"):
                            scored_set.add(str(r["fis_code"]).strip())
                    except Exception:
                        pass
    except Exception as e:
        logger.warning(f"Błąd podczas wyliczania punktujących w bieżącym sezonie: {e}")

    athletes = await db["athletes"].find(
        {"status": "Active"},
        {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1, "price": 1},
    ).sort("full_name", 1).to_list(1500)

    result = []
    for a in athletes:
        code_str = str(a.get("fis_code", "")).strip()
        price_val = pk_prices_map.get(code_str, {}).get("price") if is_coc else a.get("price")
        result.append({
            "fis_code": a.get("fis_code"),
            "full_name": a.get("full_name"),
            "country_code": a.get("country_code", ""),
            "price": price_val,
            "has_price": price_val is not None,
            "has_wc": code_str in wc_set,
            "scored_current_season": code_str in scored_set
        })

    set_cached_value("medium", cache_key, result)
    return result


@router.post("/predict")
@limiter.limit("60/minute")
async def predict_competition(
    request: Request,
    payload: PredictionRequest
):
    """
    Generuje przewidywania sieci neuronowej:
    - Domyślnie dla skoczków z wyceną (price != None),
    - Z automatycznym wykrywaniem rozegranych serii weekendowych (kwalifikacje, treningi, wcześniejszy konkurs),
    - Z wielowymiarowymi profilami zawodników (konwersja presji, powtarzalność, afinitet skoczni).
    """
    db = request.app.database
    await ensure_nn_artifacts_loaded(db)
    manager = get_prediction_manager()

    if not manager.is_trained:
        if not manager.load_model():
            raise HTTPException(
                status_code=503,
                detail="Sieć neuronowa nie jest jeszcze wytrenowana. Uruchom trening modelu w panelu administratora."
            )

    # 1. Warunki pogodowe
    if payload.weather:
        weather_dict = payload.weather.model_dump()
    else:
        weather_dict = await _get_weather_cached_async(payload.hill_place, payload.date, payload.time)

    # 2. Data konkursu
    target_date = datetime.date.today()
    if payload.date:
        try:
            target_date = datetime.date.fromisoformat(payload.date[:10])
        except Exception:
            target_date = datetime.date.today()

    target_date_str = target_date.isoformat()
    date_minus_window_str = (target_date - datetime.timedelta(days=WEEKEND_LOOKBACK_DAYS)).isoformat()

    target_tier = (payload.competition_type or "WC").upper().strip()
    is_coc = target_tier == "COC"

    # 3. Automatyczne wykrycie sesji z bieżącego weekendu (kwalifikacje, treningi, wcześniejszy konkurs)
    weekend_sessions_info = []
    weekend_sessions = []
    try:
        clean_place = payload.hill_place.strip()
        weekend_query: Dict[str, Any] = {
            "event_place": {"$regex": f"^{re.escape(clean_place)}$", "$options": "i"},
            "date": {"$gte": date_minus_window_str, "$lte": target_date_str},
            "results_data.results": {"$exists": True, "$ne": []}
        }
        if is_coc:
            weekend_query["category_code"] = "COC"
        cursor = db["sessions"].find(weekend_query, _WEEKEND_SESSION_PROJECTION).sort([("date", 1), ("time", 1)])
        found_sessions = await cursor.to_list(25)

        # Odfiltruj ewentualną sesję tego samego konkursu o tej samej godzinie
        for s in found_sessions:
            s_time = str(s.get("time") or "")
            s_date = str(s.get("date") or "")
            # Jeśli to dokładnie ta sama godzina i data, pomiń
            if s_date == target_date_str and s_time == str(payload.time or "") and s.get("session_type") == "COMPETITION":
                continue

            weekend_sessions.append(s)
            weekend_sessions_info.append({
                "id": str(s.get("_id")),
                "date": s.get("date"),
                "time": s.get("time"),
                "type": s.get("session_type"),
                "title": s.get("title", s.get("session_type")),
                "jumpers_count": len(s.get("results_data", {}).get("results", []))
            })
    except Exception as e:
        logger.warning(f"Błąd podczas wyszukiwania sesji weekendowych: {e}")

    # 4. Pobierz skoczków z bazy (opcjonalnie zawężone wyłącznie do zakwalifikowanych z QUA)
    athletes_col = db["athletes"]
    athletes = []
    start_list_applied = False
    start_list_source = ""

    effective_fis_codes = list(payload.fis_codes) if payload.fis_codes else []

    # Jeśli kwalifikacje (QUA) już się odbyły i opcja „Tylko zakwalifikowani” jest aktywna,
    # ogranicz stawkę wyłącznie do zakwalifikowanych (TOP 50 / TOP 40 na mamucie).
    if payload.use_official_start_list:
        qua_codes, qua_label = await detect_qualified_fis_codes_from_qua(
            db,
            hill_place=payload.hill_place,
            target_date_str=target_date_str,
            competition_type=payload.competition_type or "WC",
            hill_type=payload.hill_type or "LARGE",
        )
        if qua_codes:
            qua_set = {str(c) for c in qua_codes}
            if effective_fis_codes:
                filtered = [c for c in effective_fis_codes if str(c).strip() in qua_set]
                effective_fis_codes = filtered if filtered else qua_codes
            else:
                effective_fis_codes = qua_codes
            start_list_applied = True
            start_list_source = qua_label

    pk_prices_map = await fetch_pk_prices_map(db) if is_coc else {}

    if effective_fis_codes and len(effective_fis_codes) > 0:
        int_codes = []
        str_codes = []
        for c in effective_fis_codes:
            try:
                int_codes.append(int(c))
            except ValueError:
                pass
            str_codes.append(str(c).strip())

        query = {
            "status": "Active",
            "isDisabled": {"$ne": True},
            "$or": [
                {"fis_code": {"$in": int_codes}},
                {"fis_code": {"$in": str_codes}}
            ]
        }
        raw_athletes = await athletes_col.find(query).to_list(1000)
        # Zachowaj dokładną kolejność wyjścia na belkę podaną przez użytkownika / listę startową
        code_to_ath = {str(a.get("fis_code")): a for a in raw_athletes}
        for c in effective_fis_codes:
            str_c = str(c).strip()
            if str_c in code_to_ath:
                athletes.append(code_to_ath[str_c])
    elif is_coc:
        # W trybie PK (COC) domyślną listą są aktywni skoczkowie z `pk_athletes_prices` (bez mieszania cen PŚ!)
        pk_int_codes: List[int] = []
        pk_str_codes: List[str] = []
        for str_c in pk_prices_map.keys():
            pk_str_codes.append(str_c)
            try:
                pk_int_codes.append(int(str_c))
            except ValueError:
                pass

        if pk_int_codes or pk_str_codes:
            athletes = await athletes_col.find({
                "status": "Active",
                "isDisabled": {"$ne": True},
                "$or": [
                    {"fis_code": {"$in": pk_int_codes}},
                    {"fis_code": {"$in": pk_str_codes}},
                ],
            }).to_list(1000)
            athletes.sort(key=lambda a: float(pk_prices_map.get(str(a.get("fis_code", "")).strip(), {}).get("price") or 0.0))

        # Fallback jeśli kolekcja pk_athletes_prices nie została jeszcze zasiana
        if not athletes:
            athletes = await athletes_col.find({"status": "Active", "isDisabled": {"$ne": True}}).limit(100).to_list(100)
    else:
        # Domyślnie aktywni skoczkowie z wyceną:
        # W Pucharze Świata zawodnicy o niższym rankingu/cenie skaczą na początku, a liderzy na końcu
        query = {
            "status": "Active",
            "isDisabled": {"$ne": True},
            "price": {"$ne": None}
        }
        athletes = await athletes_col.find(query).sort("price", 1).to_list(500)

        # Fallback jeśli brak wycenionych
        if not athletes:
            athletes = await athletes_col.find({"status": "Active", "isDisabled": {"$ne": True}}).limit(100).to_list(100)

    # Dla COC podpinamy wyłącznie ceny PK (nie mieszamy z cenami PŚ z kolekcji `athletes`)
    if is_coc:
        athletes = [
            {**a, "price": pk_prices_map.get(str(a.get("fis_code", "")).strip(), {}).get("price")}
            for a in athletes
        ]

    # 5. Uruchom inferencję sieci neuronowej w wątku roboczym (nie blokuje pętli asyncio)
    try:
        predictions = await run_in_ml_executor(
            manager.predict,
            athletes=athletes,
            hill_size=payload.hill_size,
            hill_type=payload.hill_type,
            place=payload.hill_place,
            weather=weather_dict,
            target_date=target_date,
            weekend_sessions=weekend_sessions,
            num_simulations=payload.num_simulations,
            target_category=target_tier,
            target_time=(payload.time or None),
        )
    except Exception as e:
        logger.exception("Błąd podczas generowania predykcji")
        raise HTTPException(status_code=500, detail="Błąd podczas generowania predykcji sieci neuronowej.")

    if is_coc and predictions:
        pred_codes = [p.get("fis_code") for p in predictions if p.get("fis_code") is not None]
        pk_cards_map, fc_gem_map = await asyncio.gather(
            fetch_pk_discipline_cards_map(db, fis_codes=pred_codes),
            fetch_fc_gem_stats_map(db, fis_codes=pred_codes, pk_prices_map=pk_prices_map),
        )
        for pred in predictions:
            code_str = str(pred.get("fis_code", "")).strip()
            pred["price"] = pk_prices_map.get(code_str, {}).get("price")
            pred["discipline_card"] = pk_cards_map.get(code_str)

            # Usuń ewentualny badge PŚ 'lower_tier_gem' ("Perełka PK"), żeby nie mieszać z trybem PK
            existing_profiles = [
                prof for prof in (pred.get("profiles") or [])
                if prof.get("code") != "lower_tier_gem"
            ]
            gem_info = fc_gem_map.get(code_str)
            is_fc_gem = bool(gem_info and gem_info.get("fc_gem"))
            pred["fc_gem"] = is_fc_gem
            if gem_info:
                pred["fc_gem_stats"] = {
                    "fc_starts": gem_info["fc_starts"],
                    "fc_top10_count": gem_info["fc_top10_count"],
                    "fc_wins": gem_info["fc_wins"],
                    "fc_best_rank": gem_info["fc_best_rank"],
                }
            if is_fc_gem and gem_info:
                existing_profiles.insert(0, build_fc_gem_profile(gem_info))
            pred["profiles"] = existing_profiles

    volatility_val = weather_dict.get("wind_volatility_index")
    if volatility_val is None:
        spd = float(weather_dict.get("wind_speed", 1.5))
        gst = float(weather_dict.get("wind_gusts", spd * 1.5))
        volatility_val = round(max(0.0, (gst - spd) / max(0.5, spd)), 2)

    response: Dict[str, Any] = {
        "hill": {
            "place": payload.hill_place,
            "size": payload.hill_size,
            "type": payload.hill_type,
            "id": payload.hill_id
        },
        "competition_type": target_tier,
        "weather": weather_dict,
        "corridor": {
            "wind_volatility_index": float(volatility_val),
            "lottery_risk_level": weather_dict.get("lottery_risk_level", "HIGH" if volatility_val >= 0.85 else ("MODERATE" if volatility_val >= 0.35 else "LOW")),
            "wind_trend_slope": float(weather_dict.get("wind_trend_slope", 0.0)),
            "temperature_drift": float(weather_dict.get("temperature_drift", 0.0)),
            "direction_shift": float(weather_dict.get("direction_shift", 0.0)),
        },
        "weekend_sessions_detected": weekend_sessions_info,
        "start_list_applied": start_list_applied,
        "start_list_count": len(athletes) if start_list_applied else 0,
        "start_list_source": start_list_source,
        "total_athletes": len(predictions),
        "predictions": predictions,
        "model_meta": manager.metadata
    }
    if is_coc:
        response["pk_prices_available"] = bool(pk_prices_map)
    return response


@router.get("/model-info")
@limiter.limit("60/minute")
async def get_model_info(request: Request):
    """Zwraca aktualny stan, postęp treningu i metryki sieci neuronowej."""
    db = getattr(request.app, "database", None)
    await ensure_nn_artifacts_loaded(db)
    manager = get_prediction_manager()
    retrain_state = await get_model_retrain_state(db)
    return {
        "is_trained": manager.is_trained,
        "model_path": str(manager.model is not None),
        "metadata": manager.metadata,
        "training_status": manager.get_training_status(),
        "tracked_athletes_count": len(manager.feature_extractor.athlete_history),
        "wc_athletes_count": len(manager.feature_extractor.wc_athletes_fis),
        **retrain_state,
    }


_WEEKEND_SESSION_PROJECTION = {
    "_id": 1,
    "raceId": 1,
    "date": 1,
    "time": 1,
    "hillSize": 1,
    "hillType": 1,
    "event_place": 1,
    "session_type": 1,
    "race_category": 1,
    "category_code": 1,
    "title": 1,
    "results_data.results.fis_code": 1,
    "results_data.results.jumps": 1,
    "results_data.results.total_points": 1,
    "results_data.results.rank": 1,
}


_SESSION_PROJECTION = {
    "_id": 1,
    "raceId": 1,
    "season": 1,
    "date": 1,
    "time": 1,
    "hillSize": 1,
    "hillType": 1,
    "event_place": 1,
    "session_type": 1,
    "race_category": 1,
    "category_code": 1,
    "results_data": 1,
    "weather": 1,
}


async def _run_retraining_task(db):
    manager = get_prediction_manager()
    coordinator = get_sync_coordinator()
    try:
        manager.training_message = "Wczytywanie aktywnych hiperparametrów z MongoDB..."
        await load_active_hyperparams_from_db(db)
        manager.training_message = "Pobieranie sesji z bazy MongoDB..."
        cursor = db["sessions"].find(
            {"results_data.results": {"$exists": True, "$ne": []}},
            _SESSION_PROJECTION,
        )
        sessions = await cursor.to_list(length=10000)
        await run_in_ml_executor(manager.train, sessions)
        from app.services.prediction.ml_storage import save_nn_artifacts_to_db
        await save_nn_artifacts_to_db(db, manager)
        await clear_model_needs_retrain(db)
        clear_cache("short")
        clear_cache("medium")
    except Exception as e:
        manager.mark_training_failed(str(e))
        logger.error(f"Błąd zadania w tle trenowania modelu: {e}")
    finally:
        coordinator.release_ml()


@router.post("/retrain")
@limiter.limit("5/minute")
async def trigger_retrain(
    request: Request,
    background_tasks: BackgroundTasks,
    admin: dict = Depends(require_role(Role.ADMIN))
):
    """Uruchamia ponowny trening sieci neuronowej w tle (wymaga uprawnień ADMIN)."""
    if not is_torch_available():
        raise HTTPException(
            status_code=409,
            detail="Trening sieci neuronowej wymaga PyTorch (requirements-ml.txt), który jest wyłączony na lekkim kontenerze produkcyjnym. Uruchom trening przez worker GitHub Actions lub lokalnie.",
        )

    manager = get_prediction_manager()
    if manager.is_training:
        raise HTTPException(status_code=409, detail="Trening sieci neuronowej jest już w toku.")

    coordinator = get_sync_coordinator()
    await coordinator.acquire_ml_or_raise_409("retrain")

    db = request.app.database
    manager.mark_training_started()
    background_tasks.add_task(_run_retraining_task, db)
    return {"message": "Trening sieci neuronowej został uruchomiony w tle."}


async def _run_backtest_task(db):
    backtester = get_walk_forward_backtester()
    coordinator = get_sync_coordinator()
    try:
        await load_active_hyperparams_from_db(db)
        backtester.message = "Pobieranie sesji historycznych do walidacji Walk-Forward..."
        cursor = db["sessions"].find(
            {"results_data.results": {"$exists": True, "$ne": []}},
            _SESSION_PROJECTION,
        )
        sessions = await cursor.to_list(length=10000)
        report = await run_in_ml_executor(backtester.run_backtest, sessions)
        from app.services.prediction.ml_storage import save_json_artifact_to_db
        await save_json_artifact_to_db(db, "backtest_results", report)
    except Exception as e:
        backtester.is_running = False
        backtester.error = str(e)
        backtester.current_stage = "error"
        backtester.message = f"Błąd backtestu: {e}"
        logger.error(f"Błąd zadania w tle Walk-Forward Backtest: {e}")
    finally:
        coordinator.release_ml()


@router.get("/backtest/status")
@limiter.limit("60/minute")
async def get_backtest_status(request: Request):
    """Zwraca bieżący postęp oraz ostatnie zapisane wyniki walidacji Walk-Forward."""
    await ensure_ml_reports_loaded(getattr(request.app, "database", None))
    return get_walk_forward_backtester().get_status()


@router.post("/backtest/start")
@limiter.limit("5/minute")
async def trigger_backtest(
    request: Request,
    background_tasks: BackgroundTasks,
    admin: dict = Depends(require_role(Role.ADMIN))
):
    """Uruchamia kroczącą walidację historyczną Walk-Forward po sezonach (wymaga uprawnień ADMIN)."""
    if not is_torch_available():
        raise HTTPException(
            status_code=409,
            detail="Walidacja Walk-Forward Backtest wymaga PyTorch (requirements-ml.txt), który jest wyłączony na lekkim kontenerze produkcyjnym. Uruchom backtest lokalnie z requirements-ml.txt.",
        )

    backtester = get_walk_forward_backtester()
    if backtester.is_running:
        raise HTTPException(status_code=409, detail="Backtest Walk-Forward jest już w toku.")

    coordinator = get_sync_coordinator()
    await coordinator.acquire_ml_or_raise_409("backtest")

    db = request.app.database
    backtester.mark_started()
    background_tasks.add_task(_run_backtest_task, db)
    return {"message": "Krocząca walidacja Walk-Forward została uruchomiona w tle."}


# --- HIPERPARAMETRY MONGODB & AUTO-TUNER ---

@router.get("/hyperparams")
@limiter.limit("60/minute")
async def get_prediction_hyperparams(request: Request):
    """Zwraca aktywne hiperparametry sieci z MongoDB oraz historię strojeń."""
    db = request.app.database
    await load_active_hyperparams_from_db(db)
    bundle = get_active_hyperparams_bundle()
    bundle["history"] = await get_hyperparams_history(db, limit=6)
    return bundle


@router.post("/hyperparams/reset")
@limiter.limit("10/minute")
async def reset_prediction_hyperparams(
    request: Request,
    admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Przywraca domyślne hiperparametry predykcji w MongoDB (wymaga ADMIN)."""
    db = request.app.database
    bundle = await reset_hyperparams_to_default(db)
    bundle["history"] = await get_hyperparams_history(db, limit=6)
    return {"message": "Przywrócono domyślne hiperparametry w MongoDB.", **bundle}


async def _run_autotune_task(db):
    tuner = get_auto_tuner_manager()
    coordinator = get_sync_coordinator()
    try:
        tuner.message = "Pobieranie sesji z MongoDB do 2-etapowego Auto-Tuningu..."
        cursor = db["sessions"].find(
            {"results_data.results": {"$exists": True, "$ne": []}},
            _SESSION_PROJECTION,
        )
        sessions = await cursor.to_list(length=10000)
        await tuner.run_job(db=db, sessions=sessions)
    except Exception as e:
        tuner.is_running = False
        tuner.error = str(e)
        tuner.stage = "error"
        tuner.message = f"Błąd Auto-Tunera: {e}"
        logger.error(f"Błąd zadania w tle Auto-Tunera: {e}")
    finally:
        coordinator.release_ml()


@router.get("/autotune/status")
@limiter.limit("60/minute")
async def get_autotune_status(request: Request):
    """Zwraca bieżący postęp oraz ostatnie wyniki 2-etapowego Auto-Tunera."""
    await ensure_ml_reports_loaded(getattr(request.app, "database", None))
    return get_auto_tuner_manager().get_status()


@router.post("/autotune/start")
@limiter.limit("5/minute")
async def trigger_autotune(
    request: Request,
    background_tasks: BackgroundTasks,
    admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Uruchamia automatyczne 2-etapowe strojenie parametrów z walidacją holdout i zapisem w MongoDB."""
    if not is_torch_available():
        raise HTTPException(
            status_code=409,
            detail="Auto-Tuning wymaga PyTorch (requirements-ml.txt), który jest wyłączony na lekkim kontenerze produkcyjnym. Uruchom Auto-Tuner lokalnie z requirements-ml.txt.",
        )

    tuner = get_auto_tuner_manager()
    if tuner.is_running:
        raise HTTPException(status_code=409, detail="Auto-Tuning sieci neuronowej jest już w toku.")

    coordinator = get_sync_coordinator()
    if coordinator.is_locked:
        raise HTTPException(
            status_code=409,
            detail=f"Trwa zadanie synchronizacji ({coordinator.active_job_name or 'scraping'}). Poczekaj przed uruchomieniem Auto-Tunera.",
        )
    await coordinator.acquire_ml_or_raise_409("autotune")

    db = request.app.database
    tuner.mark_started()
    background_tasks.add_task(_run_autotune_task, db)
    return {"message": "Uruchomiono 2-etapowy Auto-Tuning z zapisem w MongoDB."}


@router.post("/autotune/stop")
@limiter.limit("30/minute")
async def stop_autotune(
    request: Request,
    admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Bezpiecznie zatrzymuje Auto-Tuner po zakończeniu bieżącej próby."""
    tuner = get_auto_tuner_manager()
    if not tuner.is_running:
        return {"message": "Auto-Tuner nie jest obecnie uruchomiony."}
    tuner.stop()
    return {"message": "Wysłano sygnał zatrzymania Auto-Tunera."}
