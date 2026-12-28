import asyncio
import logging
import datetime
import re
from typing import Optional, List, Dict, Any, Union
from fastapi import APIRouter, Request, HTTPException, Query, BackgroundTasks, Depends
from pydantic import BaseModel, Field

from app.infrastructure.cache import get_cached_value, set_cached_value
from app.infrastructure.limiter import limiter
from app.services.weather.weather_service import get_weather_service
from app.services.prediction.neural_network import get_prediction_manager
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
    detect_start_list_fis_codes_for_event,
)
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


@router.get("/start-list")
@limiter.limit("60/minute")
async def get_official_start_list(
    request: Request,
    hill_place: str = Query(..., description="Nazwa miejscowości skoczni"),
    date: str = Query(..., description="Data konkursu w formacie YYYY-MM-DD"),
    competition_type: str = Query("WC", description="Kategoria zawodów (WC, GP, COC, FC)"),
):
    """
    Zwraca oficjalną listę startową FIS (PDF), jeśli została opublikowana dla danego konkursu.
    Gdy brak PDF zwraca found=false, count=0, athletes=[] (bez błędu 404).
    """
    db = request.app.database
    detected_codes, detected_src = await detect_start_list_fis_codes_for_event(
        db,
        hill_place=hill_place,
        target_date_str=date,
        competition_type=(competition_type or "WC").upper().strip(),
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
    is_coc = target_cat == "COC"
    manager = get_prediction_manager()
    wc_set = manager.feature_extractor.wc_athletes_fis

    pk_prices_map = await fetch_pk_prices_map(db) if is_coc else {}

    # Znajdź zawodników, którzy zdobyli punkty (TOP 30) w bieżącym sezonie zimowym
    scored_set = set()
    try:
        cursor_lat = db["sessions"].find({"date": {"$ne": None}}).sort("date", -1).limit(1)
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
                {"results_data.results": 1},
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

    athletes = await db["athletes"].find({"status": "Active"}).sort("full_name", 1).to_list(1500)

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
        cursor = db["sessions"].find(weekend_query).sort([("date", 1), ("time", 1)])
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

    # 4. Pobierz skoczków z bazy (z uwzględnieniem oficjalnej listy startowej PDF, jeśli została opublikowana)
    athletes_col = db["athletes"]
    athletes = []
    start_list_applied = False
    start_list_source = ""

    effective_fis_codes = list(payload.fis_codes) if payload.fis_codes else []
    if not effective_fis_codes and payload.use_official_start_list:
        detected_codes, detected_src = await detect_start_list_fis_codes_for_event(
            db,
            hill_place=payload.hill_place,
            target_date_str=target_date_str,
            competition_type=payload.competition_type or "WC",
            hill_type=payload.hill_type or "LARGE",
        )
        if detected_codes:
            effective_fis_codes = detected_codes
            start_list_applied = True
            start_list_source = detected_src

    # Jeśli kwalifikacje (QUA) już się odbyły, nigdy nie wpuszczaj do prognozy konkursu
    # zawodnika, który odpadł w kwalifikacjach (np. >50 na dużej/normalnej lub >40 na mamucie).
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
                if filtered:
                    effective_fis_codes = filtered
            else:
                effective_fis_codes = qua_codes
            if not start_list_applied:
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
    manager = get_prediction_manager()
    retrain_state = await get_model_retrain_state(getattr(request.app, "database", None))
    return {
        "is_trained": manager.is_trained,
        "model_path": str(manager.model is not None),
        "metadata": manager.metadata,
        "training_status": manager.get_training_status(),
        "tracked_athletes_count": len(manager.feature_extractor.athlete_history),
        "wc_athletes_count": len(manager.feature_extractor.wc_athletes_fis),
        **retrain_state,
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
    return get_walk_forward_backtester().get_status()


@router.post("/backtest/start")
@limiter.limit("5/minute")
async def trigger_backtest(
    request: Request,
    background_tasks: BackgroundTasks,
    admin: dict = Depends(require_role(Role.ADMIN))
):
    """Uruchamia kroczącą walidację historyczną Walk-Forward po sezonach (wymaga uprawnień ADMIN)."""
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
    return get_auto_tuner_manager().get_status()


@router.post("/autotune/start")
@limiter.limit("5/minute")
async def trigger_autotune(
    request: Request,
    background_tasks: BackgroundTasks,
    admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Uruchamia automatyczne 2-etapowe strojenie parametrów z walidacją holdout i zapisem w MongoDB."""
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
