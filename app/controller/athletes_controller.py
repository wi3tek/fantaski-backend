from fastapi import APIRouter, Depends, HTTPException, Query, Request
from starlette import status
from pydantic import BaseModel, Field
from typing import Optional, List, Any
from datetime import datetime, date as dt_date, timezone
import asyncio
import re

from app.auth import get_current_user, get_current_user_optional, require_role
from app.services.auth_service import Role
from app.services.season_utils import get_current_fis_season_code
from app.infrastructure.cache import get_cached_value, set_cached_value
from app.infrastructure.limiter import limiter
from app.repository.athlete_repository import AthleteRepository, get_athlete_repository
from app.services.dictionaries.dictionary_service import DictionaryService, get_dictionary_service
from app.services.recent_form import WC_TIER_CATEGORIES, fetch_recent_form_map, fetch_winter_cards_map

router = APIRouter(
    prefix="/athletes",
    tags=["Athletes"],
)


def _is_esm_connected(user: Optional[dict]) -> bool:
    """Zwraca True wyłącznie wtedy, gdy administrator przypisał użytkownikowi aktywne konto ESM."""
    if not isinstance(user, dict):
        return False
    esm = user.get("esm_integration") or {}
    return bool(esm.get("connected") and esm.get("team_id"))


def _strip_esm_price_fields(doc: dict) -> dict:
    """Usuwa pola wycen ESM z odpowiedzi katalogu skoczków dla użytkowników bez podpiętego ESM."""
    for fld in ("price", "previous_price", "price_delta", "price_updated_at", "price_history"):
        doc.pop(fld, None)
    return doc


# --- FUNKCJA POMOCNICZA ---
def subtract_years(dt: datetime, years: int) -> datetime:
    """Odejmuje lata od daty (zabezpieczenie dla 29 lutego)."""
    try:
        return dt.replace(year=dt.year - years)
    except ValueError:
        return dt.replace(year=dt.year - years, day=28)


# --- MODELE ---
ALLOWED_ATHLETE_SORT_FIELDS = {"full_name", "country_code", "birthdate", "club", "price", "fis_code"}


class AthleteSearchFilter(BaseModel):
    search_name: Optional[str] = Field(default=None, max_length=80)
    countries: Optional[List[str]] = []
    status: Optional[str] = "ACTIVE"  # Domyślnie aktywni
    seasons: Optional[List[str]] = []  # Sezony, w których skoczek startował
    categories: Optional[List[str]] = []  # Rodzaje zawodów (WC, COC, GP itd.)
    age_min: Optional[int] = Field(default=None, ge=10, le=100)
    age_max: Optional[int] = Field(default=None, ge=10, le=100)
    sort_by: Optional[str] = "full_name"  # Domyślne pole sortowania
    sort_order: int = 1  # 1 = rosnąco (A-Z), -1 = malejąco (Z-A)
    limit: int = Field(default=20, ge=1, le=100)
    skip: int = Field(default=0, ge=0)


# --- NOWE ENDPOINTY (PAGINACJA I SŁOWNIKI) ---
@router.post("/list")
@limiter.limit("90/minute")
async def get_athletes_list(
        request: Request,
        filters: AthleteSearchFilter,
        dictionaries: DictionaryService = Depends(get_dictionary_service),
        current_user: Optional[dict] = Depends(get_current_user_optional),
):
    """Pobiera przefiltrowaną, posortowaną i paginowaną listę skoczków bezpośrednio z MongoDB."""
    db = request.app.database
    query = {}

    if filters.search_name:
        query["full_name"] = {"$regex": re.escape(filters.search_name.strip()), "$options": "i"}

    if filters.countries:
        query["country_code"] = {"$in": filters.countries[:50]}

    if filters.status:
        if filters.status == "ACTIVE":
            query["status"] = "Active"
        elif filters.status == "INACTIVE":
            query["status"] = {"$ne": "Active"}

    # Filtr sezonów oraz rodzajów zawodów na bazie historii konkursów w 'sessions'
    session_match = {}
    if filters.seasons:
        session_match["season"] = {"$in": filters.seasons[:30]}
    if filters.categories:
        session_match["category_code"] = {"$in": filters.categories[:20]}

    if session_match:
        matching_fis_codes = await db["sessions"].distinct("results_data.results.fis_code", session_match)
        int_codes = set()
        for code in matching_fis_codes:
            if code is not None:
                try:
                    int_codes.add(int(code))
                except (ValueError, TypeError):
                    pass
        query["fis_code"] = {"$in": list(int_codes)}

    if filters.age_min is not None or filters.age_max is not None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        birthdate_query = {}

        if filters.age_min is not None:
            max_date = subtract_years(now, filters.age_min)
            birthdate_query["$lte"] = max_date

        if filters.age_max is not None:
            min_date = subtract_years(now, filters.age_max + 1)
            birthdate_query["$gt"] = min_date

        if birthdate_query:
            query["birthdate"] = birthdate_query

    # Szukamy, sortujemy (zależnie od tego, co kliknie użytkownik) i paginujemy
    esm_allowed = _is_esm_connected(current_user)
    sort_field = filters.sort_by if filters.sort_by in ALLOWED_ATHLETE_SORT_FIELDS else "full_name"
    if sort_field == "price" and not esm_allowed:
        sort_field = "full_name"
    sort_dir = filters.sort_order if filters.sort_order in [1, -1] else 1

    cursor = (
        db["athletes"]
        .find(query, {"price_history": 0})
        .sort(sort_field, sort_dir)
        .skip(filters.skip)
        .limit(filters.limit)
    )
    athletes = await cursor.to_list(length=filters.limit)

    page_fis_codes = [a.get("fis_code") for a in athletes if a.get("fis_code") is not None]
    recent_form_map, winter_cards_map = await asyncio.gather(
        fetch_recent_form_map(
            db,
            fis_codes=page_fis_codes,
            seasons=filters.seasons or None,
        ),
        fetch_winter_cards_map(
            db,
            fis_codes=page_fis_codes,
            seasons=filters.seasons or None,
        ),
    )

    for athlete in athletes:
        if "_id" in athlete:
            athlete["_id"] = str(athlete["_id"])
        athlete["flagUrl"] = dictionaries.get_flag_url(athlete.get("country_code"))
        if esm_allowed:
            athlete.setdefault("previous_price", None)
            athlete.setdefault("price_delta", None)
            athlete.setdefault("price_updated_at", None)
        else:
            _strip_esm_price_fields(athlete)
        code_key = str(athlete.get("fis_code") or "").strip()
        form_info = recent_form_map.get(code_key)
        athlete["recent_ranks"] = form_info["recent_ranks"] if form_info else []
        athlete["recent_form"] = form_info["recent_form"] if form_info else []
        athlete["recent_ranks_wc"] = form_info["recent_ranks_wc"] if form_info else []
        athlete["recent_form_wc"] = form_info["recent_form_wc"] if form_info else []
        athlete["discipline_card"] = winter_cards_map.get(code_key)

    return athletes


@router.get("/filters-meta")
@limiter.limit("60/minute")
async def get_athletes_filters_meta(request: Request):
    """Zwraca listę dostępnych sezonów i kategorii zawodów do filtrów w bazie skoczków (cache 5 min)."""
    cached = get_cached_value("medium", "athletes_filters_meta")
    if cached is not None:
        return cached

    db = request.app.database
    seasons = await db["sessions"].distinct("season", {"season": {"$ne": None}})
    sorted_seasons = sorted([str(s) for s in seasons if s], key=lambda x: str(x), reverse=True)

    categories = [
        {"code": "WC", "name": "Puchar Świata (PŚ)"},
        {"code": "COC", "name": "Puchar Kontynentalny (CoC)"},
        {"code": "GP", "name": "Letnie Grand Prix (LGP)"},
        {"code": "FC", "name": "FIS Cup"},
        {"code": "OWG", "name": "Igrzyska Olimpijskie (IO)"},
        {"code": "SFWC", "name": "MŚ w Lotach (MŚwL)"},
        {"code": "WSC", "name": "Mistrzostwa Świata (MŚ)"},
        {"code": "WJC", "name": "MŚ Juniorów (MŚJ)"},
    ]

    result = {
        "seasons": sorted_seasons,
        "categories": categories
    }
    set_cached_value("medium", "athletes_filters_meta", result)
    return result


@router.get("/countries")
@limiter.limit("120/minute")
async def get_countries(request: Request):
    """Zwraca listę krajów ze słownika załadowanego w main.py."""
    countries_dict = request.app.state.dicts.get("countries", {})
    result = [{"code": k, "name": v.get("pl", k)} for k, v in countries_dict.items()]
    return sorted(result, key=lambda x: x["name"])


# --- STARE ENDPOINTY (Zachowane dla kompatybilności repozytorium) ---
@router.get("/find")
@limiter.limit("60/minute")
async def find_athlete(
        request: Request,
        fis_code: int,
        repo: AthleteRepository = Depends(get_athlete_repository),
        dictionaries: DictionaryService = Depends(get_dictionary_service),
        current_user: Optional[dict] = Depends(get_current_user_optional),
):
    athlete = await repo.find_by_fis_code(fis_code)

    if not athlete:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Nie znaleziono zawodnika o fis_code: {fis_code}"
        )

    athlete["flag"] = dictionaries.get_flag_url(athlete.get("country_code"))
    if not _is_esm_connected(current_user):
        _strip_esm_price_fields(athlete)
    return athlete


@router.get("/all")
@limiter.limit("30/minute")
async def get_all_athletes(
        request: Request,
        limit: int = Query(default=200, ge=1, le=500),
        repo: AthleteRepository = Depends(get_athlete_repository),
        dictionaries: DictionaryService = Depends(get_dictionary_service),
        current_user: Optional[dict] = Depends(get_current_user_optional),
):
    athletes = await repo.find_all(limit=limit)  # type: ignore
    esm_allowed = _is_esm_connected(current_user)
    for athlete in athletes:
        athlete["flagUrl"] = dictionaries.get_flag_url(athlete.get("country_code"))
        if not esm_allowed:
            _strip_esm_price_fields(athlete)
    return athletes


@router.get("/names")
@limiter.limit("60/minute")
async def get_names(request: Request, repo: AthleteRepository = Depends(get_athlete_repository)):
    return await repo.get_all_names()


@router.get("/{fis_code}/stats")
@limiter.limit("60/minute")
async def get_athlete_stats(
    fis_code: int,
    request: Request,
    dictionaries: DictionaryService = Depends(get_dictionary_service)
):
    """
    Pobiera zaawansowane statystyki kariery zawodnika:
    - Podsumowanie (zwycięstwa, podia, top 10, starty)
    - Formę na poszczególnych rodzajach skoczni (Mamucie / Duże / Normalne)
    - Ostatnie występy
    """
    from app.services.athlete_service import get_athlete_full_metrics
    db = request.app.database
    metrics = await get_athlete_full_metrics(db, fis_code, dictionaries)
    if not metrics:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Nie znaleziono zawodnika o fis_code: {fis_code}"
        )
    return metrics


def _parse_utc_datetime(raw: Any) -> Optional[datetime]:
    """Konwertuje datetime lub ISO string do timezone-aware UTC datetime."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
            dt = datetime.fromisoformat(normalized)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            try:
                dt = datetime.strptime(text[:10], "%Y-%m-%d")
                return dt.replace(tzinfo=timezone.utc)
            except ValueError:
                return None
    return None


@router.get("/{fis_code}/price-history")
@limiter.limit("60/minute")
async def get_athlete_price_history(
    fis_code: int,
    request: Request,
    season: Optional[str] = Query(default=None, max_length=20),
    user: dict = Depends(get_current_user),
):
    """
    Zwraca połączoną i zdeduplikowaną historię cen ESM skoczka (wyłącznie dla kont podpiętych do ESM przez admina):
    1) `esm_price_snapshots` (source="snapshot", priorytet przy tej samej dacie/sesji)
    2) `athletes.price_history` (source="legacy", uzupełnia starsze wpisy sprzed E5)
    """
    if not _is_esm_connected(user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Brak dostępu do danych ESM.",
        )
    db = request.app.database
    season_filter = season.strip() if season and season.strip() else None

    athlete = await db["athletes"].find_one(
        {"fis_code": fis_code},
        {"_id": 0, "fis_code": 1, "full_name": 1, "price": 1, "price_history": 1},
    )
    if not athlete:
        return {
            "fis_code": fis_code,
            "season": season_filter,
            "seasons": [],
            "summary": None,
            "points": [],
        }

    # 1) Snapshoty z Etapu 5 (bezstratne, priorytetowe)
    snap_cursor = db["esm_price_snapshots"].find(
        {"fis_code": fis_code},
        {
            "_id": 0,
            "captured_at": 1,
            "season": 1,
            "price": 1,
            "previous_price": 1,
            "delta": 1,
            "pct_change": 1,
            "is_injured": 1,
            "is_disabled": 1,
            "context_session_id": 1,
        },
    ).sort("captured_at", 1)
    snap_docs = await snap_cursor.to_list(length=5000)

    merged: list[dict] = []
    snap_session_price_keys: set[tuple[str, float]] = set()
    snap_day_price_keys: set[tuple[str, float]] = set()
    snap_ts_price: list[tuple[float, float]] = []

    for doc in snap_docs:
        dt = _parse_utc_datetime(doc.get("captured_at"))
        price_raw = doc.get("price")
        if dt is None or price_raw is None:
            continue
        try:
            price = round(float(price_raw), 2)
        except (TypeError, ValueError):
            continue

        prev_raw = doc.get("previous_price")
        prev_price = None
        if prev_raw is not None:
            try:
                prev_price = round(float(prev_raw), 2)
            except (TypeError, ValueError):
                prev_price = None

        delta_raw = doc.get("delta")
        delta = None
        if delta_raw is not None:
            try:
                delta = round(float(delta_raw), 2)
            except (TypeError, ValueError):
                delta = None

        pct_raw = doc.get("pct_change")
        pct_change = None
        if pct_raw is not None:
            try:
                pct_change = round(float(pct_raw), 4)
            except (TypeError, ValueError):
                pct_change = None

        sid = str(doc["context_session_id"]).strip() if doc.get("context_session_id") else None
        day_key = dt.strftime("%Y-%m-%d")
        if sid:
            snap_session_price_keys.add((sid, price))
        snap_day_price_keys.add((day_key, price))
        snap_ts_price.append((dt.timestamp(), price))

        merged.append({
            "_dt": dt,
            "_session_id": sid,
            "date": dt.isoformat(),
            "price": price,
            "previous_price": prev_price,
            "delta": delta,
            "pct_change": pct_change,
            "season": str(doc["season"]).strip() if doc.get("season") else None,
            "source": "snapshot",
            "is_injured": bool(doc.get("is_injured", False)),
            "is_disabled": bool(doc.get("is_disabled", False)),
        })

    # 2) Starsze wpisy z athletes.price_history (source="legacy"), zdeduplikowane względem snapshotów
    legacy_entries = athlete.get("price_history") or []
    for entry in legacy_entries:
        if not isinstance(entry, dict):
            continue
        dt = _parse_utc_datetime(entry.get("date"))
        price_raw = entry.get("price")
        if dt is None or price_raw is None:
            continue
        try:
            price = round(float(price_raw), 2)
        except (TypeError, ValueError):
            continue

        sid = str(entry["session_id"]).strip() if entry.get("session_id") else None
        day_key = dt.strftime("%Y-%m-%d")
        ts = dt.timestamp()

        # Pomijamy legacy, jeśli pokrywa się ze snapshotem (ta sama sesja/dzień lub ±120s i ta sama cena)
        if sid and (sid, price) in snap_session_price_keys:
            continue
        if (day_key, price) in snap_day_price_keys:
            continue
        if any(abs(ts - s_ts) <= 120.0 and s_price == price for s_ts, s_price in snap_ts_price):
            continue

        merged.append({
            "_dt": dt,
            "_session_id": sid,
            "date": dt.isoformat(),
            "price": price,
            "previous_price": None,
            "delta": None,
            "pct_change": None,
            "season": None,
            "source": "legacy",
            "is_injured": False,
            "is_disabled": False,
        })

    if not merged:
        return {
            "fis_code": fis_code,
            "season": season_filter,
            "seasons": [],
            "summary": None,
            "points": [],
        }

    # Sortowanie rosnąco po dacie UTC; przy identycznym znaczniku czasu priorytet ma snapshot
    merged.sort(key=lambda item: (item["_dt"], 0 if item["source"] == "snapshot" else 1))

    # 3) Jedno zapytanie $in o lekkie metadane sesji (event_place, date, session_type, season, rank skoczka)
    session_ids = sorted({item["_session_id"] for item in merged if item.get("_session_id")})
    session_meta_map: dict[str, dict] = {}
    if session_ids:
        sess_cursor = db["sessions"].find(
            {"_id": {"$in": session_ids}},
            {
                "_id": 1,
                "event_place": 1,
                "date": 1,
                "session_type": 1,
                "season": 1,
                "results_data.results": {
                    "$elemMatch": {"fis_code": {"$in": [fis_code, str(fis_code)]}}
                },
            },
        )
        sess_docs = await sess_cursor.to_list(length=len(session_ids))
        for s_doc in sess_docs:
            s_id = str(s_doc.get("_id") or "")
            if not s_id:
                continue
            rank_val = None
            results_list = (s_doc.get("results_data") or {}).get("results") or []
            for row in results_list:
                if not isinstance(row, dict):
                    continue
                row_code = row.get("fis_code")
                if row_code is not None and str(row_code) == str(fis_code):
                    rank_val = row.get("rank")
                    break
            session_meta_map[s_id] = {
                "event_place": s_doc.get("event_place"),
                "event_date": s_doc.get("date"),
                "session_type": s_doc.get("session_type"),
                "season": str(s_doc["season"]).strip() if s_doc.get("season") else None,
                "rank": rank_val,
            }

    # 4) Uzupełnienie metadanych sesji, sezonu oraz brakujących previous_price / delta / pct_change
    all_points: list[dict] = []
    available_seasons_set: set[str] = set()
    prev_seen_price: Optional[float] = None

    for item in merged:
        sid = item.get("_session_id")
        meta = session_meta_map.get(sid) if sid else None

        resolved_season = item.get("season") or (meta.get("season") if meta else None)
        if not resolved_season:
            resolved_season = get_current_fis_season_code(item["_dt"].date())
        available_seasons_set.add(resolved_season)

        price = item["price"]
        prev_price = item["previous_price"]
        delta = item["delta"]
        pct_change = item["pct_change"]

        if prev_price is None and prev_seen_price is not None:
            prev_price = prev_seen_price
        if delta is None and prev_price is not None:
            delta = round(price - prev_price, 2)
        if pct_change is None and delta is not None and prev_price not in (None, 0):
            pct_change = round((delta / prev_price) * 100.0, 4)

        prev_seen_price = price

        all_points.append({
            "date": item["date"],
            "price": price,
            "previous_price": prev_price,
            "delta": delta,
            "pct_change": pct_change,
            "season": resolved_season,
            "source": item["source"],
            "is_injured": item["is_injured"],
            "is_disabled": item["is_disabled"],
            "event_place": meta.get("event_place") if meta else None,
            "event_date": meta.get("event_date") if meta else None,
            "rank": meta.get("rank") if meta else None,
        })

    available_seasons = sorted(available_seasons_set, reverse=True)
    points = (
        [p for p in all_points if p["season"] == season_filter]
        if season_filter
        else all_points
    )

    if not points:
        return {
            "fis_code": fis_code,
            "season": season_filter,
            "seasons": available_seasons,
            "summary": None,
            "points": [],
        }

    prices = [p["price"] for p in points]
    start_price = prices[0]
    current_price = prices[-1]
    min_price = min(prices)
    max_price = max(prices)
    total_delta = round(current_price - start_price, 2)
    changes_count = sum(1 for p in points if p["delta"] is not None and p["delta"] != 0)

    summary = {
        "start_price": start_price,
        "current_price": current_price,
        "min_price": min_price,
        "max_price": max_price,
        "total_delta": total_delta,
        "changes_count": changes_count,
        "seasons": available_seasons,
    }

    return {
        "fis_code": fis_code,
        "season": season_filter,
        "seasons": available_seasons,
        "summary": summary,
        "points": points,
    }


async def _is_active_athlete(db, fis_code: int) -> bool:
    """Sprawdza, czy zawodnik istnieje i ma status Active (nie jest wyłączony)."""
    athlete = await db["athletes"].find_one(
        {"fis_code": fis_code},
        {"_id": 0, "status": 1, "isDisabled": 1},
    )
    if not athlete:
        return False
    return athlete.get("status") == "Active" and athlete.get("isDisabled") is not True


PROFILE_MIN_STARTS_PER_TIER = 3


async def _count_tier_season_starts(db, fis_code: int) -> dict[tuple[str, str], int]:
    """Zlicza oficjalne starty indywidualne COMPETITION zawodnika w podziale na (cykl, sezon)."""
    docs = await db["sessions"].find(
        {
            "session_type": "COMPETITION",
            "category_code": {"$in": list(WC_TIER_CATEGORIES) + ["COC", "FC"]},
            "type": {"$ne": "TEAM"},
            "gender": {"$ne": "W"},
            "is_cancelled": {"$ne": True},
            "results_status": {"$ne": "PROVISIONAL"},
            "results_data.results.fis_code": {"$in": [fis_code, str(fis_code)]},
        },
        {
            "_id": 1,
            "season": 1,
            "category_code": 1,
            "type": 1,
            "gender": 1,
            "title": 1,
            "is_cancelled": 1,
            "results_data.is_cancelled": 1,
        },
    ).to_list(length=2000)

    counts: dict[tuple[str, str], int] = {}
    for doc in docs:
        if doc.get("is_cancelled") is True or (doc.get("results_data") or {}).get("is_cancelled") is True:
            continue
        if str(doc.get("type") or "").strip().upper() == "TEAM":
            continue
        if str(doc.get("gender") or "").strip().upper() == "W":
            continue
        title_low = str(doc.get("title") or "").strip().lower()
        if "team" in title_low or "super team" in title_low or "duet" in title_low:
            continue
        cat = str(doc.get("category_code") or "").strip().upper()
        if cat in WC_TIER_CATEGORIES:
            tier = "WC"
        elif cat == "COC":
            tier = "COC"
        elif cat == "FC":
            tier = "FC"
        else:
            continue
        season_str = str(doc.get("season") or "").strip()
        if not season_str:
            continue
        key = (tier, season_str)
        counts[key] = counts.get(key, 0) + 1
    return counts


async def _finalize_engine_points(
    db,
    merged: list[dict],
    season_filter: Optional[str],
    has_participation: bool,
    eligible_seasons: Optional[set[str]] = None,
) -> dict:
    """Wspólny formatter i deduplikator punktów historii cen dla cykli WC/COC/FC."""
    if not merged or not has_participation:
        return {
            "has_history": False,
            "seasons": [],
            "summary": None,
            "points": [],
        }

    session_ids_to_lookup = {
        str(item["_session_id"]) for item in merged if item.get("_session_id")
    }
    session_meta: dict[str, dict] = {}
    if session_ids_to_lookup:
        s_docs = await db["sessions"].find(
            {"_id": {"$in": list(session_ids_to_lookup)}},
            {"_id": 1, "season": 1, "event_place": 1, "date": 1},
        ).to_list(length=len(session_ids_to_lookup) + 5)
        for s in s_docs:
            session_meta[str(s["_id"])] = {
                "season": str(s.get("season") or "").strip() or None,
                "event_place": s.get("event_place"),
                "event_date": str(s.get("date") or "")[:10] or None,
            }

    merged.sort(
        key=lambda x: (
            x.get("event_date") or x["date"][:10],
            0 if x["source"] == "seed" else 1,
            x["_dt"],
        )
    )

    all_points: list[dict] = []
    seasons_set: set[str] = set()
    prev_seen: Optional[float] = None
    for item in merged:
        meta = session_meta.get(item["_session_id"]) if item.get("_session_id") else None
        ev_date = item.get("event_date") or (meta.get("event_date") if meta else None)
        resolved_season = item.get("season") or (meta.get("season") if meta else None)
        if not resolved_season:
            try:
                d_obj = dt_date.fromisoformat(ev_date) if ev_date else item["_dt"].date()
            except ValueError:
                d_obj = item["_dt"].date()
            resolved_season = get_current_fis_season_code(d_obj)

        if eligible_seasons is not None and resolved_season not in eligible_seasons:
            continue

        seasons_set.add(resolved_season)

        price = item["price"]
        prev_price = item["previous_price"] if item["previous_price"] is not None else prev_seen
        delta = (
            item["delta"]
            if item["delta"] is not None
            else (round(price - prev_price, 2) if prev_price is not None else 0.0)
        )
        prev_seen = price

        all_points.append({
            "date": item["date"],
            "event_date": ev_date,
            "event_place": item.get("event_place") or (meta.get("event_place") if meta else None),
            "source": item["source"],
            "session_id": item.get("_session_id"),
            "season": resolved_season,
            "price": price,
            "previous_price": prev_price,
            "delta": delta,
            "actual_pts": item.get("actual_pts"),
            "expected_pts": item.get("expected_pts"),
        })

    if not all_points:
        return {
            "has_history": False,
            "seasons": [],
            "summary": None,
            "points": [],
        }

    available_seasons = sorted(seasons_set, reverse=True)
    points = (
        [p for p in all_points if p["season"] == season_filter]
        if season_filter
        else all_points
    )
    if not points:
        return {
            "has_history": True,
            "seasons": available_seasons,
            "summary": None,
            "points": [],
        }

    prices = [p["price"] for p in points]
    summary = {
        "start_price": prices[0],
        "current_price": prices[-1],
        "min_price": min(prices),
        "max_price": max(prices),
        "total_delta": round(prices[-1] - prices[0], 2),
        "changes_count": sum(1 for p in points if p["delta"] is not None and p["delta"] != 0),
        "seasons": available_seasons,
    }
    return {
        "has_history": True,
        "seasons": available_seasons,
        "summary": summary,
        "points": points,
    }


def _collect_merged_tier_entries(
    ph_docs: list[dict],
    price_doc: Optional[dict],
) -> list[dict]:
    """Łączy wpisy z kolekcji historii konkursowej i zagnieżdżonej tablicy `price_history`."""
    merged: list[dict] = []
    seen_session_ids: set[str] = set()

    for doc in ph_docs:
        sid = str(doc.get("session_id") or "").strip()
        if sid:
            seen_session_ids.add(sid)
        dt = _parse_utc_datetime(doc.get("updated_at")) or _parse_utc_datetime(doc.get("date"))
        price_raw = doc.get("price")
        if dt is None or price_raw is None:
            continue
        merged.append({
            "_dt": dt,
            "_session_id": sid or None,
            "date": dt.isoformat(),
            "event_date": str(doc.get("date") or "")[:10] or None,
            "event_place": doc.get("event_place") or None,
            "season": str(doc.get("season") or "").strip() or None,
            "source": "competition",
            "price": round(float(price_raw), 2),
            "previous_price": round(float(doc["previous_price"]), 2) if doc.get("previous_price") is not None else None,
            "delta": round(float(doc["delta"]), 2) if doc.get("delta") is not None else None,
            "actual_pts": doc.get("actual_pts"),
            "expected_pts": doc.get("expected_pts"),
        })

    if price_doc and isinstance(price_doc.get("price_history"), list):
        for entry in price_doc["price_history"]:
            if not isinstance(entry, dict):
                continue
            sid = str(entry.get("session_id") or "").strip()
            if sid and sid in seen_session_ids:
                continue
            dt = _parse_utc_datetime(entry.get("updated_at")) or _parse_utc_datetime(entry.get("date"))
            price_raw = entry.get("price")
            if dt is None or price_raw is None:
                continue
            merged.append({
                "_dt": dt,
                "_session_id": sid or None,
                "date": dt.isoformat(),
                "event_date": str(entry.get("date") or "")[:10] or None,
                "event_place": entry.get("event_place") or None,
                "season": str(entry.get("season") or "").strip() or None,
                "source": str(entry.get("source") or "seed"),
                "price": round(float(price_raw), 2),
                "previous_price": round(float(entry["previous_price"]), 2) if entry.get("previous_price") is not None else None,
                "delta": round(float(entry["delta"]), 2) if entry.get("delta") is not None else None,
                "actual_pts": entry.get("actual_pts"),
                "expected_pts": entry.get("expected_pts"),
            })
    return merged


async def _load_tier_price_series(
    db,
    fis_code: int,
    tier: str,
    season_filter: Optional[str],
    eligible_seasons: Optional[set[str]] = None,
) -> dict:
    """Ładuje historię cen dla wybranego cyklu (`COC`, `WC`, `FC`) i weryfikuje starty w tym cyklu."""
    clean_tier = tier.upper()
    if eligible_seasons is not None and not eligible_seasons:
        return {
            "has_history": False,
            "seasons": [],
            "summary": None,
            "points": [],
        }

    if clean_tier == "COC":
        cats: Any = "COC"
        tier_price_doc, tier_ph_docs, pk_price_doc, pk_ph_docs, participation = await asyncio.gather(
            db["engine_tier_prices"].find_one(
                {"_id": f"COC_{fis_code}"},
                {"_id": 1, "price": 1, "price_history": 1},
            ),
            db["engine_tier_price_history"]
            .find({"tier": "COC", "fis_code": fis_code}, {"_id": 0})
            .sort("updated_at", 1)
            .to_list(length=500),
            db["pk_athletes_prices"].find_one(
                {"_id": fis_code},
                {"_id": 1, "price": 1, "price_history": 1},
            ),
            db["pk_price_history"]
            .find({"fis_code": fis_code}, {"_id": 0})
            .sort("updated_at", 1)
            .to_list(length=500),
            db["sessions"].find_one(
                {
                    "category_code": cats,
                    "session_type": {"$in": ["COMPETITION", "QUA"]},
                    "type": {"$ne": "TEAM"},
                    "gender": {"$ne": "W"},
                    "is_cancelled": {"$ne": True},
                    "results_data.results.fis_code": {"$in": [fis_code, str(fis_code)]},
                },
                {"_id": 1},
            ),
        )
        price_doc = tier_price_doc or pk_price_doc
        ph_docs = tier_ph_docs or pk_ph_docs
        if pk_price_doc and tier_price_doc and not tier_price_doc.get("price_history") and pk_price_doc.get("price_history"):
            price_doc = pk_price_doc
        has_participation = bool(ph_docs or participation)
    else:
        cats = {"$in": list(WC_TIER_CATEGORIES)} if clean_tier == "WC" else "FC"
        price_doc, ph_docs, participation = await asyncio.gather(
            db["engine_tier_prices"].find_one(
                {"_id": f"{clean_tier}_{fis_code}"},
                {"_id": 1, "price": 1, "price_history": 1},
            ),
            db["engine_tier_price_history"]
            .find({"tier": clean_tier, "fis_code": fis_code}, {"_id": 0})
            .sort("updated_at", 1)
            .to_list(length=500),
            db["sessions"].find_one(
                {
                    "category_code": cats,
                    "session_type": {"$in": ["COMPETITION", "QUA"]},
                    "type": {"$ne": "TEAM"},
                    "gender": {"$ne": "W"},
                    "is_cancelled": {"$ne": True},
                    "results_data.results.fis_code": {"$in": [fis_code, str(fis_code)]},
                },
                {"_id": 1},
            ),
        )
        has_participation = bool(participation)

    merged = _collect_merged_tier_entries(ph_docs, price_doc)
    return await _finalize_engine_points(
        db,
        merged,
        season_filter,
        has_participation,
        eligible_seasons=eligible_seasons,
    )


@router.get("/{fis_code}/pk-price-history")
@limiter.limit("60/minute")
async def get_athlete_pk_price_history(
    fis_code: int,
    request: Request,
    season: Optional[str] = Query(default=None, max_length=20),
    user: dict = Depends(get_current_user),
):
    """
    Zwraca historię cen PK (Puchar Kontynentalny / COC) aktualizowaną po każdym konkursie.
    Dostępne dla wszystkich zalogowanych użytkowników; zwraca `has_pk_history: False` dla skoczków
    nieaktywnych lub bez historii startów w PK.
    """
    db = request.app.database
    season_filter = season.strip() if season and season.strip() else None

    if not await _is_active_athlete(db, fis_code):
        return {
            "fis_code": fis_code,
            "has_pk_history": False,
            "season": season_filter,
            "seasons": [],
            "summary": None,
            "points": [],
        }

    res = await _load_tier_price_series(db, fis_code, "COC", season_filter)
    return {
        "fis_code": fis_code,
        "has_pk_history": bool(res["has_history"]),
        "season": season_filter,
        "seasons": res["seasons"],
        "summary": res["summary"],
        "points": res["points"],
    }


@router.get("/{fis_code}/engine-price-history")
@limiter.limit("60/minute")
async def get_athlete_engine_price_history(
    fis_code: int,
    request: Request,
    season: Optional[str] = Query(default=None, max_length=20),
    user: dict = Depends(get_current_user),
):
    """
    Zwraca niezależne serie cenowe silnika FantaSKI (`WC`, `COC`, `FC`) dla zalogowanych użytkowników,
    wyłącznie dla aktywnych zawodników i wyłącznie dla sezonów/cykli z co najmniej 3 startami (`X = 3`).
    """
    db = request.app.database
    season_filter = season.strip() if season and season.strip() else None

    if not await _is_active_athlete(db, fis_code):
        return {
            "fis_code": fis_code,
            "has_history": False,
            "default_tier": None,
            "available_tiers": [],
            "season": season_filter,
            "seasons": [],
            "series": {},
        }

    # Samonaprawa zimnej bazy: uzupełnia brakujące cykle WC/COC/FC w `engine_tier_prices`,
    # jeśli istnieją dla nich konkursy w `sessions` (bez naruszania danych klubów PK i ESM).
    from app.services.fantasy_pk.pricing_engine import ensure_engine_prices_bootstrapped

    await ensure_engine_prices_bootstrapped(db)

    starts_counts = await _count_tier_season_starts(db, fis_code)
    eligible_seasons_by_tier = {
        tier_code: {
            s
            for (t, s), cnt in starts_counts.items()
            if t == tier_code and cnt >= PROFILE_MIN_STARTS_PER_TIER
        }
        for tier_code in ("WC", "COC", "FC")
    }

    wc_res, coc_res, fc_res = await asyncio.gather(
        _load_tier_price_series(db, fis_code, "WC", season_filter, eligible_seasons=eligible_seasons_by_tier["WC"]),
        _load_tier_price_series(db, fis_code, "COC", season_filter, eligible_seasons=eligible_seasons_by_tier["COC"]),
        _load_tier_price_series(db, fis_code, "FC", season_filter, eligible_seasons=eligible_seasons_by_tier["FC"]),
    )

    tier_map = {"WC": wc_res, "COC": coc_res, "FC": fc_res}
    available_tiers: list[str] = []
    series: dict[str, dict] = {}
    all_seasons_set: set[str] = set()

    for tier_code in ("WC", "COC", "FC"):
        tier_data = tier_map[tier_code]
        if tier_data["has_history"] and tier_data["points"]:
            available_tiers.append(tier_code)
            series[tier_code] = {
                "seasons": tier_data["seasons"],
                "summary": tier_data["summary"],
                "points": tier_data["points"],
            }
            all_seasons_set.update(tier_data["seasons"])

    default_tier: Optional[str] = None
    if available_tiers:
        latest_season = max(all_seasons_set, default=None)
        if latest_season:
            for cand in ("WC", "COC", "FC"):
                if cand in available_tiers and latest_season in series[cand]["seasons"]:
                    default_tier = cand
                    break
        if default_tier is None:
            default_tier = available_tiers[0]

    return {
        "fis_code": fis_code,
        "has_history": len(available_tiers) > 0,
        "default_tier": default_tier,
        "available_tiers": available_tiers,
        "min_starts_threshold": PROFILE_MIN_STARTS_PER_TIER,
        "season": season_filter,
        "seasons": sorted(all_seasons_set, reverse=True),
        "series": series,
    }
