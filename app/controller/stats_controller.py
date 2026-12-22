# app/controller/stats_controller.py
import asyncio
import datetime
import re
from fastapi import APIRouter, BackgroundTasks, Depends, Request, HTTPException, Query, status
from pydantic import BaseModel, Field
from typing import Optional

from app.auth import require_role, get_current_user
from app.services.auth_service import Role, is_pro_role
from app.infrastructure.limiter import limiter
from app.model.SearchRequest import SearchRequest
from app.model.StandingsRequest import StandingsRequest
from app.services.stats.search_results import search_athlete_results
from app.services.stats.generate_standings import generate_standings_from_db
from app.services.dictionaries.dictionary_service import DictionaryService, get_dictionary_service
from app.infrastructure.cache import clear_cache, get_cached_value, set_cached_value
from app.services.prediction.retrain_state import mark_model_needs_retrain
from app.services.scrapers.event_scraper import fetch_event_details, is_session_in_future_warsaw
from app.services.scrapers.generate_results import process_single_race
from app.services.scrapers.live_results_service import get_live_results_snapshot
from app.config import settings
from app.services.scrapers.github_dispatch import trigger_github_sync_worker
from app.services.scrapers.results_job_manager import save_scraped_events_to_db
from app.services.scrapers.scraper import fetch_fis_calendar
from app.services.scrapers.sync_coordinator import get_sync_coordinator, run_in_scraper_executor
from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager
from app.services.prediction.calendar_service import (
    get_next_upcoming_competition,
    parse_date_range_start,
    parse_date_range_end,
)
from app.services.draft_service import (
    TCS_VENUES,
    RAW_AIR_VENUES,
    PLANICA_7_VENUES,
    _tournament_default_bounds,
    notify_season_started_for_session,
)

router = APIRouter(
    prefix="/stats",
    tags=["Stats"],
)


# --- MODELE ---
class SessionSearchFilter(BaseModel):
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    session_type: Optional[str] = None
    category: Optional[str] = None
    season: Optional[str] = None
    limit: int = Field(default=20, ge=1, le=100)
    skip: int = Field(default=0, ge=0)


# --- ENDPOINTY STATYSTYK ZAWODNIKÓW ---
@router.post("/search")
@limiter.limit("60/minute")
async def search(
    request: Request,
    search_data: SearchRequest,
    user: dict = Depends(get_current_user)
):
    """Zaawansowane statystyki i porównywarka. Darmowe konto pozwala na porównanie max 2 skoczków i 10 ostatnich prób."""
    if not is_pro_role(user.get("role")):
        names_list = search_data.names or []
        if len(names_list) > 2:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Darmowe konto pozwala na jednoczesne porównanie maksymalnie 2 zawodników. Przejdź na pakiet PRO, aby analizować nielimitowaną liczbę skoczków."
            )
        if not search_data.limit or search_data.limit > 10:
            search_data.limit = 10
    db = request.app.database
    return await search_athlete_results(db, **search_data.model_dump())


@router.post("/standings")
@limiter.limit("120/minute")
async def get_standings(
    request: Request,
    request_data: StandingsRequest,
    dictionaries: DictionaryService = Depends(get_dictionary_service),
):
    """Klasyfikacja generalna i punktacja pucharowa (dostępna publicznie, cache 5 min)."""
    cache_key = f"standings_{request_data.season}_{request_data.category}"
    cached = get_cached_value("medium", cache_key)
    if cached is not None:
        return cached

    db = request.app.database
    result = await generate_standings_from_db(db, request_data.season, request_data.category, dictionaries)
    set_cached_value("medium", cache_key, result)
    return result


# --- NOWE ENDPOINTY BAZY SESJI ---
def _dedup_session_key(doc: dict) -> tuple:
    sid = str(doc.get("_id") or "")
    s_type = str(doc.get("session_type") or "").upper()
    if sid.endswith("_TRAINING") or sid.endswith("_TRIAL") or s_type in {"TRAINING", "TRIAL"}:
        return ("PDF", str(doc.get("raceId") or sid), str(doc.get("date") or "")[:10], s_type, str(doc.get("title") or ""))
    race_id = str(doc.get("raceId") or "").strip()
    if race_id:
        return ("RACE", race_id)
    return (
        "META",
        str(doc.get("date") or "")[:10],
        str(doc.get("event_place") or "").strip().lower(),
        s_type,
        str(doc.get("gender") or ""),
        str(doc.get("title") or ""),
    )


def _apply_effective_cancellation(doc: dict, has_results: bool) -> bool:
    raw_canc = bool(
        doc.get("is_cancelled") is True
        or (doc.get("results_data") or {}).get("is_cancelled") is True
    )
    if not has_results and is_session_in_future_warsaw(doc.get("date"), doc.get("time")):
        doc["is_cancelled"] = False
        if isinstance(doc.get("results_data"), dict):
            doc["results_data"]["is_cancelled"] = False
        return False
    doc["is_cancelled"] = bool(raw_canc and not has_results)
    return doc["is_cancelled"]


@router.post("/sessions")
@limiter.limit("120/minute")
async def get_sessions_list(request: Request, filters: SessionSearchFilter):
    """Pobiera przefiltrowaną listę sesji z MongoDB (bez duplikatów i z poprawnym statusem odwołania)."""
    db = request.app.database
    query = {}

    if filters.date_from or filters.date_to:
        query["date"] = {}
        if filters.date_from and filters.date_from.strip(): query["date"]["$gte"] = filters.date_from.strip()
        if filters.date_to and filters.date_to.strip(): query["date"]["$lte"] = filters.date_to.strip()
        if not query["date"]:
            del query["date"]

    if filters.session_type and filters.session_type.strip():
        query["session_type"] = {"$regex": re.escape(filters.session_type.strip()), "$options": "i"}

    if filters.category and filters.category.strip():
        query["category_code"] = filters.category.strip()

    if filters.season and filters.season.strip():
        query["season"] = filters.season.strip()

    projection = {
        "_id": 1,
        "title": 1,
        "date": 1,
        "time": 1,
        "event_place": 1,
        "event_country": 1,
        "category_code": 1,
        "session_type": 1,
        "hillType": 1,
        "hillSize": 1,
        "season": 1,
        "event_id": 1,
        "raceId": 1,
        "gender": 1,
        "is_cancelled": 1,
        "last_checked": 1,
        "documents": 1,
        "results_data.is_cancelled": 1,
        "results_data.results": {"$slice": 1},
    }

    fetch_limit = min(filters.limit * 2 + 20, 250)
    cursor = db["sessions"].find(query, projection).sort([("date", -1), ("time", -1)]).skip(filters.skip).limit(fetch_limit)
    raw_sessions = await cursor.to_list(length=fetch_limit)

    deduped: dict = {}
    ordered_keys = []
    for session in raw_sessions:
        session["_id"] = str(session["_id"])
        res_preview = (session.get("results_data") or {}).get("results")
        has_results = bool(isinstance(res_preview, list) and len(res_preview) > 0)
        eff_canc = _apply_effective_cancellation(session, has_results)
        session["has_results"] = has_results
        session["awaiting_results"] = (not has_results) and (not eff_canc)
        session["documents_count"] = len(session.get("documents") or [])
        session.pop("results_data", None)
        session.pop("documents", None)

        dkey = _dedup_session_key(session)
        prev = deduped.get(dkey)
        if prev is None:
            deduped[dkey] = session
            ordered_keys.append(dkey)
        else:
            # Preferuj rekord posiadający wyniki lub nowszy czas sprawdzenia
            prev_score = (1 if prev.get("has_results") else 0, str(prev.get("last_checked") or ""))
            curr_score = (1 if has_results else 0, str(session.get("last_checked") or ""))
            if curr_score > prev_score:
                deduped[dkey] = session

    out = [deduped[k] for k in ordered_keys[: filters.limit]]
    return out


@router.get("/sessions/{session_id}")
@limiter.limit("60/minute")
async def get_session_details(request: Request, session_id: str):
    """Pobiera pełne szczegóły pojedynczej sesji (wraz ze skokami zawodników, cache 5 min)."""
    cache_key = f"session_detail_{session_id}"
    cached = get_cached_value("medium", cache_key)
    if cached is not None:
        return cached

    db = request.app.database
    session = await db["sessions"].find_one({"_id": session_id})

    if not session:
        raise HTTPException(status_code=404, detail="Nie znaleziono sesji")

    session["_id"] = str(session["_id"])
    has_results = bool((session.get("results_data") or {}).get("results"))
    _apply_effective_cancellation(session, has_results)
    set_cached_value("medium", cache_key, session)
    return session


@router.post("/sessions/{session_id}/refresh")
@limiter.limit("12/minute")
async def refresh_single_session(
    request: Request,
    session_id: str,
    background_tasks: BackgroundTasks,
    admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Odświeża dane pojedynczej sesji bezpośrednio z FIS (wyniki, dokumenty PDF, czas polski)."""
    coordinator = get_sync_coordinator()
    await coordinator.acquire_or_raise_409("single_refresh")
    pending_pdf_count = 0
    s_season = ""
    s_cat = "WC"
    s_date = None
    try:
        db = request.app.database
        session = await db["sessions"].find_one({"_id": session_id})
        if not session:
            raise HTTPException(status_code=404, detail="Nie znaleziono sesji")

        event_id = str(session.get("event_id") or "").strip()
        season = str(session.get("season") or "").strip()
        category = str(session.get("category_code") or "WC").strip().upper()
        gender = str(session.get("gender") or "M").strip().upper()
        race_id = str(session.get("raceId") or "").strip()
        mode = "TEAM" if str(session.get("type") or "").upper() == "TEAM" else "IND"

        # Jeśli sesja należy do eventu na FIS, pobierz świeże metadane (czas polski, linki PDF, raceUrl)
        if event_id and season:
            details = await run_in_scraper_executor(
                fetch_event_details,
                sectorcode="JP",
                eventid=event_id,
                seasoncode=season,
                filter_gender=gender if gender in {"M", "W"} else "M",
                mode=mode,
                categorycode=category,
            )
            matched = next((d for d in (details or []) if race_id and str(d.get("raceId") or "") == race_id), None)
            if matched:
                for fld in ("date", "time", "documents", "raceUrl", "codex", "title"):
                    if matched.get(fld):
                        session[fld] = matched[fld]

        race_payload = {
            "title": session.get("title") or "",
            "raceUrl": session.get("raceUrl"),
            "date": session.get("date"),
            "time": session.get("time"),
        }
        scraped_race = await run_in_scraper_executor(process_single_race, race_payload)

        if scraped_race.get("_scrape_error") == "FETCH_FAILED":
            raise HTTPException(status_code=502, detail="Nie udało się pobrać aktualnych danych z serwisu FIS.")

        if scraped_race.get("results_data") is not None:
            new_results = (scraped_race.get("results_data") or {}).get("results") or []
            old_results = (session.get("results_data") or {}).get("results") or []
            if new_results or not old_results:
                session["results_data"] = scraped_race["results_data"]
            if scraped_race.get("hillSize"):
                session["hillSize"] = scraped_race["hillSize"]
            if scraped_race.get("hill_size_unit"):
                session["hill_size_unit"] = scraped_race["hill_size_unit"]
            if scraped_race.get("hillType"):
                session["hillType"] = scraped_race["hillType"]

        has_results = bool((session.get("results_data") or {}).get("results"))
        _apply_effective_cancellation(session, has_results)
        session["last_checked"] = datetime.datetime.now(datetime.timezone.utc)
        session["scrape_status"] = "OK"
        if has_results:
            session["auto_refresh_exhausted"] = True

        await db["sessions"].replace_one({"_id": session_id}, session, upsert=True)
        if has_results:
            await notify_season_started_for_session(db, session)
            await mark_model_needs_retrain(db, f"{session.get('event_place') or ''} ({session.get('date') or ''})".strip())

        has_training_pdfs = any(
            ("training" in str(d.get("type") or "").lower() or "trial" in str(d.get("type") or "").lower())
            and "start list" not in str(d.get("type") or "").lower()
            and d.get("url")
            for d in (session.get("documents") or [])
        )
        if has_training_pdfs and session.get("trainings_processed") is not True:
            pending_pdf_count = 1
            s_season = season
            s_cat = category
            s_date = str(session.get("date") or "")[:10] or None

        clear_cache("medium")
        session["_id"] = str(session["_id"])
    finally:
        coordinator.release()

    if pending_pdf_count > 0:
        if settings.ALLOW_IN_PROCESS_PDF_PARSING and s_season:
            background_tasks.add_task(_run_weekend_pdfs_background, db, s_season, s_cat, s_date)
        else:
            await trigger_github_sync_worker(f"session_{session_id}", db=db)

    return session


class EventRefreshRequest(BaseModel):
    season: str = "2027"
    category_code: str = "WC"
    place: Optional[str] = None
    country: Optional[str] = None


async def _run_weekend_pdfs_background(db, season: str, category: str, min_date: Optional[str]) -> None:
    coordinator = get_sync_coordinator()
    if not await coordinator.try_acquire("trainings_pdf"):
        return
    try:
        res = await get_pdf_training_job_manager().run_job(
            db=db,
            season=season,
            categories=[category],
            max_sessions=15,
            date_from=min_date,
        )
        if (res.get("saved_to_review") or 0) > 0:
            await mark_model_needs_retrain(db, f"Treningi PDF ({season} {category})")
    finally:
        coordinator.release()


@router.post("/weekend/{event_id}/refresh")
@limiter.limit("6/minute")
async def refresh_weekend_event(
    request: Request,
    event_id: str,
    payload: EventRefreshRequest,
    background_tasks: BackgroundTasks,
    admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Pobiera lub odświeża wszystkie sesje całego weekendu skoków (event_id) z FIS bez duplikatów."""
    coordinator = get_sync_coordinator()
    await coordinator.acquire_or_raise_409("single_refresh")
    dispatched_pdf_worker = False
    pending_pdf_count = 0
    try:
        db = request.app.database
        clean_season = str(payload.season or "2027").strip()
        clean_cat = str(payload.category_code or "WC").strip().upper()

        ind_list, team_list = await asyncio.gather(
            run_in_scraper_executor(
                fetch_event_details,
                sectorcode="JP",
                eventid=event_id,
                seasoncode=clean_season,
                filter_gender="M",
                mode="IND",
                categorycode=clean_cat,
            ),
            run_in_scraper_executor(
                fetch_event_details,
                sectorcode="JP",
                eventid=event_id,
                seasoncode=clean_season,
                filter_gender="M",
                mode="TEAM",
                categorycode=clean_cat,
            ),
        )

        combined = (ind_list or []) + (team_list or [])
        if not combined:
            raise HTTPException(status_code=404, detail="Nie znaleziono sesji dla tego weekendu na FIS.")

        processed_sessions = []
        for race in combined:
            processed_sessions.append(await run_in_scraper_executor(process_single_race, race))

        event_obj = {
            "id": event_id,
            "place": payload.place or "UNKNOWN",
            "country": payload.country or "UNKNOWN",
            "sessions": processed_sessions,
        }
        stats = await save_scraped_events_to_db(
            db=db,
            scraped_events=[event_obj],
            season=clean_season,
            category=clean_cat,
            only_missing=False,
        )

        # Sprawdź nieprzetworzone PDF treningowe (nigdy nie parsuj synchronicznie przez PyMuPDF w żądaniu HTTP)
        dates = [str(s.get("date") or "")[:10] for s in processed_sessions if s.get("date")]
        min_date = min(dates) if dates else None
        pdf_query: dict = {
            "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
            "season": clean_season,
            "category_code": clean_cat,
            "trainings_processed": {"$ne": True},
            "documents.type": {"$regex": "Results.*Training|Training.*Results|Results.*Trial|Official.*Training", "$options": "i"},
        }
        if min_date:
            pdf_query["date"] = {"$gte": min_date}
        pending_pdf_count = int(await db["sessions"].count_documents(pdf_query))

        if (
            stats.get("inserted", 0) > 0
            or stats.get("recovered_missing", 0) > 0
            or stats.get("sent_to_review", 0) > 0
        ):
            await mark_model_needs_retrain(db, f"Weekend {payload.place or event_id}")
        clear_cache("medium")
    finally:
        coordinator.release()

    if pending_pdf_count > 0:
        if settings.ALLOW_IN_PROCESS_PDF_PARSING:
            background_tasks.add_task(_run_weekend_pdfs_background, db, clean_season, clean_cat, min_date)
        else:
            dispatched_pdf_worker = await trigger_github_sync_worker(f"weekend_{event_id}", db=db)

    return {
        "message": f"Zaktualizowano weekend (event {event_id}).",
        "stats": stats,
        "sessions_count": len(processed_sessions),
        "trainings_saved_to_review": 0,
        "trainings_pending": pending_pdf_count,
        "trainings_dispatched": dispatched_pdf_worker,
    }


@router.get("/live-results")
@limiter.limit("30/minute")
async def get_live_results_endpoint(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    live_url: Optional[str] = Query(default=None),
):
    """Punkt wejścia dla wyników LIVE z dedykowanego URL FIS (gotowy na podpięcie korelacji)."""
    db = request.app.database
    return await get_live_results_snapshot(db, live_url=live_url, session_id=session_id)


# Dodaj na górze pliku, jeśli brakuje
# z fastapi import Request

@router.get("/form-data")
@limiter.limit("60/minute")
async def get_stats_form_data(request: Request):
    """Zwraca słowniki (w tym dynamicznie wygenerowane skocznie, kategorie i sesje) dla wyszukiwarki statystyk."""
    cached = get_cached_value("medium", "stats_form_data")
    if cached is not None:
        return cached

    dicts = request.app.state.dicts

    # Z całego słownika hills wyciągamy tylko unikalne nazwy miejscowości
    hills_list = dicts.get("hills", [])
    places = sorted(list(set([h["name"] for h in hills_list if h.get("name")])))

    result = {
        "places": places,
        "hill_types": dicts.get("hill_type", {}),
        "categories": dicts.get("categories", {}),
        "sessions": dicts.get("sessions", {})
    }
    set_cached_value("medium", "stats_form_data", result)
    return result


@router.get("/athletes/with-prices")
@limiter.limit("60/minute")
async def get_athletes_with_prices(
    request: Request,
    user: dict = Depends(require_role(Role.USER_PRO, Role.ADMIN))
):
    """Pobiera listę skoczków z określoną ceną do porównywarki i narzędzi Fantasy (wymaga FantaSKI PRO, cache 1 min)."""
    cached = get_cached_value("short", "athletes_with_prices")
    if cached is not None:
        return cached

    db = request.app.database

    # Filtrujemy tylko aktywnych zawodników, którzy mają ustaloną cenę > 0
    cursor = db["athletes"].find(
        {"price": {"$exists": True, "$gt": 0}, "isDisabled": False},
        {"full_name": 1, "fis_code": 1, "price": 1, "_id": 0}
    ).sort("price", -1)

    athletes = await cursor.to_list(length=1000)

    result = [
        {
            "name": a.get("full_name"),
            "fis_code": a.get("fis_code"),
            "price": a.get("price")
        } for a in athletes
    ]
    set_cached_value("short", "athletes_with_prices", result)
    return result


@router.get("/calendar")
@limiter.limit("30/minute")
async def get_fis_season_calendar(
    request: Request,
    season: str = Query(default="2027"),
    category: str = Query(default="WC"),
):
    """
    Pobiera oficjalny kalendarz FIS na wskazany sezon i kategorię (np. Puchar Świata 2026/27),
    oznacza turnieje (TCS / Raw Air / Planica 7) oraz sprawdza, które przystanki mają już sesje w bazie.
    """
    clean_season = season.strip()
    clean_cat = category.strip().upper()
    cache_key = f"fis_calendar_v3_{clean_season}_{clean_cat}"
    cached = get_cached_value("medium", cache_key)
    if cached is not None:
        return cached

    try:
        year_int = int(clean_season)
    except ValueError:
        year_int = datetime.date.today().year

    raw_events = await asyncio.to_thread(
        fetch_fis_calendar,
        seasoncode=clean_season,
        categorycode=clean_cat,
        gendercode="M",
        seasonmonth="",
        eventselection="actual",
    )

    db = request.app.database
    try:
        season_vals = [clean_season, int(clean_season)]
    except ValueError:
        season_vals = [clean_season]

    existing_sessions = await db["sessions"].find(
        {"season": {"$in": season_vals}, "category_code": clean_cat},
        {
            "_id": 1,
            "title": 1,
            "event_place": 1,
            "date": 1,
            "time": 1,
            "session_type": 1,
            "hillSize": 1,
            "hillType": 1,
            "raceId": 1,
            "gender": 1,
            "is_cancelled": 1,
            "last_checked": 1,
            "results_data.is_cancelled": 1,
            "results_data.results": {"$slice": 1},
        },
    ).to_list(length=1000)

    sessions_by_place: dict = {}
    dedup_cal: dict = {}
    for s in existing_sessions:
        s["_id"] = str(s["_id"])
        res_prev = (s.get("results_data") or {}).get("results")
        has_res = bool(isinstance(res_prev, list) and len(res_prev) > 0)
        sess_cancelled = _apply_effective_cancellation(s, has_res)
        dkey = _dedup_session_key(s)
        prev = dedup_cal.get(dkey)
        if prev is None or (has_res and not prev["has_results"]) or (str(s.get("last_checked") or "") > str(prev.get("last_checked") or "")):
            dedup_cal[dkey] = {
                "id": s["_id"],
                "title": s.get("title") or "",
                "event_place": s.get("event_place") or "",
                "date": str(s.get("date") or "")[:10],
                "time": s.get("time") or "",
                "session_type": s.get("session_type") or "",
                "hillSize": s.get("hillSize"),
                "hillType": s.get("hillType") or "",
                "is_cancelled": sess_cancelled,
                "has_results": has_res,
                "last_checked": s.get("last_checked"),
            }

    for item in dedup_cal.values():
        p_norm = str(item.get("event_place") or "").strip().lower()
        if p_norm:
            sessions_by_place.setdefault(p_norm, []).append(item)

    today = datetime.date.today()
    tcs_from, tcs_to = _tournament_default_bounds(clean_season, "TCS")
    raw_from, raw_to = _tournament_default_bounds(clean_season, "RAW_AIR")
    pla_from, pla_to = _tournament_default_bounds(clean_season, "PLANICA_7")

    events_out = []
    for ev in raw_events or []:
        place = str(ev.get("place") or "").strip()
        place_low = place.lower()
        country = str(ev.get("country") or "").strip().upper()
        date_label = str(ev.get("date") or "").strip()

        # Pomijamy zbiorczy nagłówek typu "FIS Four Hills Tournament" — zostawiamy 4 indywidualne skocznie turnieju
        if "four hills tournament" in place_low or country == "FIS":
            continue

        lbl_up = date_label.upper()
        def_yr = year_int - 1 if any(m in lbl_up for m in ("OCT", "NOV", "DEC")) else year_int
        start_dt = parse_date_range_start(date_label, def_yr)
        end_dt = parse_date_range_end(date_label, def_yr)
        if end_dt < start_dt:
            end_dt = start_dt
        end_iso = end_dt.isoformat()

        tournament_tag = None
        if clean_cat == "WC":
            if place_low in TCS_VENUES and tcs_from <= end_iso <= tcs_to:
                tournament_tag = "TCS"
            elif place_low in RAW_AIR_VENUES and raw_from <= end_iso <= raw_to:
                tournament_tag = "RAW_AIR"
            elif place_low in PLANICA_7_VENUES and pla_from <= end_iso <= pla_to:
                tournament_tag = "PLANICA_7"

        matched_sessions = sessions_by_place.get(place_low, [])
        window_start = start_dt - datetime.timedelta(days=2)
        window_end = end_dt + datetime.timedelta(days=2)
        near_sessions = []
        for ms in matched_sessions:
            d_str = ms.get("date")
            if not d_str:
                continue
            try:
                s_dt = datetime.date.fromisoformat(d_str)
            except ValueError:
                continue
            if window_start <= s_dt <= window_end:
                near_sessions.append(ms)

        near_sessions.sort(key=lambda x: (x.get("date") or "", x.get("time") or "", x.get("session_type") or ""))

        active_sessions = [ms for ms in near_sessions if not ms.get("is_cancelled")]
        has_comp_in_db = any(ms.get("session_type") == "COMPETITION" and ms.get("has_results") for ms in active_sessions)
        has_any_res_in_db = any(ms.get("has_results") for ms in active_sessions)
        all_db_cancelled = len(near_sessions) > 0 and len(active_sessions) == 0
        fis_cancelled = bool(ev.get("is_cancelled")) and not bool(ev.get("has_results_on_fis"))

        if has_comp_in_db:
            status_str = "COMPLETED"
        elif has_any_res_in_db:
            status_str = "IN_PROGRESS"
        elif fis_cancelled or (all_db_cancelled and end_dt < today):
            status_str = "CANCELLED"
        elif end_dt < today:
            status_str = "AWAITING_RESULTS"
        else:
            status_str = "UPCOMING"

        events_out.append({
            "event_id": ev.get("id"),
            "date_label": date_label,
            "end_date": end_iso,
            "place": place,
            "country": ev.get("country") or "",
            "category_code": clean_cat,
            "season": clean_season,
            "url": ev.get("url") or "",
            "tournament_tag": tournament_tag,
            "status": status_str,
            "sessions_count": len(near_sessions),
            "sessions": near_sessions,
        })

    result = {
        "season": clean_season,
        "category": clean_cat,
        "events": events_out,
    }
    set_cached_value("medium", cache_key, result)
    return result


def _extract_session_podium(results_list: list, limit: int = 3) -> list:
    """Wyciąga TOP N sklasyfikowanych zawodników z wyników sesji."""
    ranked = []
    for row in results_list or []:
        if not isinstance(row, dict):
            continue
        raw_rank = row.get("rank")
        try:
            rank_num = int(raw_rank)
        except (TypeError, ValueError):
            continue
        if rank_num <= 0:
            continue
        ranked.append((
            rank_num,
            {
                "rank": rank_num,
                "fis_code": row.get("fis_code"),
                "name": row.get("name") or "",
                "country": row.get("country") or "",
                "total_points": row.get("total_points") if row.get("total_points") is not None else row.get("competition_points"),
                "distances": row.get("distances") or [],
            },
        ))
    ranked.sort(key=lambda item: item[0])
    return [item[1] for item in ranked[:limit]]


async def build_dashboard_payload(db, dictionaries: DictionaryService) -> dict:
    """Buduje skonsolidowane dane na ekran startowy (najbliższe zawody, ostatnie wyniki, TOP 5 PŚ)."""
    async def _safe_next_comp():
        try:
            return await get_next_upcoming_competition(db, target_category="WC", gender="M", force_refresh=False)
        except Exception:
            return {"found": False}

    recent_query = {
        "results_data.results.0": {"$exists": True},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
    }
    recent_projection = {
        "_id": 1,
        "title": 1,
        "date": 1,
        "time": 1,
        "event_place": 1,
        "event_country": 1,
        "category_code": 1,
        "session_type": 1,
        "hillSize": 1,
        "hillType": 1,
        "season": 1,
        "results_data.results": 1,
    }

    async def _fetch_recent_sessions():
        return await (
            db["sessions"]
            .find(recent_query, recent_projection)
            .sort([("date", -1), ("time", -1)])
            .limit(8)
            .to_list(length=8)
        )

    async def _find_latest_wc_season():
        doc = await db["sessions"].find_one(
            {
                "category_code": "WC",
                "session_type": "COMPETITION",
                "is_cancelled": {"$ne": True},
                "results_data.is_cancelled": {"$ne": True},
                "results_data.results.0": {"$exists": True},
            },
            {"season": 1},
            sort=[("date", -1), ("time", -1)],
        )
        if doc and doc.get("season"):
            return str(doc["season"]).strip()
        today = datetime.date.today()
        return str(today.year + (1 if today.month >= 7 else 0))

    next_comp, recent_docs, active_season = await asyncio.gather(
        _safe_next_comp(),
        _fetch_recent_sessions(),
        _find_latest_wc_season(),
    )

    standings_res = await generate_standings_from_db(db, active_season, "WC", dictionaries)
    top5 = (standings_res.get("standings") or [])[:5]

    latest_sessions = []
    latest_competition_id = None
    for s in recent_docs:
        sid = str(s["_id"])
        sess_type = s.get("session_type") or ""
        if latest_competition_id is None and sess_type == "COMPETITION":
            latest_competition_id = sid
        if len(latest_sessions) < 4:
            podium = _extract_session_podium((s.get("results_data") or {}).get("results") or [], limit=3)
            latest_sessions.append({
                "id": sid,
                "title": s.get("title") or "",
                "date": str(s.get("date") or "")[:10],
                "time": s.get("time") or "",
                "event_place": s.get("event_place") or "",
                "event_country": s.get("event_country") or "",
                "category_code": s.get("category_code") or "",
                "session_type": sess_type,
                "hillSize": s.get("hillSize"),
                "hillType": s.get("hillType") or "",
                "season": str(s.get("season") or ""),
                "podium": podium,
            })

    if latest_competition_id is None and latest_sessions:
        latest_competition_id = latest_sessions[0]["id"]

    return {
        "next_competition": next_comp,
        "latest_competition_id": latest_competition_id,
        "latest_sessions": latest_sessions,
        "standings": {
            "season": standings_res.get("season") or active_season,
            "category": "WC",
            "total_events": standings_res.get("total_events") or 0,
            "top5": top5,
        },
    }


@router.get("/dashboard")
@limiter.limit("60/minute")
async def get_stats_dashboard(
    request: Request,
    dictionaries: DictionaryService = Depends(get_dictionary_service),
):
    """Zwraca dane zbiorcze na główny Pulpit (najbliższe zawody, ostatnie wyniki, TOP 5 PŚ)."""
    cache_key = "stats_dashboard_wc_v1"
    cached = get_cached_value("short", cache_key)
    if cached is not None:
        return cached

    db = request.app.database
    payload = await build_dashboard_payload(db, dictionaries)
    set_cached_value("short", cache_key, payload)
    return payload

