# app/controller/stats_controller.py
import asyncio
import datetime
import io
import re
import unicodedata
from fastapi import APIRouter, BackgroundTasks, Depends, Request, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional

from app.auth import require_role, get_current_user, get_current_user_optional
from app.services.auth_service import Role, is_pro_role
from app.infrastructure.limiter import limiter
from app.model.SearchRequest import SearchRequest
from app.model.StandingsRequest import StandingsRequest
from app.services.stats.search_results import search_athlete_results
from app.services.stats.generate_standings import generate_standings_from_db
from app.services.recent_form import fetch_recent_form_map
from app.services.text_utils import normalize_search_text as _norm_weekend_text
from app.services.dictionaries.dictionary_service import DictionaryService, get_dictionary_service
from app.infrastructure.cache import clear_cache, get_cached_value, set_cached_value
from app.services.prediction.retrain_state import mark_model_needs_retrain
from app.services.scrapers.event_scraper import fetch_event_details, is_session_in_future_warsaw
from app.services.scrapers.generate_results import process_single_race
from app.services.scrapers.live_results_service import (
    _resolve_session_display_summary,
    finish_live_session_manually,
    get_live_results_snapshot,
    get_live_status,
)
from app.config import settings
from app.services.scrapers.github_dispatch import trigger_github_sync_worker
from app.services.scrapers.results_job_manager import save_scraped_events_to_db
from app.services.scrapers.scraper import fetch_fis_calendar
from app.services.scrapers.sync_coordinator import get_sync_coordinator, run_in_scraper_executor
from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager
from app.services.scrapers.schedule_window import (
    TRAINING_PDF_TYPE_REGEX,
    TRAINING_SESSION_ID_SUFFIX_REGEX,
)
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
from app.services.season_utils import get_current_fis_season_code
from app.services.competition_metadata import is_generic_tour_place
from app.services.recent_form import fetch_recent_form_map, fetch_winter_cards_map
from app.services.prediction.start_list_service import extract_ko_startlist_order_from_pdf
from app.services.scrapers.http_client import safe_get
from app.services.scrapers.schedule_window import normalize_pdf_url

router = APIRouter(
    prefix="/stats",
    tags=["Stats"],
)

LIVE_PRELIM_COLLECTION = "live_prelim_sessions"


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
        fis_list = search_data.fis_codes or []
        if len(names_list) > 2 or len(fis_list) > 2:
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
    """Klasyfikacja generalna, TCS (noty punktowe) i punktacja pucharowa (dostępna publicznie, cache 5 min)."""
    cat_norm = str(request_data.category or "WC").strip().upper()
    cache_key = f"standings_{request_data.season}_{cat_norm}"
    cached = get_cached_value("medium", cache_key)
    if cached is not None:
        return cached

    db = request.app.database
    result = await generate_standings_from_db(db, request_data.season, cat_norm, dictionaries)
    set_cached_value("medium", cache_key, result)
    return result


# --- NOWE ENDPOINTY BAZY SESJI ---
def _build_official_prelim_coverage(docs: list[dict]) -> tuple[set[str], set[tuple[str, str]], set[tuple[str, str, str]]]:
    """Buduje indeks oficjalnych sesji TRAINING/TRIAL z wynikami w `sessions`, aby nie dublować wpisów z `live_prelim_sessions`."""
    official_ids: set[str] = set()
    official_race_types: set[tuple[str, str]] = set()
    official_place_date_types: set[tuple[str, str, str]] = set()
    for d in docs or []:
        if not isinstance(d, dict):
            continue
        res = (d.get("results_data") or {}).get("results")
        has_res = bool(d.get("has_results") or (isinstance(res, list) and len(res) > 0))
        if not has_res:
            continue
        sid = str(d.get("_id") or "").strip()
        st = str(d.get("session_type") or "").strip().upper()
        if st not in {"TRAINING", "TRIAL"}:
            if re.search(r"_TRIAL(?:_\d+)?$", sid, re.IGNORECASE):
                st = "TRIAL"
            elif re.search(r"_TRAINING(?:_\d+)?$", sid, re.IGNORECASE):
                st = "TRAINING"
            else:
                continue
        if sid:
            official_ids.add(sid)
        rid = str(d.get("raceId") or "").strip()
        if rid:
            official_race_types.add((rid, st))
        pl = str(d.get("event_place") or "").strip().lower()
        dt = str(d.get("date") or "")[:10]
        if pl and dt:
            official_place_date_types.add((pl, dt, st))
    return official_ids, official_race_types, official_place_date_types


def _is_prelim_covered_by_official(
    doc: dict,
    official_ids: set[str],
    official_race_types: set[tuple[str, str]],
    official_place_date_types: set[tuple[str, str, str]],
) -> bool:
    sid = str(doc.get("_id") or "").strip()
    st = str(doc.get("session_type") or "").strip().upper()
    if st not in {"TRAINING", "TRIAL"}:
        if re.search(r"_TRIAL(?:_\d+)?$", sid, re.IGNORECASE):
            st = "TRIAL"
        elif re.search(r"_TRAINING(?:_\d+)?$", sid, re.IGNORECASE):
            st = "TRAINING"
    if sid and sid in official_ids:
        return True
    rid = str(doc.get("raceId") or "").strip()
    if rid and st and (rid, st) in official_race_types:
        return True
    pl = str(doc.get("event_place") or "").strip().lower()
    dt = str(doc.get("date") or "")[:10]
    if pl and dt and st and (pl, dt, st) in official_place_date_types:
        return True
    return False


def _dedup_session_key(doc: dict) -> tuple:
    sid = str(doc.get("_id") or "")
    s_type = str(doc.get("session_type") or "").upper()
    if re.search(TRAINING_SESSION_ID_SUFFIX_REGEX, sid, re.IGNORECASE) or s_type in {"TRAINING", "TRIAL"}:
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


def _is_empty_tournament_aggregate_session(session: dict, has_results: bool) -> bool:
    """Zwraca True dla pustych rekordów agregatu turniejowego (np. 'FIS Four Hills Tournament')."""
    if has_results:
        return False
    place_low = str(session.get("event_place") or "").strip().lower()
    if is_generic_tour_place(place_low):
        return True
    country_up = str(session.get("event_country") or "").strip().upper()
    if country_up == "FIS" and ("four hills" in place_low or "tournament" in place_low or not place_low):
        return True
    return False


def _is_tcs_ko_session(session: dict) -> bool:
    """Zwraca True, gdy sesja jest indywidualnym konkursem głównym Turnieju Czterech Skoczni (system KO)."""
    if str(session.get("session_type") or "").strip().upper() != "COMPETITION":
        return False
    if str(session.get("category_code") or "").strip().upper() != "WC":
        return False
    comp_type = str(session.get("type") or "").strip().upper()
    title_low = str(session.get("title") or "").strip().lower()
    if comp_type in {"TEAM", "MIXED", "MIXED_TEAM", "SUPER_TEAM"}:
        return False
    if any(tok in title_low for tok in ("team", "mixed", "duet", "drużyn")):
        return False
    place_norm = str(session.get("event_place") or "").strip().lower()
    if place_norm not in TCS_VENUES:
        return False
    date_iso = str(session.get("date") or "").strip()[:10]
    if len(date_iso) != 10:
        return False
    season_raw = str(session.get("season") or "").strip()
    if not season_raw:
        try:
            d0 = datetime.date.fromisoformat(date_iso)
            season_raw = str(d0.year + 1 if d0.month >= 7 else d0.year)
        except ValueError:
            return False
    tcs_from, tcs_to = _tournament_default_bounds(season_raw, "TCS")
    return bool(tcs_from and tcs_to and tcs_from <= date_iso <= tcs_to)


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

    # Wyklucz puste rekordy agregatu turniejowego (np. 'FIS Four Hills Tournament')
    query["$nor"] = [
        {
            "results_data.results.0": {"$exists": False},
            "event_place": {"$regex": "four hills|czterech skoczni|vierschanzentournee", "$options": "i"},
        },
        {
            "results_data.results.0": {"$exists": False},
            "event_country": "FIS",
        },
    ]

    projection = {
        "_id": 1,
        "title": 1,
        "date": 1,
        "time": 1,
        "event_place": 1,
        "event_country": 1,
        "category_code": 1,
        "session_type": 1,
        "type": 1,
        "hillType": 1,
        "hillSize": 1,
        "season": 1,
        "event_id": 1,
        "raceId": 1,
        "gender": 1,
        "is_cancelled": 1,
        "results_status": 1,
        "results_source": 1,
        "last_checked": 1,
        "documents": 1,
        "ko_startlist_fis_codes": 1,
        "results_data.is_cancelled": 1,
        "results_data.results": {"$slice": [{"$ifNull": ["$results_data.results", []]}, 1]},
    }

    from app.services.scrapers.schedule_window import WARSAW_TZ

    today_pl = datetime.datetime.now(WARSAW_TZ).date()
    near_min = (today_pl - datetime.timedelta(days=2)).isoformat()
    near_max = (today_pl + datetime.timedelta(days=7)).isoformat()
    has_explicit_date_filter = bool(
        (filters.date_from and filters.date_from.strip())
        or (filters.date_to and filters.date_to.strip())
    )

    fetch_limit = min(filters.limit * 2 + 20, 250)
    if has_explicit_date_filter:
        pipeline = [
            {"$match": query},
            {"$sort": {"date": -1, "time": -1, "_id": -1}},
            {"$skip": filters.skip},
            {"$limit": fetch_limit},
            {"$project": projection},
        ]
    else:
        pipeline = [
            {"$match": query},
            {
                "$addFields": {
                    "_has_results_sort": {
                        "$cond": [
                            {"$gt": [{"$size": {"$ifNull": ["$results_data.results", []]}}, 0]},
                            1,
                            0,
                        ]
                    },
                    "_session_bucket": {
                        "$cond": [
                            {
                                "$and": [
                                    {"$gte": ["$date", near_min]},
                                    {"$lte": ["$date", near_max]},
                                ]
                            },
                            2,
                            {
                                "$cond": [
                                    {
                                        "$and": [
                                            {"$lt": ["$date", near_min]},
                                            {"$gt": [{"$size": {"$ifNull": ["$results_data.results", []]}}, 0]},
                                        ]
                                    },
                                    1,
                                    0,
                                ]
                            },
                        ]
                    },
                }
            },
            {"$sort": {"_session_bucket": -1, "date": -1, "time": -1, "_id": -1}},
            {"$skip": filters.skip},
            {"$limit": fetch_limit},
            {"$project": projection},
        ]
    raw_sessions = await db["sessions"].aggregate(pipeline).to_list(length=fetch_limit)

    # Fallback do osobnej kolekcji tymczasowych treningów/serii próbnych z LIVE (do czasu publikacji PDF w `sessions`)
    filter_st_up = str(filters.session_type or "").strip().upper()
    if filters.skip == 0 and (not filter_st_up or filter_st_up in {"TRAINING", "TRIAL"}):
        prelim_match = {**query, "results_data.results.0": {"$exists": True}}
        prelim_pipeline = [
            {"$match": prelim_match},
            {"$sort": {"date": -1, "time": -1, "_id": -1}},
            {"$limit": 30},
            {"$project": projection},
        ]
        try:
            prelim_docs = await db[LIVE_PRELIM_COLLECTION].aggregate(prelim_pipeline).to_list(length=30)
        except Exception:
            prelim_docs = []
        if prelim_docs:
            extra_official_docs: list[dict] = []
            prelim_race_ids = list({str(d.get("raceId")).strip() for d in prelim_docs if d.get("raceId")})
            if prelim_race_ids:
                extra_official_docs = await db["sessions"].find(
                    {
                        "raceId": {"$in": prelim_race_ids},
                        "session_type": {"$in": ["TRAINING", "TRIAL"]},
                        "results_data.results.0": {"$exists": True},
                    },
                    {"_id": 1, "raceId": 1, "session_type": 1, "event_place": 1, "date": 1, "results_data.results": {"$slice": 1}},
                ).to_list(length=50)
            off_ids, off_race_types, off_place_dates = _build_official_prelim_coverage(
                raw_sessions + extra_official_docs
            )
            unmatched_prelim = [
                pd for pd in prelim_docs
                if not _is_prelim_covered_by_official(pd, off_ids, off_race_types, off_place_dates)
            ]
            if unmatched_prelim:
                raw_sessions = raw_sessions + unmatched_prelim
                if has_explicit_date_filter:
                    raw_sessions.sort(
                        key=lambda s: (str(s.get("date") or ""), str(s.get("time") or ""), str(s.get("_id") or "")),
                        reverse=True,
                    )
                else:
                    def _session_bucket_val(s: dict) -> int:
                        d_iso = str(s.get("date") or "")[:10]
                        if near_min <= d_iso <= near_max:
                            return 2
                        res_prev = (s.get("results_data") or {}).get("results")
                        if d_iso < near_min and isinstance(res_prev, list) and len(res_prev) > 0:
                            return 1
                        return 0

                    raw_sessions.sort(
                        key=lambda s: (
                            _session_bucket_val(s),
                            str(s.get("date") or ""),
                            str(s.get("time") or ""),
                            str(s.get("_id") or ""),
                        ),
                        reverse=True,
                    )

    deduped: dict = {}
    ordered_keys = []
    loaded_qua_event_ids: set[str] = set()
    loaded_qua_places_dates: list[tuple[str, datetime.date]] = []

    for session in raw_sessions:
        session["_id"] = str(session["_id"])
        res_preview = (session.get("results_data") or {}).get("results")
        has_results = bool(isinstance(res_preview, list) and len(res_preview) > 0)
        if _is_empty_tournament_aggregate_session(session, has_results):
            continue
        eff_canc = _apply_effective_cancellation(session, has_results)
        session["has_results"] = has_results
        session["awaiting_results"] = (not has_results) and (not eff_canc)
        session["documents_count"] = len(session.get("documents") or [])
        s_type_up = str(session.get("session_type") or "").strip().upper()
        if has_results and not eff_canc and s_type_up in {"QUA", "QUALIFICATION"}:
            ev_id_raw = str(session.get("event_id") or "").strip()
            if ev_id_raw:
                loaded_qua_event_ids.add(ev_id_raw)
            p_low = str(session.get("event_place") or "").strip().lower()
            d_obj = _parse_iso_date_safe(session.get("date"))
            if p_low and d_obj:
                loaded_qua_places_dates.append((p_low, d_obj))

        ko_codes = session.get("ko_startlist_fis_codes")
        session["_has_ko_codes"] = bool(isinstance(ko_codes, list) and len(ko_codes) > 0)
        session["has_ko"] = False
        session.pop("results_data", None)
        session.pop("documents", None)
        session.pop("ko_startlist_fis_codes", None)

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

    def _matches_loaded_qua(sess: dict) -> bool:
        ev_id_s = str(sess.get("event_id") or "").strip()
        if ev_id_s and ev_id_s in loaded_qua_event_ids:
            return True
        p_low_s = str(sess.get("event_place") or "").strip().lower()
        d_s = _parse_iso_date_safe(sess.get("date"))
        if p_low_s and d_s:
            for qp, qd in loaded_qua_places_dates:
                if qp == p_low_s and -3 <= (qd - d_s).days <= 2:
                    return True
        return False

    need_qua_check: list[dict] = []
    for session in out:
        has_ko_codes = bool(session.pop("_has_ko_codes", False))
        if not _is_tcs_ko_session(session):
            continue
        if has_ko_codes or _matches_loaded_qua(session):
            session["has_ko"] = True
        else:
            need_qua_check.append(session)

    if need_qua_check:
        or_clauses: list[dict] = []
        seen_ev_ids: set[str] = set()
        seen_place_ranges: set[tuple[str, str, str]] = set()
        for session in need_qua_check:
            ev_id_s = str(session.get("event_id") or "").strip()
            if ev_id_s and ev_id_s not in seen_ev_ids:
                seen_ev_ids.add(ev_id_s)
                or_clauses.append({"event_id": ev_id_s})
            p_clean = str(session.get("event_place") or "").strip()
            d_s = _parse_iso_date_safe(session.get("date"))
            if p_clean and d_s:
                d_from = (d_s - datetime.timedelta(days=3)).isoformat()
                d_to = (d_s + datetime.timedelta(days=2)).isoformat()
                pr_key = (p_clean.lower(), d_from, d_to)
                if pr_key not in seen_place_ranges:
                    seen_place_ranges.add(pr_key)
                    or_clauses.append({
                        "event_place": {"$regex": f"^{re.escape(p_clean)}$", "$options": "i"},
                        "category_code": "WC",
                        "date": {"$gte": d_from, "$lte": d_to},
                    })

        if or_clauses:
            qua_docs = await db["sessions"].find(
                {
                    "session_type": {"$in": ["QUA", "QUALIFICATION"]},
                    "is_cancelled": {"$ne": True},
                    "results_data.results.0": {"$exists": True},
                    "$or": or_clauses,
                },
                {"_id": 1, "event_id": 1, "event_place": 1, "date": 1},
            ).to_list(length=50)
            for qd_doc in qua_docs or []:
                ev_id_q = str(qd_doc.get("event_id") or "").strip()
                if ev_id_q:
                    loaded_qua_event_ids.add(ev_id_q)
                p_low_q = str(qd_doc.get("event_place") or "").strip().lower()
                d_obj_q = _parse_iso_date_safe(qd_doc.get("date"))
                if p_low_q and d_obj_q:
                    loaded_qua_places_dates.append((p_low_q, d_obj_q))

            for session in need_qua_check:
                if _matches_loaded_qua(session):
                    session["has_ko"] = True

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
        session = await db[LIVE_PRELIM_COLLECTION].find_one({"_id": session_id})

    if not session:
        raise HTTPException(status_code=404, detail="Nie znaleziono sesji")

    session["_id"] = str(session["_id"])
    has_results = bool((session.get("results_data") or {}).get("results"))
    _apply_effective_cancellation(session, has_results)
    resolved_summary = await _resolve_session_display_summary(db, session)
    if resolved_summary:
        if resolved_summary.get("event_place"):
            session["event_place"] = resolved_summary["event_place"]
        session["event_country"] = resolved_summary.get("event_country") or ""
        if not str(session.get("time") or "").strip() and resolved_summary.get("time"):
            session["time"] = resolved_summary["time"]
        had_hs = bool(session.get("hillSize"))
        if not had_hs and resolved_summary.get("hill_size"):
            session["hillSize"] = resolved_summary["hill_size"]
        if (not session.get("hillType") or not had_hs) and resolved_summary.get("hill_type"):
            session["hillType"] = resolved_summary["hill_type"]
        if not session.get("category_code") and resolved_summary.get("category_code"):
            session["category_code"] = resolved_summary["category_code"]
        session["tournament_tag"] = resolved_summary.get("tournament_tag")
        session["tournament_season"] = resolved_summary.get("tournament_season")
    session["has_results"] = has_results
    session["is_tcs_ko"] = bool(
        (resolved_summary or {}).get("is_tcs_ko") or _is_tcs_ko_session(session)
    )
    set_cached_value("medium", cache_key, session)
    return session


@router.get("/sessions/{session_id}/media-stats")
@limiter.limit("20/minute")
async def get_session_media_stats_endpoint(
    request: Request,
    session_id: str,
    lang: str = Query(default="pl", max_length=8),
    _user: Optional[dict] = Depends(get_current_user_optional),
):
    """Zwraca cachowane i przetłumaczone podsumowanie pliku FIS Media Stats (Ciekawostki) z linkiem do PDF."""
    db = request.app.database
    session = await db["sessions"].find_one(
        {"_id": session_id},
        {"_id": 1, "event_place": 1, "documents": 1},
    )
    if not session:
        raise HTTPException(status_code=404, detail="Nie znaleziono sesji")

    from app.services.media_stats_service import get_media_stats_summary
    return await get_media_stats_summary(db, session, lang=lang)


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
            session["live_finished_at"] = session.get("live_finished_at") or session["last_checked"]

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

        clear_cache("short")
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
    season: str = Field(default_factory=get_current_fis_season_code)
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
        clean_season = str(payload.season or get_current_fis_season_code()).strip()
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
            "_id": {"$not": {"$regex": TRAINING_SESSION_ID_SUFFIX_REGEX, "$options": "i"}},
            "season": clean_season,
            "category_code": clean_cat,
            "trainings_processed": {"$ne": True},
            "documents.type": {"$regex": TRAINING_PDF_TYPE_REGEX, "$options": "i"},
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
        clear_cache("short")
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


def _parse_iso_date_safe(value: Optional[str]) -> Optional[datetime.date]:
    if not value:
        return None
    raw = str(value).strip()[:10]
    try:
        return datetime.date.fromisoformat(raw)
    except ValueError:
        return None


def _safe_float(value) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", ".")
    if not s or s.lower() in {"nan", "none", "null", "-", "—", "dns", "dsq", "dnf"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(value) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if not s:
        return None
    m = re.match(r"^-?\d+", s)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


def _effective_session_results_status(doc: dict, has_results: bool) -> str:
    is_canc = bool(doc.get("is_cancelled") is True or (doc.get("results_data") or {}).get("is_cancelled") is True)
    if is_canc and not has_results:
        return "CANCELLED"
    raw = str(doc.get("results_status") or "").strip().upper()
    if raw in {"OFFICIAL", "PROVISIONAL", "CANCELLED", "PENDING"}:
        if raw == "PENDING" and has_results:
            return "OFFICIAL"
        return raw
    return "OFFICIAL" if has_results else "PENDING"


def _session_type_norm(doc: dict) -> str:
    st = str(doc.get("session_type") or "").strip().upper()
    sid = str(doc.get("_id") or "").upper()
    if st in {"QUA", "QUALIFICATION"}:
        return "QUA"
    if st == "TRAINING" or sid.endswith("_TRAINING"):
        return "TRAINING"
    if st == "TRIAL" or sid.endswith("_TRIAL"):
        return "TRIAL"
    if st == "COMPETITION":
        return "COMPETITION"
    return st or "OTHER"


def _session_sort_key(doc: dict) -> tuple:
    st = _session_type_norm(doc)
    type_order = {"TRAINING": 1, "TRIAL": 2, "QUA": 3, "COMPETITION": 4}.get(st, 5)
    date_str = str(doc.get("date") or "")[:10] or "9999-99-99"
    time_raw = str(doc.get("time") or "").strip()
    # Sesje PDF treningowe/próbne często dziedziczą datę i godzinę sesji nadrzędnej —
    # sortowanie po typie przed godziną w przypadku braku godziny lub identycznej godziny
    # gwarantuje kolejność: T1..Tn -> Trial -> QUA -> Konkurs.
    time_norm = time_raw[:5] if re.match(r"^\d{1,2}:\d{2}", time_raw) else ""
    if time_norm and len(time_norm) == 4:
        time_norm = "0" + time_norm
    phase_bucket = 0 if st in {"TRAINING", "TRIAL"} else 1
    fallback_time = {1: "00:00", 2: "01:00", 3: "12:00", 4: "18:00"}.get(type_order, "23:59")
    return (date_str, phase_bucket, time_norm or fallback_time, type_order, str(doc.get("title") or ""))


def _extract_session_weather(doc: dict) -> Optional[dict]:
    w = doc.get("weather")
    if not isinstance(w, dict) or not w:
        w = (doc.get("results_data") or {}).get("weather")
    if not isinstance(w, dict) or not w:
        return None
    cleaned = {k: v for k, v in w.items() if v is not None and str(v).strip() != ""}
    return cleaned or None


def _extract_athlete_jumps(row: dict) -> list[dict]:
    raw_jumps = row.get("jumps")
    out: list[dict] = []
    if isinstance(raw_jumps, list) and len(raw_jumps) > 0:
        for idx, j in enumerate(raw_jumps, start=1):
            if not isinstance(j, dict):
                continue
            rnd_raw = j.get("round")
            rnd_val = _safe_int(rnd_raw) if rnd_raw is not None else idx
            if rnd_val is None:
                rnd_val = idx
            jump_obj: dict = {
                "round": rnd_val,
                "distance": _safe_float(j.get("distance")),
                "points": _safe_float(j.get("points")),
                "rank": _safe_int(j.get("rank")),
                "status": str(j.get("status") or "").strip() or None,
            }
            for tk in ("speed", "wind", "wind_comp", "gate", "gate_comp"):
                val = j.get(tk)
                if val is not None and str(val).strip() != "":
                    if tk == "gate":
                        jump_obj[tk] = val
                    else:
                        fval = _safe_float(val)
                        jump_obj[tk] = fval if fval is not None else val
            out.append(jump_obj)
        return out

    # Fallback dla starszych dokumentów zawierających tylko listę distances
    raw_dists = row.get("distances")
    if isinstance(raw_dists, list) and len(raw_dists) > 0:
        for idx, d in enumerate(raw_dists, start=1):
            out.append({
                "round": idx,
                "distance": _safe_float(d),
                "points": None,
                "rank": None,
                "status": None,
            })
    return out


def _dedup_weekend_docs(docs: list[dict]) -> list[dict]:
    deduped: dict = {}
    for doc in docs:
        doc["_id"] = str(doc["_id"])
        has_res = bool((doc.get("results_data") or {}).get("results"))
        dkey = _dedup_session_key(doc)
        prev = deduped.get(dkey)
        if prev is None:
            deduped[dkey] = doc
        else:
            prev_has = bool((prev.get("results_data") or {}).get("results"))
            prev_non_live = 0 if str(prev.get("results_source") or "").upper() == "LIVE" else 1
            curr_non_live = 0 if str(doc.get("results_source") or "").upper() == "LIVE" else 1
            prev_off = 1 if str(prev.get("results_status") or "").upper() == "OFFICIAL" else 0
            curr_off = 1 if str(doc.get("results_status") or "").upper() == "OFFICIAL" else 0
            prev_score = (1 if prev_has else 0, prev_non_live, prev_off, str(prev.get("last_checked") or ""))
            curr_score = (1 if has_res else 0, curr_non_live, curr_off, str(doc.get("last_checked") or ""))
            if curr_score > prev_score:
                deduped[dkey] = doc
    return list(deduped.values())


async def _build_weekend_summary_payload(
    db,
    event_key: str,
    category: Optional[str] = None,
) -> dict:
    """
    Wspólny helper budujący zbiorczą tabelę wszystkich serii weekendu
    (używany przez /summary oraz /export).
    """
    raw_key = str(event_key or "").strip()
    if not raw_key:
        raise HTTPException(status_code=400, detail="Brak identyfikatora weekendu.")

    clean_cat_filter = str(category or "").strip().upper() or None
    cache_key = f"weekend_summary_v1_{raw_key}_{clean_cat_filter or 'ALL'}"
    cached = get_cached_value("medium", cache_key)
    if cached is not None:
        return cached

    proj = {
        "_id": 1,
        "title": 1,
        "date": 1,
        "time": 1,
        "event_id": 1,
        "event_place": 1,
        "event_country": 1,
        "category_code": 1,
        "session_type": 1,
        "hillType": 1,
        "hillSize": 1,
        "season": 1,
        "raceId": 1,
        "codex": 1,
        "raceUrl": 1,
        "gender": 1,
        "is_cancelled": 1,
        "results_status": 1,
        "results_source": 1,
        "last_checked": 1,
        "weather": 1,
        "results_data": 1,
    }

    primary_docs: list[dict] = []
    ev_candidate = raw_key[3:] if raw_key.lower().startswith("ev_") else raw_key

    # 1. Próba dopasowania po event_id (lub fallback place__date)
    if "__" in raw_key:
        place_part, date_part = raw_key.split("__", 1)
        place_clean = place_part.replace("_", " ").strip()
        ref_date = _parse_iso_date_safe(date_part)
        fb_query: dict = {}
        if place_clean:
            fb_query["event_place"] = {"$regex": f"^{re.escape(place_clean)}$", "$options": "i"}
        if clean_cat_filter:
            fb_query["category_code"] = clean_cat_filter
        if ref_date:
            fb_query["date"] = {
                "$gte": (ref_date - datetime.timedelta(days=3)).isoformat(),
                "$lte": (ref_date + datetime.timedelta(days=3)).isoformat(),
            }
        if fb_query:
            primary_docs = await db["sessions"].find(fb_query, proj).to_list(length=100)
            # Jeśli którakolwiek sesja ma event_id, rozszerz o pełen event_id
            found_ev_ids = list({str(d.get("event_id")).strip() for d in primary_docs if d.get("event_id")})
            if found_ev_ids:
                ev_variants: list = []
                for fid in found_ev_ids:
                    ev_variants.append(fid)
                    if fid.isdigit():
                        ev_variants.append(int(fid))
                extra_ev = await db["sessions"].find({"event_id": {"$in": ev_variants}}, proj).to_list(length=100)
                primary_docs.extend(extra_ev)
    else:
        ev_variants = [ev_candidate]
        if ev_candidate.isdigit():
            ev_variants.append(int(ev_candidate))
        primary_docs = await db["sessions"].find({"event_id": {"$in": ev_variants}}, proj).to_list(length=100)

    if not primary_docs:
        raise HTTPException(status_code=404, detail="Nie znaleziono sesji dla wskazanego weekendu.")

    # 2. Dołączanie sesji TRAINING / TRIAL (często mają event_id=None w MongoDB!)
    race_ids = list({str(d.get("raceId")).strip() for d in primary_docs if d.get("raceId")})
    places_raw = list({str(d.get("event_place") or "").strip() for d in primary_docs if d.get("event_place")})
    parsed_dates = [dt for dt in (_parse_iso_date_safe(d.get("date")) for d in primary_docs) if dt is not None]
    seasons = list({str(d.get("season")).strip() for d in primary_docs if d.get("season")})

    or_clauses: list[dict] = []
    if race_ids:
        or_clauses.append({"raceId": {"$in": race_ids}})
    if places_raw and parsed_dates:
        win_min = (min(parsed_dates) - datetime.timedelta(days=2)).isoformat()
        win_max = (max(parsed_dates) + datetime.timedelta(days=1)).isoformat()
        for pl_name in places_raw:
            place_clause: dict = {
                "event_place": {"$regex": f"^{re.escape(pl_name)}$", "$options": "i"},
                "date": {"$gte": win_min, "$lte": win_max},
            }
            if seasons:
                s_vals: list = []
                for sv in seasons:
                    s_vals.append(sv)
                    if sv.isdigit():
                        s_vals.append(int(sv))
                place_clause["season"] = {"$in": s_vals}
            or_clauses.append(place_clause)

    extra_training_docs: list[dict] = []
    if or_clauses:
        tr_query = {
            "$and": [
                {
                    "$or": [
                        {"session_type": {"$regex": "^(TRAINING|TRIAL)$", "$options": "i"}},
                        {"_id": {"$regex": TRAINING_SESSION_ID_SUFFIX_REGEX, "$options": "i"}},
                    ]
                },
                {"$or": or_clauses},
            ]
        }
        extra_training_docs = await db["sessions"].find(tr_query, proj).to_list(length=100)
        try:
            prelim_training_docs = await db[LIVE_PRELIM_COLLECTION].find(tr_query, proj).to_list(length=50)
        except Exception:
            prelim_training_docs = []
    else:
        prelim_training_docs = []

    all_docs_by_id: dict[str, dict] = {}
    for d in primary_docs + extra_training_docs:
        all_docs_by_id[str(d["_id"])] = d

    if prelim_training_docs:
        off_ids, off_race_types, off_place_dates = _build_official_prelim_coverage(
            list(all_docs_by_id.values())
        )
        for pd in prelim_training_docs:
            pid = str(pd.get("_id") or "")
            if not pid or pid in all_docs_by_id:
                continue
            if not (pd.get("results_data") or {}).get("results"):
                continue
            if _is_prelim_covered_by_official(pd, off_ids, off_race_types, off_place_dates):
                continue
            all_docs_by_id[pid] = pd

    deduped_docs = _dedup_weekend_docs(list(all_docs_by_id.values()))
    deduped_docs.sort(key=_session_sort_key)

    # Metadane weekendu
    meta_doc = next((d for d in deduped_docs if _session_type_norm(d) == "COMPETITION"), deduped_docs[0])
    place_out = str(meta_doc.get("event_place") or "").strip()
    country_out = str(meta_doc.get("event_country") or "").strip().upper()
    season_out = str(meta_doc.get("season") or "").strip()
    category_out = str(meta_doc.get("category_code") or "").strip().upper()
    resolved_ev_id = next((str(d.get("event_id")).strip() for d in deduped_docs if d.get("event_id")), None)
    all_dates = sorted({str(d.get("date") or "")[:10] for d in deduped_docs if d.get("date")})
    min_date_str = all_dates[0] if all_dates else ""
    max_date_str = all_dates[-1] if all_dates else min_date_str

    # Budowanie kolumn i mapowanie wyników zawodników
    columns: list[dict] = []
    pending_sessions: list[dict] = []
    athletes_map: dict[str, dict] = {}

    training_counter = 0
    trial_counter = 0
    qua_counter = 0
    comp_counter = 0

    def _get_or_create_athlete(row: dict) -> tuple[str, dict]:
        fis_raw = row.get("fis_code")
        fis_str = str(fis_raw).strip() if fis_raw is not None and str(fis_raw).strip() != "" else None
        name_raw = str(row.get("name") or "").strip()
        country_raw = str(row.get("country") or "").strip().upper()
        ath_key = f"fis_{fis_str}" if fis_str else f"nc_{_norm_weekend_text(name_raw)}__{country_raw}"
        existing = athletes_map.get(ath_key)
        if existing is not None:
            if not existing.get("country") and country_raw:
                existing["country"] = country_raw
            if not existing.get("fis_code") and fis_str:
                existing["fis_code"] = _safe_int(fis_str) if fis_str.isdigit() else fis_str
            return ath_key, existing

        new_entry = {
            "key": ath_key,
            "fis_code": (_safe_int(fis_str) if fis_str and fis_str.isdigit() else fis_str),
            "name": name_raw,
            "country": country_raw,
            "cells": {},
            "weekend_wc_points": 0.0,
            "best_total_points": None,
            "best_comp_points": None,
            "best_any_points": None,
            "best_rank": None,
            "best_comp_rank": None,
            "best_distance": None,
            "comp_count": 0,
            "jump_count": 0,
        }
        athletes_map[ath_key] = new_entry
        return ath_key, new_entry

    for doc in deduped_docs:
        sid = str(doc["_id"])
        st = _session_type_norm(doc)
        res_list = (doc.get("results_data") or {}).get("results") or []
        has_results = isinstance(res_list, list) and len(res_list) > 0
        eff_status = _effective_session_results_status(doc, has_results)
        weather = _extract_session_weather(doc)
        sess_meta = {
            "session_id": sid,
            "title": str(doc.get("title") or "").strip(),
            "session_type": st,
            "date": str(doc.get("date") or "")[:10],
            "time": str(doc.get("time") or "").strip() or None,
            "hill_size": doc.get("hillSize"),
            "hill_type": doc.get("hillType"),
            "results_status": eff_status,
            "results_source": doc.get("results_source"),
            "race_url": doc.get("raceUrl"),
            "weather": weather,
        }

        if not has_results:
            pending_sessions.append(sess_meta)
            continue

        # Wykryj rundy obecne w tej sesji
        rows_with_jumps = [(row, _extract_athlete_jumps(row)) for row in res_list if isinstance(row, dict)]
        max_rounds = max((len(js) for _, js in rows_with_jumps), default=1)
        if max_rounds < 1:
            max_rounds = 1

        if st == "TRAINING":
            group_key = f"grp_tr_{sid}"
            for r_idx in range(1, max_rounds + 1):
                training_counter += 1
                col_key = f"T{training_counter}"
                columns.append({
                    "key": col_key,
                    "label": col_key,
                    "group_key": group_key,
                    "group_type": "TRAINING",
                    "group_index": training_counter,
                    "sub_type": "jump",
                    "round_index": r_idx,
                    **sess_meta,
                })
                for row, jumps in rows_with_jumps:
                    _, ath = _get_or_create_athlete(row)
                    j = jumps[r_idx - 1] if r_idx - 1 < len(jumps) else None
                    if j is None:
                        continue
                    dist = j.get("distance")
                    pts = j.get("points")
                    cell = {**j, "session_id": sid, "type": "jump"}
                    if cell.get("status") is None and row.get("status"):
                        cell["status"] = str(row.get("status")).strip() or None
                    ath["cells"][col_key] = cell
                    if dist is not None and dist > 0:
                        ath["jump_count"] += 1
                        if ath["best_distance"] is None or dist > ath["best_distance"]:
                            ath["best_distance"] = dist
                    if pts is not None and (ath["best_any_points"] is None or pts > ath["best_any_points"]):
                        ath["best_any_points"] = pts

        elif st == "TRIAL":
            group_key = f"grp_trial_{sid}"
            for r_idx in range(1, max_rounds + 1):
                trial_counter += 1
                col_key = f"TRIAL_{trial_counter}"
                lbl = "Trial" if (trial_counter == 1 and max_rounds == 1) else f"Trial {trial_counter}"
                columns.append({
                    "key": col_key,
                    "label": lbl,
                    "group_key": group_key,
                    "group_type": "TRIAL",
                    "group_index": trial_counter,
                    "sub_type": "jump",
                    "round_index": r_idx,
                    **sess_meta,
                })
                for row, jumps in rows_with_jumps:
                    _, ath = _get_or_create_athlete(row)
                    j = jumps[r_idx - 1] if r_idx - 1 < len(jumps) else None
                    if j is None:
                        continue
                    dist = j.get("distance")
                    pts = j.get("points")
                    cell = {**j, "session_id": sid, "type": "jump"}
                    if cell.get("status") is None and row.get("status"):
                        cell["status"] = str(row.get("status")).strip() or None
                    ath["cells"][col_key] = cell
                    if dist is not None and dist > 0:
                        ath["jump_count"] += 1
                        if ath["best_distance"] is None or dist > ath["best_distance"]:
                            ath["best_distance"] = dist
                    if pts is not None and (ath["best_any_points"] is None or pts > ath["best_any_points"]):
                        ath["best_any_points"] = pts

        elif st == "QUA":
            qua_counter += 1
            group_key = f"grp_qua_{sid}"
            col_key = f"QUA_{qua_counter}"
            columns.append({
                "key": col_key,
                "label": "QUA" if qua_counter == 1 else f"Q{qua_counter}",
                "group_key": group_key,
                "group_type": "QUA",
                "group_index": qua_counter,
                "sub_type": "jump",
                "round_index": 1,
                **sess_meta,
            })
            for row, jumps in rows_with_jumps:
                _, ath = _get_or_create_athlete(row)
                j = jumps[0] if jumps else None
                tot_pts = _safe_float(row.get("total_points"))
                rk = _safe_int(row.get("rank"))
                row_status = str(row.get("status") or "").strip() or None
                if j is not None:
                    cell = {**j, "session_id": sid, "type": "jump"}
                    if cell.get("points") is None and tot_pts is not None:
                        cell["points"] = tot_pts
                    if cell.get("rank") is None and rk is not None:
                        cell["rank"] = rk
                    if cell.get("status") is None and row_status:
                        cell["status"] = row_status
                elif tot_pts is not None or rk is not None or row_status:
                    cell = {
                        "session_id": sid,
                        "type": "jump",
                        "round": 1,
                        "distance": None,
                        "points": tot_pts,
                        "rank": rk,
                        "status": row_status,
                    }
                else:
                    continue
                ath["cells"][col_key] = cell
                dist = cell.get("distance")
                pts = cell.get("points")
                if dist is not None and dist > 0:
                    ath["jump_count"] += 1
                    if ath["best_distance"] is None or dist > ath["best_distance"]:
                        ath["best_distance"] = dist
                if pts is not None and (ath["best_any_points"] is None or pts > ath["best_any_points"]):
                    ath["best_any_points"] = pts
                if rk is not None and rk > 0 and (ath["best_rank"] is None or rk < ath["best_rank"]):
                    ath["best_rank"] = rk

        else:
            # COMPETITION (lub inny typ konkursowy)
            comp_counter += 1
            group_key = f"grp_comp_{sid}"
            for r_idx in range(1, max_rounds + 1):
                col_key = f"C{comp_counter}_S{r_idx}"
                columns.append({
                    "key": col_key,
                    "label": f"S{r_idx}",
                    "group_key": group_key,
                    "group_type": "COMPETITION",
                    "group_index": comp_counter,
                    "sub_type": "jump",
                    "round_index": r_idx,
                    **sess_meta,
                })
                for row, jumps in rows_with_jumps:
                    _, ath = _get_or_create_athlete(row)
                    j = jumps[r_idx - 1] if r_idx - 1 < len(jumps) else None
                    if j is None:
                        continue
                    cell = {**j, "session_id": sid, "type": "jump"}
                    if cell.get("status") is None and row.get("status"):
                        cell["status"] = str(row.get("status")).strip() or None
                    ath["cells"][col_key] = cell
                    dist = cell.get("distance")
                    pts = cell.get("points")
                    if dist is not None and dist > 0:
                        ath["jump_count"] += 1
                        if ath["best_distance"] is None or dist > ath["best_distance"]:
                            ath["best_distance"] = dist
                    if pts is not None and (ath["best_any_points"] is None or pts > ath["best_any_points"]):
                        ath["best_any_points"] = pts

            tot_key = f"C{comp_counter}_TOTAL"
            columns.append({
                "key": tot_key,
                "label": "Suma",
                "group_key": group_key,
                "group_type": "COMPETITION",
                "group_index": comp_counter,
                "sub_type": "total",
                **sess_meta,
            })

            wc_key = f"C{comp_counter}_WC"
            columns.append({
                "key": wc_key,
                "label": "Pkt PŚ",
                "group_key": group_key,
                "group_type": "COMPETITION",
                "group_index": comp_counter,
                "sub_type": "wc_pts",
                **sess_meta,
            })

            for row, _ in rows_with_jumps:
                _, ath = _get_or_create_athlete(row)
                tot_pts = _safe_float(row.get("total_points"))
                comp_pts = _safe_float(row.get("competition_points"))
                if comp_pts is None:
                    comp_pts = 0.0
                rk = _safe_int(row.get("rank"))
                row_status = str(row.get("status") or "").strip() or None
                ath["cells"][tot_key] = {
                    "session_id": sid,
                    "type": "total",
                    "points": tot_pts,
                    "rank": rk,
                    "status": row_status,
                }
                ath["cells"][wc_key] = {
                    "session_id": sid,
                    "type": "wc_pts",
                    "points": comp_pts,
                    "rank": rk,
                    "status": row_status,
                }
                ath["comp_count"] += 1
                ath["weekend_wc_points"] = round(ath["weekend_wc_points"] + comp_pts, 2)
                if tot_pts is not None:
                    if ath["best_comp_points"] is None or tot_pts > ath["best_comp_points"]:
                        ath["best_comp_points"] = tot_pts
                    if ath["best_any_points"] is None or tot_pts > ath["best_any_points"]:
                        ath["best_any_points"] = tot_pts
                if rk is not None and rk > 0:
                    if ath["best_comp_rank"] is None or rk < ath["best_comp_rank"]:
                        ath["best_comp_rank"] = rk
                    if ath["best_rank"] is None or rk < ath["best_rank"]:
                        ath["best_rank"] = rk

    # Sortowanie zawodników: suma pkt PŚ weekendu -> najlepsza nota konkursu/sesji -> najlepsze miejsce -> najdłuższy skok -> nazwisko
    athletes_out = list(athletes_map.values())
    for a in athletes_out:
        a["best_total_points"] = a["best_comp_points"] if a["best_comp_points"] is not None else a["best_any_points"]
        a["best_rank"] = a["best_comp_rank"] if a["best_comp_rank"] is not None else a["best_rank"]
        a.pop("best_comp_points", None)
        a.pop("best_any_points", None)
        a.pop("best_comp_rank", None)

    athletes_out.sort(
        key=lambda a: (
            -(a.get("weekend_wc_points") or 0.0),
            0 if a.get("best_total_points") is not None else 1,
            -(a.get("best_total_points") or 0.0),
            0 if a.get("best_rank") is not None else 1,
            a.get("best_rank") or 9999,
            0 if a.get("best_distance") is not None else 1,
            -(a.get("best_distance") or 0.0),
            _norm_weekend_text(a.get("name")),
        )
    )

    # Normalizacja etykiet jeśli była dokładnie 1 sesja Trial / 1 QUA itp.
    # (np. gdy były 2 sesje Trial z 1 rundą -> "Trial 1", "Trial 2")
    if trial_counter > 1:
        t_idx = 0
        for col in columns:
            if col["group_type"] == "TRIAL":
                t_idx += 1
                col["label"] = f"Trial {t_idx}"

    # Jeśli były 2 kwalifikacje, ujednolić pierwszą z "QUA" na "Q1"
    if qua_counter > 1:
        q_idx = 0
        for col in columns:
            if col["group_type"] == "QUA":
                q_idx += 1
                col["label"] = f"Q{q_idx}"

    date_range_label = (
        f"{min_date_str} – {max_date_str}" if (min_date_str and max_date_str and min_date_str != max_date_str) else min_date_str
    )

    payload = {
        "event_key": raw_key,
        "event_id": resolved_ev_id,
        "place": place_out,
        "country": country_out,
        "season": season_out,
        "category_code": category_out,
        "date_range": {
            "min": min_date_str,
            "max": max_date_str,
            "label": date_range_label,
        },
        "competitions_count": comp_counter,
        "sessions_count": len(deduped_docs),
        "columns": columns,
        "pending_sessions": pending_sessions,
        "athletes": athletes_out,
    }
    set_cached_value("medium", cache_key, payload)
    return payload


@router.get("/weekend/{event_key}/summary")
@limiter.limit("60/minute")
async def get_weekend_summary(
    request: Request,
    event_key: str,
    category: Optional[str] = Query(default=None),
):
    """
    Zwraca zbiorczą tabelę wszystkich serii weekendu (Trening 1..N, Seria próbna,
    Kwalifikacje, Konkurs 1..N: S1, S2, Suma, Pkt PŚ) z pełną kompatybilnością wsteczną.
    Dołącza również sesje TRAINING/TRIAL mające event_id=None poprzez raceId lub
    (ta sama miejscowość + okno dat [min_date - 1d, max_date + 1d]).
    """
    return await _build_weekend_summary_payload(request.app.database, event_key, category)


def _format_export_col_prefix(col: dict, comp_count: int) -> str:
    g_type = str(col.get("group_type") or "").upper()
    g_idx = col.get("group_index") or 1
    lbl = str(col.get("label") or "").strip()
    if g_type == "TRAINING":
        return lbl or f"T{g_idx}"
    if g_type == "TRIAL":
        return lbl.replace("Trial", "Próbna") if lbl else f"Próbna {g_idx}"
    if g_type == "QUA":
        return lbl or f"Q{g_idx}"
    if g_type == "COMPETITION":
        comp_prefix = f"K{g_idx}" if comp_count > 1 else "K"
        if col.get("sub_type") == "jump":
            return f"{comp_prefix} {lbl}" if lbl else f"{comp_prefix} S{col.get('round_index') or 1}"
        return comp_prefix
    return lbl or g_type or "Sesja"


def _format_export_session_name(col: dict, comp_count: int) -> str:
    g_type = str(col.get("group_type") or "").upper()
    g_idx = col.get("group_index") or 1
    if g_type == "TRAINING":
        return f"Trening ({col.get('label') or f'T{g_idx}'})"
    if g_type == "TRIAL":
        return "Seria próbna" if g_idx == 1 else f"Seria próbna {g_idx}"
    if g_type == "QUA":
        return "Kwalifikacje" if g_idx == 1 else f"Kwalifikacje {g_idx}"
    if g_type == "COMPETITION":
        return f"Konkurs {g_idx}" if comp_count > 1 else "Konkurs"
    return str(col.get("title") or g_type or "Sesja")


def _build_weekend_excel_bytes(
    summary: dict,
    include_price: bool = False,
    prices_by_fis: Optional[dict] = None,
    prices_by_name: Optional[dict] = None,
) -> io.BytesIO:
    """Generuje natywny plik Excel (.xlsx) z tabelą weekendową oraz arkuszem szczegółów skoków."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    prices_by_fis = prices_by_fis or {}
    prices_by_name = prices_by_name or {}

    wb = Workbook()
    ws = wb.active
    ws.title = "Tabela weekendowa"

    header_font = Font(bold=True, color="0F172A", size=10)
    header_fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

    comp_count = int(summary.get("competitions_count") or 0)
    columns = summary.get("columns") or []
    athletes = summary.get("athletes") or []

    # Budowa nagłówków i deskryptorów kolumn
    headers: list[str] = ["Zawodnik", "Kraj"]
    col_specs: list[tuple] = [("name", None), ("country", None)]
    if include_price:
        headers.append("Cena ESM")
        col_specs.append(("price", None))

    for col in columns:
        prefix = _format_export_col_prefix(col, comp_count)
        sub_type = col.get("sub_type")
        ckey = col.get("key")
        if sub_type == "jump":
            headers.extend([f"{prefix} Dystans [m]", f"{prefix} Nota", f"{prefix} Msc."])
            col_specs.extend([
                ("cell_dist", ckey),
                ("cell_pts", ckey),
                ("cell_rank", ckey),
            ])
        elif sub_type == "total":
            headers.extend([f"{prefix} Nota", f"{prefix} Msc."])
            col_specs.extend([
                ("cell_pts", ckey),
                ("cell_rank", ckey),
            ])
        elif sub_type == "wc_pts":
            headers.append(f"{prefix} Pkt PŚ")
            col_specs.append(("cell_wc", ckey))

    headers.extend([
        "Suma Pkt PŚ weekendu",
        "Liczba skoków",
        "Najlepszy skok [m]",
        "Najlepsza nota",
    ])
    col_specs.extend([
        ("weekend_wc", None),
        ("jump_count", None),
        ("best_dist", None),
        ("best_total", None),
    ])

    ws.append(headers)
    ws.row_dimensions[1].height = 28
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.font = header_font
        c.fill = header_fill
        c.alignment = header_align

    def _lookup_price(ath: dict) -> Optional[float]:
        fis = ath.get("fis_code")
        if fis is not None:
            p = prices_by_fis.get(str(fis).strip())
            if p is not None:
                return float(p)
        nm = _norm_weekend_text(ath.get("name"))
        if nm:
            p = prices_by_name.get(nm)
            if p is not None:
                return float(p)
        return None

    for row_idx, ath in enumerate(athletes, start=2):
        cells = ath.get("cells") or {}
        row_vals: list = []
        col_formats: list[Optional[str]] = []
        for spec_kind, ckey in col_specs:
            if spec_kind == "name":
                row_vals.append(ath.get("name") or "")
                col_formats.append(None)
            elif spec_kind == "country":
                row_vals.append(ath.get("country") or "")
                col_formats.append(None)
            elif spec_kind == "price":
                val = _lookup_price(ath)
                row_vals.append(round(val, 1) if val is not None else None)
                col_formats.append("0.0")
            elif spec_kind == "cell_dist":
                val = (cells.get(ckey) or {}).get("distance")
                row_vals.append(round(float(val), 1) if isinstance(val, (int, float)) else None)
                col_formats.append("0.0")
            elif spec_kind == "cell_pts":
                val = (cells.get(ckey) or {}).get("points")
                row_vals.append(round(float(val), 1) if isinstance(val, (int, float)) else None)
                col_formats.append("0.0")
            elif spec_kind == "cell_rank":
                val = (cells.get(ckey) or {}).get("rank")
                row_vals.append(int(val) if isinstance(val, int) and val > 0 else None)
                col_formats.append("0")
            elif spec_kind == "cell_wc":
                val = (cells.get(ckey) or {}).get("points")
                row_vals.append(float(val) if isinstance(val, (int, float)) else None)
                col_formats.append("0")
            elif spec_kind == "weekend_wc":
                val = ath.get("weekend_wc_points")
                row_vals.append(float(val) if isinstance(val, (int, float)) else 0.0)
                col_formats.append("0")
            elif spec_kind == "jump_count":
                val = ath.get("jump_count")
                row_vals.append(int(val) if isinstance(val, int) else 0)
                col_formats.append("0")
            elif spec_kind == "best_dist":
                val = ath.get("best_distance")
                row_vals.append(round(float(val), 1) if isinstance(val, (int, float)) else None)
                col_formats.append("0.0")
            elif spec_kind == "best_total":
                val = ath.get("best_total_points")
                row_vals.append(round(float(val), 1) if isinstance(val, (int, float)) else None)
                col_formats.append("0.0")

        ws.append(row_vals)
        for c_i, fmt in enumerate(col_formats, start=1):
            if fmt is not None:
                ws.cell(row=row_idx, column=c_i).number_format = fmt

    total_rows = max(len(athletes) + 1, 1)
    total_cols = len(headers)
    if total_cols > 0:
        ws.auto_filter.ref = f"A1:{get_column_letter(total_cols)}{total_rows}"
    ws.freeze_panes = "C2"

    # Auto-szerokości kolumn (arkusz 1)
    for col_idx in range(1, total_cols + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for row_i in range(1, min(total_rows, 150) + 1):
            val = ws.cell(row=row_i, column=col_idx).value
            if val is not None:
                s = str(val)
                if len(s) > max_len:
                    max_len = len(s)
        ws.column_dimensions[col_letter].width = max(9, min(32, max_len + 3))

    # Arkusz 2: Szczegóły skoków (wiersz = 1 skok — idealne pod tabele przestawne)
    ws_j = wb.create_sheet(title="Szczegóły skoków")
    j_headers = [
        "Zawodnik",
        "Kraj",
        "Sesja",
        "Runda",
        "Data",
        "Dystans [m]",
        "Nota",
        "Msc.",
        "Status",
        "Prędkość [km/h]",
        "Wiatr [m/s]",
        "Komp. wiatru",
        "Belka",
        "Komp. belki",
    ]
    ws_j.append(j_headers)
    ws_j.row_dimensions[1].height = 24
    for col_idx in range(1, len(j_headers) + 1):
        c = ws_j.cell(row=1, column=col_idx)
        c.font = header_font
        c.fill = header_fill
        c.alignment = header_align

    jump_cols = [c for c in columns if c.get("sub_type") == "jump"]
    j_row_idx = 1
    for ath in athletes:
        cells = ath.get("cells") or {}
        for col in jump_cols:
            cell = cells.get(col.get("key"))
            if not cell:
                continue
            j_row_idx += 1
            sess_name = _format_export_session_name(col, comp_count)
            rnd_val = cell.get("round") or col.get("round_index")
            dist = cell.get("distance")
            pts = cell.get("points")
            rk = cell.get("rank")
            spd = cell.get("speed")
            wnd = cell.get("wind")
            wcmp = cell.get("wind_comp")
            gate = cell.get("gate")
            gcmp = cell.get("gate_comp")
            ws_j.append([
                ath.get("name") or "",
                ath.get("country") or "",
                sess_name,
                int(rnd_val) if isinstance(rnd_val, int) else (str(rnd_val) if rnd_val is not None else None),
                col.get("date") or "",
                round(float(dist), 1) if isinstance(dist, (int, float)) else None,
                round(float(pts), 1) if isinstance(pts, (int, float)) else None,
                int(rk) if isinstance(rk, int) and rk > 0 else None,
                cell.get("status") or "",
                round(float(spd), 1) if isinstance(spd, (int, float)) else None,
                round(float(wnd), 2) if isinstance(wnd, (int, float)) else None,
                round(float(wcmp), 1) if isinstance(wcmp, (int, float)) else None,
                gate if gate is not None else None,
                round(float(gcmp), 1) if isinstance(gcmp, (int, float)) else None,
            ])
            ws_j.cell(row=j_row_idx, column=6).number_format = "0.0"
            ws_j.cell(row=j_row_idx, column=7).number_format = "0.0"
            ws_j.cell(row=j_row_idx, column=8).number_format = "0"
            ws_j.cell(row=j_row_idx, column=10).number_format = "0.0"
            ws_j.cell(row=j_row_idx, column=11).number_format = "0.00"
            ws_j.cell(row=j_row_idx, column=12).number_format = "0.0"
            ws_j.cell(row=j_row_idx, column=14).number_format = "0.0"

    ws_j.auto_filter.ref = f"A1:{get_column_letter(len(j_headers))}{max(j_row_idx, 1)}"
    ws_j.freeze_panes = "C2"
    for col_idx in range(1, len(j_headers) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for row_i in range(1, min(j_row_idx, 200) + 1):
            val = ws_j.cell(row=row_i, column=col_idx).value
            if val is not None:
                s = str(val)
                if len(s) > max_len:
                    max_len = len(s)
        ws_j.column_dimensions[col_letter].width = max(9, min(30, max_len + 3))

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


@router.get("/weekend/{event_key}/export")
@limiter.limit("20/minute")
async def export_weekend_summary_excel(
    request: Request,
    event_key: str,
    category: Optional[str] = Query(default=None),
    user: Optional[dict] = Depends(get_current_user_optional),
):
    """Eksportuje zbiorczą tabelę weekendową do natywnego pliku .xlsx z AutoFilter i zamrożonymi nagłówkami."""
    db = request.app.database
    summary = await _build_weekend_summary_payload(db, event_key, category)

    include_price = bool(user and is_pro_role(user.get("role")))
    prices_by_fis: dict[str, float] = {}
    prices_by_name: dict[str, float] = {}
    if include_price:
        cursor = db["athletes"].find(
            {"price": {"$exists": True, "$gt": 0}, "isDisabled": False},
            {"full_name": 1, "fis_code": 1, "price": 1, "_id": 0},
        )
        ath_prices = await cursor.to_list(length=1500)
        for ap in ath_prices:
            pr = _safe_float(ap.get("price"))
            if pr is None:
                continue
            if ap.get("fis_code") is not None:
                prices_by_fis[str(ap.get("fis_code")).strip()] = pr
            nm = _norm_weekend_text(ap.get("full_name"))
            if nm:
                prices_by_name[nm] = pr

    buf = await asyncio.to_thread(
        _build_weekend_excel_bytes,
        summary,
        include_price,
        prices_by_fis,
        prices_by_name,
    )

    def _slug_part(val: Optional[str]) -> str:
        raw = str(val or "").strip()
        if not raw:
            return ""
        raw = raw.translate(str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ"))
        ascii_val = unicodedata.normalize("NFKD", raw).encode("ASCII", "ignore").decode("ascii")
        return re.sub(r"[^a-zA-Z0-9-]+", "_", ascii_val).strip("_")

    place_part = _slug_part(summary.get("place"))
    hs_raw = next(
        (str(col.get("hill_size")).strip() for col in (summary.get("columns") or []) if col.get("hill_size")),
        "",
    )
    hs_digits = re.sub(r"[^0-9]", "", hs_raw)
    hs_part = f"HS{hs_digits}" if hs_digits else _slug_part(hs_raw)
    season_part = _slug_part(str(summary.get("season") or "").replace("/", "-"))
    cat_part = _slug_part(summary.get("category_code") or category).upper()
    filename_parts = [p for p in (place_part, hs_part, season_part, cat_part) if p]
    if filename_parts:
        filename = f"{'_'.join(filename_parts)}.xlsx"
    else:
        safe_key = re.sub(r"[^a-zA-Z0-9._-]", "_", str(event_key).strip()) or "summary"
        filename = f"weekend_{safe_key}.xlsx"
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/live-status")
@limiter.limit("60/minute")
async def get_live_status_endpoint(
    request: Request,
    category: Optional[str] = Query(default=None),
    user: dict = Depends(get_current_user),
):
    """Lekki status LIVE dla menu (cache 15 s, wyłącznie dla zalogowanych)."""
    db = request.app.database
    return await get_live_status(db, category=category)


@router.get("/live-results")
@limiter.limit("60/minute")
async def get_live_results_endpoint(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    codex_override: Optional[str] = Query(default=None),
    category: str = Query(default="WC"),
    user: dict = Depends(get_current_user),
):
    """Zwraca znormalizowany snapshot wyników LIVE z prywatnego proxy (bez źródłowych URL-i)."""
    if codex_override is not None and str(codex_override).strip() != "":
        if str(user.get("role") or "").strip().upper() != Role.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Parametr codex_override jest dostępny wyłącznie dla administratora.",
            )
    db = request.app.database
    return await get_live_results_snapshot(
        db,
        session_id=session_id,
        codex_override=codex_override,
        category=category,
    )


@router.post("/live-results/finish")
@limiter.limit("20/minute")
async def finish_live_results_endpoint(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    codex_override: Optional[str] = Query(default=None),
    category: str = Query(default="WC"),
    _admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Ręcznie kończy sesję LIVE, zapisuje wyniki jeśli ich jeszcze nie ma i przełącza LIVE na oczekiwanie na kolejną sesję."""
    db = request.app.database
    try:
        return await finish_live_session_manually(
            db,
            session_id=session_id,
            codex_override=codex_override,
            category=category,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


# Dodaj na górze pliku, jeśli brakuje
# z fastapi import Request

async def _load_form_data_places(db, dicts: dict) -> list[str]:
    """
    Leniwie buduje posortowaną listę unikalnych miejscowości skoczni:
    1) z lekkiej kolekcji `hills` (`distinct("place")`),
    2) w przypadku pustej kolekcji `hills` fallback na indeksowane `sessions.distinct("event_place")`,
    3) fallback na ewentualny słownik w `app.state.dicts["hills"]` (testy / tryb offline).
    """
    raw_places: list[str] = []
    if db is not None:
        for col_name, field_name in (("hills", "place"), ("sessions", "event_place")):
            try:
                col = db[col_name]
            except Exception:
                col = None
            if col is None:
                continue
            try:
                if hasattr(col, "distinct"):
                    vals = await col.distinct(field_name)
                else:
                    docs = await col.find({}, {"_id": 0, field_name: 1}).to_list(length=5000)
                    vals = [d.get(field_name) for d in docs if isinstance(d, dict)]
                raw_places = [str(v).strip() for v in (vals or []) if v and str(v).strip()]
                if raw_places:
                    break
            except Exception:
                continue

    if not raw_places:
        hills_list = (dicts or {}).get("hills", [])
        raw_places = [
            str(h.get("name") or h.get("place") or "").strip()
            for h in hills_list
            if isinstance(h, dict) and (h.get("name") or h.get("place"))
        ]

    return sorted({p for p in raw_places if p})


@router.get("/form-data")
@limiter.limit("60/minute")
async def get_stats_form_data(request: Request):
    """Zwraca słowniki (w tym leniwie budowane miejscowości skoczni z cache 'long', kategorie i sesje) dla wyszukiwarki statystyk."""
    cached = get_cached_value("long", "stats_form_data")
    if cached is not None:
        return cached

    dicts = getattr(request.app.state, "dicts", None) or {}
    db = getattr(request.app, "database", None)
    places = await _load_form_data_places(db, dicts)

    result = {
        "places": places,
        "hill_types": dicts.get("hill_type", {}),
        "categories": dicts.get("categories", {}),
        "sessions": dicts.get("sessions", {})
    }
    set_cached_value("long", "stats_form_data", result)
    return result


@router.get("/athletes/with-prices")
@limiter.limit("60/minute")
async def get_athletes_with_prices(
    request: Request,
    user: dict = Depends(get_current_user)
):
    """Pobiera listę skoczków z ceną ESM wyłącznie dla użytkowników z podpiętym kontem ESM przez admina."""
    esm = user.get("esm_integration") or {}
    if not (esm.get("connected") and esm.get("team_id")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Brak dostępu do danych ESM.",
        )
    cached = get_cached_value("short", "athletes_with_prices_v3")
    if cached is not None:
        return cached

    db = request.app.database

    # Filtrujemy tylko aktywnych zawodników, którzy mają ustaloną cenę > 0
    cursor = db["athletes"].find(
        {"price": {"$exists": True, "$gt": 0}, "isDisabled": False},
        {"full_name": 1, "fis_code": 1, "price": 1, "price_updated_at": 1, "_id": 0}
    ).sort("price", -1)

    athletes = await cursor.to_list(length=1000)

    fis_codes = [a.get("fis_code") for a in athletes if a.get("fis_code") is not None]
    recent_form_map, winter_cards_map = await asyncio.gather(
        fetch_recent_form_map(db, fis_codes=fis_codes),
        fetch_winter_cards_map(db, fis_codes=fis_codes),
    )

    result = []
    for a in athletes:
        code_key = str(a.get("fis_code") or "").strip()
        form_info = recent_form_map.get(code_key)
        result.append(
            {
                "name": a.get("full_name"),
                "fis_code": a.get("fis_code"),
                "price": a.get("price"),
                "price_updated_at": a.get("price_updated_at"),
                "recent_ranks": form_info["recent_ranks"] if form_info else [],
                "recent_form": form_info["recent_form"] if form_info else [],
                "recent_ranks_wc": form_info["recent_ranks_wc"] if form_info else [],
                "recent_form_wc": form_info["recent_form_wc"] if form_info else [],
                "discipline_card": winter_cards_map.get(code_key),
            }
        )
    set_cached_value("short", "athletes_with_prices_v3", result)
    return result


@router.get("/calendar")
@limiter.limit("30/minute")
async def get_fis_season_calendar(
    request: Request,
    season: Optional[str] = Query(default=None),
    category: str = Query(default="WC"),
):
    """
    Pobiera oficjalny kalendarz FIS na wskazany sezon i kategorię (np. Puchar Świata 2026/27),
    oznacza turnieje (TCS / Raw Air / Planica 7) oraz sprawdza, które przystanki mają już sesje w bazie.
    """
    clean_season = str(season or get_current_fis_season_code()).strip()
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
        "type": 1,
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
                "type": s.get("type") or "",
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


_KO_DISQUALIFIED_STATUSES = {"DNS", "DSQ", "DQ", "DNF", "NPS", "SCR", "DISQ", "DISQUALIFIED"}


def _build_tcs_ko_classified(rows: list) -> list[dict]:
    """
    Buduje posortowaną listę zakwalifikowanych zawodników do drabinki KO TCS.
    Reguła FIS przy remisach (ex aequo) w punktach kwalifikacji:
    niższy numer startowy (bib ASC) otrzymuje wyższe rozstawienie (niższy slot KO #1..#50).
    """
    classified: list[dict] = []
    seen_athletes: set[str] = set()
    for idx, r in enumerate(rows or []):
        if not isinstance(r, dict):
            continue
        st_up = str(r.get("status") or "").strip().upper()
        if st_up in _KO_DISQUALIFIED_STATUSES:
            continue

        rk: Optional[int] = None
        rk_raw = r.get("rank")
        if rk_raw is not None:
            m_rk = re.match(r"^\s*(\d+)", str(rk_raw))
            if m_rk:
                rk_val = int(m_rk.group(1))
                if rk_val >= 1:
                    rk = rk_val

        bib_val = _safe_int(r.get("bib"))
        bib_int = bib_val if (bib_val is not None and bib_val > 0) else None

        dist = r.get("distance")
        if dist is None and isinstance(r.get("jumps"), list) and r["jumps"]:
            j0 = r["jumps"][0]
            if isinstance(j0, dict):
                dist = j0.get("distance")
        pts = r.get("total_points")
        if pts is None and isinstance(r.get("jumps"), list) and r["jumps"]:
            j0 = r["jumps"][0]
            if isinstance(j0, dict):
                pts = j0.get("points")

        try:
            pts_f = round(float(pts), 1) if pts is not None else None
        except (TypeError, ValueError):
            pts_f = None
        try:
            dist_f = round(float(dist), 1) if dist is not None else None
        except (TypeError, ValueError):
            dist_f = None

        if rk is None and pts_f is None:
            continue

        fc_str = str(r.get("fis_code") or "").strip()
        try:
            fc_int = int(fc_str) if fc_str else None
        except ValueError:
            fc_int = None

        ath_name = str(r.get("name") or "").strip()
        ath_country = str(r.get("country") or "").strip().upper()
        ath_key = f"fc:{fc_int}" if fc_int is not None else f"nm:{ath_name.lower()}|{ath_country}"
        if not ath_name and fc_int is None:
            continue
        if ath_key in seen_athletes:
            continue
        seen_athletes.add(ath_key)

        classified.append({
            "_raw_rk": rk,
            "_idx": idx,
            "bib_int": bib_int,
            "fis_code": fc_int,
            "name": ath_name,
            "country": ath_country,
            "qua_points": pts_f,
            "qua_distance": dist_f,
        })

    # Sortowanie drabinki KO FIS:
    # 1) nota QUA malejąco
    # 2) przy remisie ex aequo: niższy numer startowy (bib_int ASC) zajmuje lepszy slot KO
    # 3) miejsce z QUA rosnąco oraz indeks z tabeli jako bezpieczny fallback
    classified.sort(
        key=lambda item: (
            0 if item["qua_points"] is not None else 1,
            -(item["qua_points"] if item["qua_points"] is not None else 0.0),
            item["bib_int"] if (item["qua_points"] is not None and item["bib_int"] is not None) else 999999,
            item["_raw_rk"] if item["_raw_rk"] is not None else 999999,
            item["_idx"],
        )
    )
    return classified


def _assign_qua_ranks(classified: list[dict]) -> None:
    prev_pts: Optional[float] = None
    prev_display_rk: Optional[int] = None
    for slot_num, item in enumerate(classified, start=1):
        raw_rk = item.get("_raw_rk")
        pts_val = item.get("qua_points")
        if raw_rk is not None:
            display_rk = raw_rk
        elif prev_pts is not None and pts_val is not None and pts_val == prev_pts and prev_display_rk is not None:
            display_rk = prev_display_rk
        else:
            display_rk = slot_num
        item["qua_rank"] = display_rk
        prev_pts = pts_val
        prev_display_rk = display_rk


def _serialize_ko_jumper(item: dict, ko_seed: int) -> dict:
    return {
        "qua_rank": item.get("qua_rank") or ko_seed,
        "ko_seed": ko_seed,
        "bib": item.get("bib_int"),
        "fis_code": item.get("fis_code"),
        "name": item.get("name") or "",
        "country": item.get("country") or "",
        "qua_points": item.get("qua_points"),
        "qua_distance": item.get("qua_distance"),
        "price": None,
        "recent_ranks": [],
    }


def _build_ko_pair_entry(pair_num: int, challenger: dict, favorite: dict) -> dict:
    pts_a = challenger.get("qua_points")
    pts_b = favorite.get("qua_points")
    pts_gap = round((pts_b or 0.0) - (pts_a or 0.0), 1) if (pts_a is not None and pts_b is not None) else None
    is_close = pts_gap is not None and abs(pts_gap) <= 4.0
    ll_candidate = is_close or (pts_a is not None and pts_b is not None and min(pts_a, pts_b) >= 120.0)
    return {
        "pair_no": pair_num,
        "seed_no": 26 - pair_num,
        "challenger": challenger,
        "favorite": favorite,
        "qua_pts_gap": pts_gap,
        "is_close_duel": is_close,
        "lucky_loser_watch": ll_candidate,
    }


def _pair_tcs_ko_from_qua(classified: list[dict]) -> list[dict]:
    """Tworzy 25 par KO na podstawie klasyfikacji QUA (Para 1: #26 vs #25 ... Para 25: #50 vs #1)."""
    _assign_qua_ranks(classified)
    top50 = classified[:50]
    qualified_by_slot: dict[int, dict] = {
        slot_num: _serialize_ko_jumper(item, slot_num)
        for slot_num, item in enumerate(top50, start=1)
    }
    return [
        _build_ko_pair_entry(pair_num, qualified_by_slot[25 + pair_num], qualified_by_slot[26 - pair_num])
        for pair_num in range(1, 26)
    ]


def _pair_tcs_ko_from_startlist_sequence(sequence_50: list[dict], classified: list[dict]) -> list[dict]:
    """Tworzy 25 par KO bezpośrednio z kolejności 50 skoczków w oficjalnym PDF Start List 1. serii."""
    _assign_qua_ranks(classified)
    pairs: list[dict] = []
    for pair_num in range(1, 26):
        c_raw = sequence_50[2 * (pair_num - 1)]
        f_raw = sequence_50[2 * (pair_num - 1) + 1]
        challenger = _serialize_ko_jumper(c_raw, 25 + pair_num)
        favorite = _serialize_ko_jumper(f_raw, 26 - pair_num)
        pairs.append(_build_ko_pair_entry(pair_num, challenger, favorite))
    return pairs


def _select_tcs_ko_startlist_doc(comp_docs: list[dict]) -> Optional[tuple[dict, str, dict]]:
    """Wybiera najlepszy dokument PDF Start List 1. serii spośród sesji COMPETITION."""
    best: Optional[tuple[int, dict, str, dict]] = None
    for comp_sess in comp_docs or []:
        if not isinstance(comp_sess, dict):
            continue
        for doc in comp_sess.get("documents") or []:
            if not isinstance(doc, dict):
                continue
            url = normalize_pdf_url(doc.get("url"))
            if not url:
                continue
            doc_type = str(doc.get("type") or "")
            doc_name = str(doc.get("filename_and_size") or "")
            combined = f"{doc_type} {doc_name} {url}".lower()
            if "start list" not in combined and "slr1" not in combined:
                continue
            if any(bad in combined for bad in ("qualification", "training", "trial", "2nd round", "second round", "final round", "slq", "slr2", "slrf")):
                continue
            score = 1
            if "1st round" in combined or "first round" in combined or "slr1" in combined:
                score += 10
            if "competition" in combined:
                score += 5
            if best is None or score > best[0]:
                best = (score, doc, url, comp_sess)
    if best is None:
        return None
    return best[1], best[2], best[3]


async def _try_resolve_pairs_from_official_startlist(
    db,
    qua_doc: dict,
    classified: list[dict],
) -> tuple[Optional[list[dict]], Optional[str]]:
    """
    Jeśli dla powiązanej sesji COMPETITION istnieje oficjalny PDF Start List 1. serii (SLR1),
    parsuje z niego dokładną kolejność par KO (z cache na dokumencie sesji jeśli już był sparsowany).
    """
    comp_queries: list[dict] = []
    ev_id = str(qua_doc.get("event_id") or "").strip()
    if ev_id:
        comp_queries.append({
            "event_id": ev_id,
            "session_type": "COMPETITION",
            "is_cancelled": {"$ne": True},
            "documents.0": {"$exists": True},
        })
    q_place = str(qua_doc.get("event_place") or "").strip()
    q_date = _parse_iso_date_safe(qua_doc.get("date"))
    if q_place and q_date:
        comp_queries.append({
            "event_place": {"$regex": f"^{re.escape(q_place)}$", "$options": "i"},
            "category_code": "WC",
            "session_type": "COMPETITION",
            "is_cancelled": {"$ne": True},
            "date": {
                "$gte": q_date.isoformat(),
                "$lte": (q_date + datetime.timedelta(days=2)).isoformat(),
            },
            "documents.0": {"$exists": True},
        })

    comp_docs: list[dict] = []
    seen_comp_ids: set[str] = set()
    proj = {
        "_id": 1,
        "documents": 1,
        "date": 1,
        "time": 1,
        "ko_startlist_fis_codes": 1,
        "start_list_source_url": 1,
    }
    for cq in comp_queries:
        found = await db["sessions"].find(cq, proj).sort([("date", 1), ("time", 1)]).to_list(length=5)
        for doc in found or []:
            sid = str(doc.get("_id"))
            if sid not in seen_comp_ids:
                seen_comp_ids.add(sid)
                comp_docs.append(doc)

    selected = _select_tcs_ko_startlist_doc(comp_docs)
    if not selected:
        return None, None

    _pdf_doc, pdf_url, comp_sess = selected

    # 1. Cache w bazie (0 ms)
    cached_codes = comp_sess.get("ko_startlist_fis_codes")
    cached_url = normalize_pdf_url(comp_sess.get("start_list_source_url"))
    if isinstance(cached_codes, list) and len(cached_codes) == 50 and cached_url == pdf_url:
        by_fc = {
            item["fis_code"]: item
            for item in classified
            if item.get("fis_code") is not None
        }
        seq = [by_fc.get(int(fc)) for fc in cached_codes if fc is not None and int(fc) in by_fc]
        if len(seq) == 50:
            return _pair_tcs_ko_from_startlist_sequence(seq, classified), pdf_url

    # 2. Pobranie i parsowanie oficjalnego PDF Start List
    def _download_pdf() -> bytes:
        resp = safe_get(pdf_url, timeout=12.0)
        return resp.content if resp and resp.status_code == 200 else b""

    try:
        pdf_bytes = await run_in_scraper_executor(_download_pdf)
    except Exception:
        return None, None

    if not pdf_bytes:
        return None, None

    try:
        sequence_50 = await run_in_scraper_executor(
            extract_ko_startlist_order_from_pdf,
            pdf_bytes,
            classified,
        )
    except Exception:
        return None, None

    if len(sequence_50) != 50:
        return None, None

    fis_codes_50 = [item.get("fis_code") for item in sequence_50]
    if all(fc is not None for fc in fis_codes_50):
        try:
            await db["sessions"].update_one(
                {"_id": comp_sess["_id"]},
                {
                    "$set": {
                        "ko_startlist_fis_codes": fis_codes_50,
                        "start_list_source_url": pdf_url,
                    }
                },
            )
        except Exception:
            pass

    return _pair_tcs_ko_from_startlist_sequence(sequence_50, classified), pdf_url


@router.get("/tcs-ko-pairings")
@limiter.limit("60/minute")
async def get_tcs_ko_pairings(
    request: Request,
    place: str = Query(..., min_length=2, max_length=100),
    date: Optional[str] = Query(default=None, max_length=20),
    season: Optional[str] = Query(default=None, max_length=20),
    event_id: Optional[str] = Query(default=None, max_length=40),
    current_user: dict = Depends(get_current_user),
):
    """
    Zwraca oficjalne 25 par KO na 1. serię konkursu Turnieju Czterech Skoczni (TCS):
    - Jeśli dla konkursu dostępny jest oficjalny PDF Start List 1. serii (SLR1), parowanie pochodzi z PDF.
    - W przeciwnym razie wyliczane jest z wyników kwalifikacji (TOP 50) z regułą FIS dla remisów: (-qua_points, bib ASC).
    - Kolejność skoków w 1. serii: Para 1 (#26 vs #25) -> Para 25 (#50 vs #1).
    """
    db = request.app.database
    clean_place = place.strip()
    clean_ev_id = str(event_id or "").strip()

    qua_queries: list[dict] = []
    if clean_ev_id:
        qua_queries.append({
            "event_id": clean_ev_id,
            "session_type": {"$in": ["QUA", "QUALIFICATION"]},
            "is_cancelled": {"$ne": True},
            "results_data.results.19": {"$exists": True},
        })

    place_q: dict = {
        "event_place": {"$regex": f"^{re.escape(clean_place)}$", "$options": "i"},
        "category_code": "WC",
        "session_type": {"$in": ["QUA", "QUALIFICATION"]},
        "is_cancelled": {"$ne": True},
        "results_data.results.19": {"$exists": True},
    }
    if date and len(date.strip()) >= 10:
        try:
            d0 = datetime.date.fromisoformat(date.strip()[:10])
            place_q["date"] = {
                "$gte": (d0 - datetime.timedelta(days=3)).isoformat(),
                "$lte": (d0 + datetime.timedelta(days=2)).isoformat(),
            }
        except ValueError:
            pass
    elif season and season.strip():
        place_q["season"] = season.strip()
    qua_queries.append(place_q)

    qua_doc = None
    for q in qua_queries:
        qua_doc = await db["sessions"].find_one(
            q,
            {"_id": 1, "event_id": 1, "event_place": 1, "event_country": 1, "date": 1, "time": 1, "title": 1, "results_data.results": 1},
            sort=[("date", -1), ("time", -1)],
        )
        if qua_doc:
            break

    if not qua_doc:
        return {
            "ready": False,
            "place": clean_place,
            "message": "Kwalifikacje do tego konkursu nie zostały jeszcze rozegrane lub zapisane w bazie.",
            "pairs": [],
        }

    rows = (qua_doc.get("results_data") or {}).get("results") or []
    classified = _build_tcs_ko_classified(rows)

    if len(classified) < 50:
        return {
            "ready": False,
            "place": qua_doc.get("event_place") or clean_place,
            "message": f"Niepełne wyniki kwalifikacji ({len(classified)}/50 zakwalifikowanych).",
            "pairs": [],
        }

    pairs, startlist_url = await _try_resolve_pairs_from_official_startlist(db, qua_doc, classified)
    source = "official_startlist"
    if pairs is None:
        pairs = _pair_tcs_ko_from_qua(classified)
        source = "qua_calculated"

    # Wypełnij ceny ESM (wyłącznie dla kont z podpiętym ESM) i aktualną formę WC
    esm_info = (current_user.get("esm_integration") or {}) if isinstance(current_user, dict) else {}
    esm_allowed = bool(esm_info.get("connected") and esm_info.get("team_id"))
    fcs = list({
        j["fis_code"]
        for p in pairs
        for j in (p["challenger"], p["favorite"])
        if j.get("fis_code") is not None
    })
    ath_docs = await db["athletes"].find(
        {"fis_code": {"$in": fcs}},
        {"_id": 0, "fis_code": 1, "price": 1},
    ).to_list(length=len(fcs) + 5) if (fcs and esm_allowed) else []
    price_map = {int(d["fis_code"]): d.get("price") for d in ath_docs if d.get("fis_code") is not None}
    form_map = await fetch_recent_form_map(db, fis_codes=fcs, categories=["WC"]) if fcs else {}

    for p in pairs:
        for j in (p["challenger"], p["favorite"]):
            fc = j.get("fis_code")
            j["price"] = price_map.get(fc) if (esm_allowed and fc is not None) else None
            j["recent_ranks"] = (form_map.get(str(fc)) or {}).get("recent_ranks", [])[:5] if fc is not None else []

    return {
        "ready": True,
        "place": qua_doc.get("event_place") or clean_place,
        "country": qua_doc.get("event_country") or "",
        "qua_session_id": str(qua_doc["_id"]),
        "qua_date": str(qua_doc.get("date") or "")[:10],
        "source": source,
        "startlist_url": startlist_url,
        "pairs": pairs,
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
