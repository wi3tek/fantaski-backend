import asyncio
import datetime
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.infrastructure.cache import clear_cache
from app.services.dictionaries.country_loader import load_countries_dict
from app.services.draft_service import get_current_fis_season_code, notify_season_started_for_session
from app.services.prediction.retrain_state import mark_model_needs_retrain
from app.services.scrapers.data_validation import validate_session_payload
from app.services.scrapers.event_scraper import WARSAW_TZ, fetch_event_details
from app.services.scrapers.generate_results import process_single_race
from app.services.scrapers.results_job_manager import generate_full_checksum
from app.services.scrapers.schedule_window import (
    SCHEDULER_POST_WINDOW_HOURS,
    SCHEDULER_START_DELAY_MINUTES,
    evaluate_schedule_window,
    parse_session_start_dt,
    parse_utc_datetime,
)
from app.services.scrapers.sync_coordinator import get_sync_coordinator, run_in_scraper_executor

logger = logging.getLogger(__name__)

# Backwards-compatible aliases pointing to the single source of truth in schedule_window.py
AUTO_REFRESH_START_DELAY_MINUTES = SCHEDULER_START_DELAY_MINUTES
AUTO_REFRESH_MAX_WINDOW_HOURS = SCHEDULER_POST_WINDOW_HOURS
STARTUP_GRACE_SECONDS = 120

_TRAINING_PDF_TYPE_REGEX = "Results.*Training|Training.*Results|Results.*Trial|Official.*Training"
_TRAINING_WINDOW_OFFSETS = (-2, -1, 0, 1, 2, 3)

ESM_PRICE_SYNC_STATE_ID = "esm_price_sync_state"
ESM_PRICE_RETRY_MINUTES = 40
ESM_PRICE_MAX_ATTEMPTS = 3
ESM_PRICE_MAX_WINDOW_HOURS = 4


async def sync_esm_prices_with_retry(
    db,
    session_id: Optional[str] = None,
    countries_dict: Optional[Dict[str, Any]] = None,
    is_new_trigger: bool = False,
) -> Dict[str, Any]:
    """
    Synchronizuje ceny ESM po konkursie z automatycznym mechanizmem retry w system_events
    (_id: 'esm_price_sync_state'). Błąd ESM lub brak sekretów nigdy nie przerywa głównej synchronizacji.
    """
    result: Dict[str, Any] = {"status": "skipped", "changed_count": 0, "saved_count": 0}
    if db is None:
        return result

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    state_col = db["system_events"]

    if is_new_trigger:
        triggered_at = now_utc
        attempts_so_far = 0
        target_session_id = session_id
        await state_col.update_one(
            {"_id": ESM_PRICE_SYNC_STATE_ID},
            {
                "$set": {
                    "pending": True,
                    "triggered_by_session_id": target_session_id,
                    "triggered_at": triggered_at,
                    "attempts": 0,
                    "next_retry_at": None,
                    "last_status": "pending",
                    "last_error": None,
                    "updated_at": now_utc,
                }
            },
            upsert=True,
        )
    else:
        state = await state_col.find_one({"_id": ESM_PRICE_SYNC_STATE_ID})
        if not state or not state.get("pending"):
            result["status"] = "no_pending"
            return result

        triggered_at = parse_utc_datetime(state.get("triggered_at")) or now_utc
        attempts_so_far = int(state.get("attempts") or 0)
        next_retry_at = parse_utc_datetime(state.get("next_retry_at"))
        target_session_id = session_id or state.get("triggered_by_session_id")
        window_end = triggered_at + datetime.timedelta(hours=ESM_PRICE_MAX_WINDOW_HOURS)

        if attempts_so_far >= ESM_PRICE_MAX_ATTEMPTS or now_utc > window_end:
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        "pending": False,
                        "next_retry_at": None,
                        "last_status": "exhausted",
                        "updated_at": now_utc,
                    }
                },
            )
            result["status"] = "exhausted"
            return result

        if next_retry_at is not None and now_utc < next_retry_at:
            result["status"] = "not_due"
            return result

    try:
        from app.services.athletes_esm_prices import update_esm_prices

        resolved_countries = countries_dict if countries_dict is not None else load_countries_dict()
        esm_res = await update_esm_prices(
            db,
            resolved_countries,
            dry_run=False,
            session_id=target_session_id,
        )
        esm_status = esm_res.get("status")
        esm_summary = esm_res.get("summary") or {}
        changed_count = int(esm_summary.get("changed_count") or 0)
        saved_count = int(esm_summary.get("successfully_saved_to_db") or 0)
        result["changed_count"] = changed_count
        result["saved_count"] = saved_count

        if esm_status == "skipped_no_config":
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        "pending": False,
                        "next_retry_at": None,
                        "last_status": "skipped_no_config",
                        "last_error": None,
                        "updated_at": now_utc,
                    }
                },
                upsert=True,
            )
            result["status"] = "skipped_no_config"
            return result

        if saved_count > 0 or changed_count > 0:
            clear_cache("short")
            clear_cache("medium")

        if changed_count > 0:
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        "pending": False,
                        "attempts": attempts_so_far + 1,
                        "last_synced_at": now_utc,
                        "last_changed_count": changed_count,
                        "next_retry_at": None,
                        "last_status": "synced",
                        "last_error": None,
                        "updated_at": now_utc,
                    }
                },
                upsert=True,
            )
            logger.info(
                f"[ESM] Zsynchronizowano ceny po konkursie {target_session_id}: changed={changed_count}, saved={saved_count}."
            )
            result["status"] = "synced"
            return result

        # changed_count == 0 (ESM prawdopodobnie jeszcze nie przeliczył cen)
        new_attempts = attempts_so_far + 1
        next_retry = now_utc + datetime.timedelta(minutes=ESM_PRICE_RETRY_MINUTES)
        window_end = triggered_at + datetime.timedelta(hours=ESM_PRICE_MAX_WINDOW_HOURS)
        keep_pending = new_attempts < ESM_PRICE_MAX_ATTEMPTS and next_retry <= window_end
        await state_col.update_one(
            {"_id": ESM_PRICE_SYNC_STATE_ID},
            {
                "$set": {
                    "pending": keep_pending,
                    "attempts": new_attempts,
                    "next_retry_at": next_retry if keep_pending else None,
                    "last_changed_count": 0,
                    "last_status": "waiting_retry" if keep_pending else "exhausted",
                    "last_error": None,
                    "updated_at": now_utc,
                }
            },
            upsert=True,
        )
        logger.info(
            f"[ESM] Brak zmian cen (attempt {new_attempts}/{ESM_PRICE_MAX_ATTEMPTS}). "
            f"{'Retry zaplanowany na ' + next_retry.isoformat() if keep_pending else 'Zakończono próby (exhausted).'}"
        )
        result["status"] = "waiting_retry" if keep_pending else "exhausted"
        return result
    except Exception as exc:
        new_attempts = attempts_so_far + 1
        next_retry = now_utc + datetime.timedelta(minutes=ESM_PRICE_RETRY_MINUTES)
        window_end = triggered_at + datetime.timedelta(hours=ESM_PRICE_MAX_WINDOW_HOURS)
        keep_pending = new_attempts < ESM_PRICE_MAX_ATTEMPTS and next_retry <= window_end
        try:
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        "pending": keep_pending,
                        "attempts": new_attempts,
                        "next_retry_at": next_retry if keep_pending else None,
                        "last_status": "error_retry" if keep_pending else "exhausted",
                        "last_error": str(exc)[:500],
                        "updated_at": now_utc,
                    }
                },
                upsert=True,
            )
        except Exception:
            pass
        logger.warning(
            f"[ESM] Błąd synchronizacji cen (attempt {new_attempts}/{ESM_PRICE_MAX_ATTEMPTS}): {exc}"
        )
        result["status"] = "error_retry" if keep_pending else "exhausted"
        return result


def _has_training_pdf_doc(session_doc: Dict[str, Any]) -> bool:
    if session_doc.get("trainings_processed") is True:
        return False
    sid = str(session_doc.get("_id") or "")
    if re.search(r"_(TRAINING|TRIAL)", sid, re.IGNORECASE):
        return False
    for doc in session_doc.get("documents") or []:
        if not isinstance(doc, dict):
            continue
        dtype = str(doc.get("type") or "")
        if re.search(_TRAINING_PDF_TYPE_REGEX, dtype, re.IGNORECASE) and doc.get("url"):
            return True
    return False


def compute_next_scheduler_delay_seconds(
    now_pl: datetime.datetime,
    pending_sessions: Optional[List[Dict[str, Any]]] = None,
    pending_trainings_count: int = 0,
) -> Tuple[int, str]:
    """Oblicza dynamiczny czas snu (w sekundach) na bazie kalendarza sesji w bazie (dowolna strefa czasowa)."""
    decision = evaluate_schedule_window(
        now_pl=now_pl,
        pending_sessions=pending_sessions,
        pending_trainings_count=pending_trainings_count,
        start_delay_minutes=settings.SCHEDULER_START_DELAY_MINUTES,
        session_interval_minutes=settings.SCHEDULER_SESSION_POLL_INTERVAL_MINUTES,
        post_window_hours=settings.SCHEDULER_POST_WINDOW_HOURS,
        official_recheck_minutes=settings.SCHEDULER_OFFICIAL_RECHECK_MINUTES,
        training_lookback_hours=settings.SCHEDULER_TRAINING_LOOKBACK_HOURS,
        training_interval_minutes=settings.SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES,
        idle_max_sleep_minutes=settings.SCHEDULER_IDLE_MAX_SLEEP_MINUTES,
    )
    return decision["delay_seconds"], decision["mode"]


def evaluate_session_auto_refresh_state(
    session_doc: Dict[str, Any],
    now_pl: Optional[datetime.datetime] = None,
) -> str:
    """
    Określa stan sesji dla automatycznego odświeżania:
    - 'skip': sesja OFFICIAL (w tym stare dokumenty z wynikami bez pola results_status) lub auto_refresh_exhausted=True
    - 'provisional_wait': sesja PROVISIONAL przed upływem SCHEDULER_OFFICIAL_RECHECK_MINUTES
    - 'recheck_due': sesja PROVISIONAL gotowa na 1 weryfikację PROVISIONAL -> OFFICIAL
    - 'wait': PENDING, nie minął jeszcze próg start + SCHEDULER_START_DELAY_MINUTES (90 min)
    - 'due': PENDING w oknie [start + 90m, start + 8h] -> sprawdź wyniki na FIS
    - 'exhausted': PENDING po oknie start + SCHEDULER_POST_WINDOW_HOURS (8h) bez wyników
    """
    if session_doc.get("auto_refresh_exhausted") is True:
        return "skip"

    res = (session_doc.get("results_data") or {}).get("results")
    has_results = isinstance(res, list) and len(res) > 0
    raw_status = str(session_doc.get("results_status") or "").strip().upper()

    if raw_status == "OFFICIAL":
        return "skip"
    # Kompatybilność wsteczna: stare dokumenty z wynikami bez results_status traktujemy jako OFFICIAL
    if has_results and not raw_status:
        return "skip"

    now_dt = now_pl or datetime.datetime.now(WARSAW_TZ)

    if raw_status == "PROVISIONAL":
        first_seen_utc = parse_utc_datetime(session_doc.get("results_first_seen_at"))
        if first_seen_utc is None:
            return "recheck_due"
        now_utc = now_dt.astimezone(datetime.timezone.utc)
        recheck_after = datetime.timedelta(minutes=max(1, int(settings.SCHEDULER_OFFICIAL_RECHECK_MINUTES)))
        if now_utc >= (first_seen_utc + recheck_after):
            return "recheck_due"
        return "provisional_wait"

    start_dt = parse_session_start_dt(session_doc)
    if start_dt is None:
        return "skip"

    check_from = start_dt + datetime.timedelta(minutes=max(0, int(settings.SCHEDULER_START_DELAY_MINUTES)))
    check_until = start_dt + datetime.timedelta(hours=max(1, int(settings.SCHEDULER_POST_WINDOW_HOURS)))

    if now_dt < check_from:
        return "wait"
    if now_dt > check_until:
        return "exhausted"
    return "due"


async def run_auto_refresh_cycle(
    db,
    include_all_season_trainings: bool = False,
    persist_worker_status: bool = False,
) -> Dict[str, int]:
    """
    Pojedynczy cykl automatycznego odświeżania:
    1. Sprawdza sesje w ścisłej kolejności kalendarza (date, time, _id):
       - PENDING w oknie [start+90m, start+8h] (polling co 10 min) -> zapis PROVISIONAL przez Validation Gate.
       - PROVISIONAL po >= 60 min od results_first_seen_at -> 1 weryfikacja PROVISIONAL -> OFFICIAL.
    2. Gdy pojawią się poprawne wyniki -> zapis bezpośrednio do sessions, retrain ML i czyszczenie cache.
       Anomalia -> blokada nadpisania sessions i wysyłka do sessions_review z anomaly_flags.
    3. Celowane pobieranie PDF treningów/serii próbnych wyłącznie dla konkretnych _id sesji z bieżącego okna kalendarza
       (szerszy skan całego sezonu tylko przy ręcznym force_sync / include_all_season_trainings=True).
    """
    summary = {
        "checked": 0,
        "updated": 0,
        "provisional": 0,
        "verified_official": 0,
        "quarantined": 0,
        "exhausted": 0,
        "trainings_triggered": 0,
        "trainings_saved_direct": 0,
        "esm_triggered": 0,
        "esm_changed_count": 0,
        "skipped_locked": 0,
    }
    if db is None:
        return summary

    coordinator = get_sync_coordinator()
    if not await coordinator.try_acquire("auto_refresh"):
        logger.info(f"Pomijam cykl auto_refresh — aktywne inne zadanie synchronizacji: {coordinator.active_job_name}")
        summary["skipped_locked"] = 1
        return summary

    try:
        now_pl = datetime.datetime.now(WARSAW_TZ)
        window_dates = [
            (now_pl.date() + datetime.timedelta(days=offset)).isoformat()
            for offset in _TRAINING_WINDOW_OFFSETS
        ]

        candidates = (
            await db["sessions"]
            .find(
                {
                    "auto_refresh_exhausted": {"$ne": True},
                    "$or": [
                        {"date": {"$in": window_dates}, "results_data.results.0": {"$exists": False}},
                        {"results_status": "PROVISIONAL"},
                    ],
                }
            )
            .sort([("date", 1), ("time", 1), ("_id", 1)])
            .to_list(length=100)
        )

        event_details_cache: Dict[tuple, List[Dict[str, Any]]] = {}
        target_training_session_ids: List[str] = []
        seen_training_ids = set()
        triggered_competition_session_id: Optional[str] = None

        def _register_training_target(session_doc: Dict[str, Any]) -> None:
            sid = session_doc.get("_id")
            if sid and sid not in seen_training_ids and _has_training_pdf_doc(session_doc):
                seen_training_ids.add(sid)
                target_training_session_ids.append(str(sid))

        for session in candidates:
            if coordinator.stop_requested:
                break
            state = evaluate_session_auto_refresh_state(session, now_pl=now_pl)
            if state == "skip":
                continue

            if state == "provisional_wait":
                _register_training_target(session)
                continue

            event_id = str(session.get("event_id") or "").strip()
            season = str(session.get("season") or "").strip()
            category = str(session.get("category_code") or "WC").strip().upper()
            gender = str(session.get("gender") or "M").strip().upper()
            race_id = str(session.get("raceId") or "").strip()
            mode = "TEAM" if str(session.get("type") or "").upper() == "TEAM" else "IND"

            if state == "wait":
                # W oknie treningowym (X - 1 / przed startem) aktualizujemy wyłącznie metadane eventu
                # (lista documents z nowymi PDF treningów / serii próbnych oraz listy startowe)
                start_dt = parse_session_start_dt(session)
                lookback = datetime.timedelta(hours=max(1, int(settings.SCHEDULER_TRAINING_LOOKBACK_HOURS)))
                if start_dt is not None and now_pl >= (start_dt - lookback) and event_id and season:
                    ev_key = (event_id, season, gender, mode, category)
                    try:
                        if ev_key not in event_details_cache:
                            event_details_cache[ev_key] = await run_in_scraper_executor(
                                fetch_event_details,
                                sectorcode="JP",
                                eventid=event_id,
                                seasoncode=season,
                                filter_gender=gender if gender in {"M", "W"} else "M",
                                mode=mode,
                                categorycode=category,
                            ) or []
                        matched = next(
                            (d for d in event_details_cache[ev_key] if race_id and str(d.get("raceId") or "") == race_id),
                            None,
                        )
                        if matched:
                            doc_updates: Dict[str, Any] = {"last_checked": datetime.datetime.now(datetime.timezone.utc)}
                            for fld in ("date", "time", "documents", "raceUrl", "codex", "title"):
                                if matched.get(fld):
                                    doc_updates[fld] = matched[fld]
                            await db["sessions"].update_one({"_id": session["_id"]}, {"$set": doc_updates})
                            updated_view = dict(session)
                            updated_view.update(doc_updates)
                            _register_training_target(updated_view)
                    except Exception as e:
                        logger.warning(f"Odświeżanie metadanych eventu {event_id} nie powiodło się: {e}")
                else:
                    _register_training_target(session)
                continue

            if state == "exhausted":
                await db["sessions"].update_one(
                    {"_id": session["_id"]},
                    {"$set": {"auto_refresh_exhausted": True}},
                )
                summary["exhausted"] += 1
                continue

            summary["checked"] += 1

            try:
                candidate_doc = dict(session)
                if event_id and season:
                    ev_key = (event_id, season, gender, mode, category)
                    if ev_key not in event_details_cache:
                        event_details_cache[ev_key] = await run_in_scraper_executor(
                            fetch_event_details,
                            sectorcode="JP",
                            eventid=event_id,
                            seasoncode=season,
                            filter_gender=gender if gender in {"M", "W"} else "M",
                            mode=mode,
                            categorycode=category,
                        ) or []
                    matched = next(
                        (d for d in event_details_cache[ev_key] if race_id and str(d.get("raceId") or "") == race_id),
                        None,
                    )
                    if matched:
                        for fld in ("date", "time", "documents", "raceUrl", "codex", "title"):
                            if matched.get(fld):
                                candidate_doc[fld] = matched[fld]

                scraped_race = await run_in_scraper_executor(
                    process_single_race,
                    {
                        "title": candidate_doc.get("title") or "",
                        "raceUrl": candidate_doc.get("raceUrl"),
                        "date": candidate_doc.get("date"),
                        "time": candidate_doc.get("time"),
                    },
                )
                now_utc = datetime.datetime.now(datetime.timezone.utc)
                new_results = (scraped_race.get("results_data") or {}).get("results") or []

                if state == "due":
                    if new_results:
                        candidate_doc["results_data"] = scraped_race["results_data"]
                        candidate_doc["results_data"]["is_cancelled"] = False
                        candidate_doc["is_cancelled"] = False
                        for fld, src_fld in (("hillSize", "hillSize"), ("hill_size_unit", "hill_size_unit"), ("hillType", "hillType")):
                            if scraped_race.get(src_fld):
                                candidate_doc[fld] = scraped_race[src_fld]
                        candidate_doc["last_checked"] = now_utc
                        candidate_doc["scrape_status"] = "OK"
                        candidate_doc["checksum"] = generate_full_checksum(candidate_doc)

                        is_valid, anomaly_flags = validate_session_payload(candidate_doc, session)
                        if is_valid:
                            candidate_doc["results_status"] = "PROVISIONAL"
                            candidate_doc["results_first_seen_at"] = now_utc
                            candidate_doc["auto_refresh_exhausted"] = False
                            candidate_doc.pop("review_reason", None)
                            candidate_doc.pop("anomaly_flags", None)
                            candidate_doc.pop("original_checksum", None)

                            await db["sessions"].replace_one({"_id": session["_id"]}, candidate_doc, upsert=True)
                            await db["sessions_review"].delete_one({"_id": session["_id"]})
                            await notify_season_started_for_session(db, candidate_doc)
                            label = f"{candidate_doc.get('event_place') or ''} ({candidate_doc.get('date') or ''})".strip()
                            await mark_model_needs_retrain(db, session_label=label)
                            clear_cache("medium")
                            summary["updated"] += 1
                            summary["provisional"] += 1
                            if str(candidate_doc.get("session_type") or "").strip().upper() == "COMPETITION":
                                triggered_competition_session_id = str(candidate_doc.get("_id") or "")
                        else:
                            existing_checksum = session.get("checksum") or generate_full_checksum(session)
                            review_doc = dict(candidate_doc)
                            review_doc["review_reason"] = "ANOMALY"
                            review_doc["anomaly_flags"] = anomaly_flags
                            review_doc["original_checksum"] = existing_checksum
                            review_doc["previous_checksum"] = existing_checksum
                            await db["sessions_review"].replace_one({"_id": session["_id"]}, review_doc, upsert=True)
                            await db["sessions"].update_one(
                                {"_id": session["_id"]},
                                {
                                    "$set": {
                                        "documents": candidate_doc.get("documents") or [],
                                        "last_checked": now_utc,
                                    }
                                },
                            )
                            summary["quarantined"] += 1
                            logger.warning(
                                f"[Validation Gate] Anomalia przy pierwszym pobraniu sesji {session.get('_id')}: {anomaly_flags}"
                            )
                    else:
                        await db["sessions"].update_one(
                            {"_id": session["_id"]},
                            {
                                "$set": {
                                    "documents": candidate_doc.get("documents") or [],
                                    "last_checked": now_utc,
                                }
                            },
                        )
                elif state == "recheck_due":
                    existing_checksum = session.get("checksum") or generate_full_checksum(session)
                    if new_results:
                        candidate_doc["results_data"] = scraped_race["results_data"]
                        candidate_doc["results_data"]["is_cancelled"] = False
                        candidate_doc["is_cancelled"] = False
                        for fld, src_fld in (("hillSize", "hillSize"), ("hill_size_unit", "hill_size_unit"), ("hillType", "hillType")):
                            if scraped_race.get(src_fld):
                                candidate_doc[fld] = scraped_race[src_fld]
                    else:
                        candidate_doc["results_data"] = scraped_race.get("results_data") or {"results": []}

                    candidate_doc["last_checked"] = now_utc
                    candidate_doc["scrape_status"] = "OK"
                    new_checksum = generate_full_checksum(candidate_doc)
                    candidate_doc["checksum"] = new_checksum

                    is_valid, anomaly_flags = validate_session_payload(candidate_doc, session)
                    if not is_valid:
                        review_doc = dict(candidate_doc)
                        review_doc["review_reason"] = "ANOMALY"
                        review_doc["anomaly_flags"] = anomaly_flags
                        review_doc["original_checksum"] = existing_checksum
                        review_doc["previous_checksum"] = existing_checksum
                        await db["sessions_review"].replace_one({"_id": session["_id"]}, review_doc, upsert=True)
                        await db["sessions"].update_one(
                            {"_id": session["_id"]},
                            {
                                "$set": {
                                    "auto_refresh_exhausted": True,
                                    "last_checked": now_utc,
                                }
                            },
                        )
                        summary["quarantined"] += 1
                        logger.warning(
                            f"[Validation Gate] Anomalia przy re-checku PROVISIONAL->OFFICIAL sesji {session.get('_id')}: {anomaly_flags}"
                        )
                    elif new_checksum == existing_checksum:
                        await db["sessions"].update_one(
                            {"_id": session["_id"]},
                            {
                                "$set": {
                                    "documents": candidate_doc.get("documents") or [],
                                    "results_status": "OFFICIAL",
                                    "results_verified_at": now_utc,
                                    "auto_refresh_exhausted": True,
                                    "last_checked": now_utc,
                                    "checksum": existing_checksum,
                                }
                            },
                        )
                        await db["sessions_review"].delete_one({"_id": session["_id"]})
                        summary["verified_official"] += 1
                    else:
                        candidate_doc["results_status"] = "OFFICIAL"
                        candidate_doc["results_verified_at"] = now_utc
                        candidate_doc["auto_refresh_exhausted"] = True
                        candidate_doc["previous_checksum"] = existing_checksum
                        candidate_doc.pop("review_reason", None)
                        candidate_doc.pop("anomaly_flags", None)
                        candidate_doc.pop("original_checksum", None)

                        await db["sessions"].replace_one({"_id": session["_id"]}, candidate_doc, upsert=True)
                        await db["sessions_review"].delete_one({"_id": session["_id"]})
                        await notify_season_started_for_session(db, candidate_doc)
                        label = f"{candidate_doc.get('event_place') or ''} ({candidate_doc.get('date') or ''})".strip()
                        await mark_model_needs_retrain(db, session_label=label)
                        clear_cache("medium")
                        summary["updated"] += 1
                        summary["verified_official"] += 1
                        if str(candidate_doc.get("session_type") or "").strip().upper() == "COMPETITION":
                            triggered_competition_session_id = str(candidate_doc.get("_id") or "")

                _register_training_target(candidate_doc)
            except Exception as e:
                logger.warning(f"Auto-refresh sesji {session.get('_id')} nie powiódł się: {e}")

        # Automatyczna aktualizacja cen ESM po zapisaniu wyników konkursu (błąd nie przerywa treningów PDF)
        if triggered_competition_session_id:
            try:
                esm_result = await sync_esm_prices_with_retry(
                    db,
                    session_id=triggered_competition_session_id,
                    countries_dict=load_countries_dict(),
                    is_new_trigger=True,
                )
                summary["esm_triggered"] = 1
                summary["esm_changed_count"] = int(esm_result.get("changed_count") or 0)
            except Exception as e:
                logger.warning(f"[ESM] Nieoczekiwany błąd triggera cen po konkursie {triggered_competition_session_id}: {e}")

        # Celowane automatyczne dociąganie PDF treningowych / serii próbnych
        try:
            from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager

            pdf_mgr = get_pdf_training_job_manager()
            if not pdf_mgr.is_running:
                if include_all_season_trainings:
                    cur_season = get_current_fis_season_code()
                    pending_q: Dict[str, Any] = {
                        "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
                        "trainings_processed": {"$ne": True},
                        "season": cur_season,
                        "documents.type": {
                            "$regex": _TRAINING_PDF_TYPE_REGEX,
                            "$options": "i",
                        },
                    }
                    pending_trainings = await db["sessions"].count_documents(pending_q)
                    if pending_trainings > 0:
                        res = await pdf_mgr.run_job(
                            db,
                            season=cur_season,
                            max_sessions=50,
                            date_from=None,
                            direct_save=True,
                            persist_status_to_db=persist_worker_status,
                        )
                        summary["trainings_triggered"] = int(res.get("processed_sessions_in_batch") or 0)
                        summary["trainings_saved_direct"] = int(res.get("saved_direct") or 0)
                        if (res.get("saved_direct") or 0) > 0 or (res.get("saved_to_review") or 0) > 0:
                            await mark_model_needs_retrain(db, session_label="Nowe treningi / serie próbne (PDF)")
                            clear_cache("medium")
                else:
                    # W trybie automatycznym ograniczamy się wyłącznie do konkretnych _id sesji
                    # z bieżącego okna kalendarza (bez skanu całego sezonu / 7 dni).
                    window_training_docs = (
                        await db["sessions"]
                        .find(
                            {
                                "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
                                "date": {"$in": window_dates},
                                "trainings_processed": {"$ne": True},
                                "documents.type": {
                                    "$regex": _TRAINING_PDF_TYPE_REGEX,
                                    "$options": "i",
                                },
                            },
                            {"_id": 1},
                        )
                        .sort([("date", 1), ("time", 1), ("_id", 1)])
                        .to_list(length=50)
                    )
                    for doc in window_training_docs:
                        sid = str(doc.get("_id") or "")
                        if sid and sid not in seen_training_ids:
                            seen_training_ids.add(sid)
                            target_training_session_ids.append(sid)

                    if target_training_session_ids:
                        res = await pdf_mgr.run_job(
                            db,
                            season=None,
                            session_ids=target_training_session_ids,
                            max_sessions=len(target_training_session_ids),
                            direct_save=True,
                            persist_status_to_db=persist_worker_status,
                        )
                        summary["trainings_triggered"] = int(res.get("processed_sessions_in_batch") or 0)
                        summary["trainings_saved_direct"] = int(res.get("saved_direct") or 0)
                        if (res.get("saved_direct") or 0) > 0 or (res.get("saved_to_review") or 0) > 0:
                            await mark_model_needs_retrain(db, session_label="Nowe treningi / serie próbne (PDF)")
                            clear_cache("medium")
        except Exception as e:
            logger.warning(f"Auto-refresh treningów PDF nie powiódł się: {e}")

        return summary
    finally:
        coordinator.release()


async def _fetch_schedule_snapshot(db, now_pl: datetime.datetime) -> Tuple[List[Dict[str, Any]], int]:
    if db is None:
        return [], 0
    try:
        window_dates = [
            (now_pl.date() + datetime.timedelta(days=offset)).isoformat()
            for offset in _TRAINING_WINDOW_OFFSETS
        ]
        pending_sessions = (
            await db["sessions"]
            .find(
                {
                    "auto_refresh_exhausted": {"$ne": True},
                    "$or": [
                        {"date": {"$in": window_dates}, "results_data.results.0": {"$exists": False}},
                        {"results_status": "PROVISIONAL"},
                    ],
                },
                {
                    "_id": 1,
                    "date": 1,
                    "time": 1,
                    "session_type": 1,
                    "title": 1,
                    "results_status": 1,
                    "results_first_seen_at": 1,
                },
            )
            .sort([("date", 1), ("time", 1), ("_id", 1)])
            .to_list(length=100)
        )

        pending_trainings = await db["sessions"].count_documents(
            {
                "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
                "date": {"$in": window_dates},
                "trainings_processed": {"$ne": True},
                "documents.type": {
                    "$regex": _TRAINING_PDF_TYPE_REGEX,
                    "$options": "i",
                },
            }
        )
        return pending_sessions, int(pending_trainings)
    except Exception:
        return [], 0


async def session_auto_refresh_loop(app) -> None:
    """Dynamiczna pętla schedulera oparta o okna zaplanowanych sesji i treningów w bazie."""
    await asyncio.sleep(STARTUP_GRACE_SECONDS)
    while True:
        try:
            db = getattr(app, "database", None)
            now_pl = datetime.datetime.now(WARSAW_TZ)
            pending_sessions, pending_trainings = await _fetch_schedule_snapshot(db, now_pl)
            decision = evaluate_schedule_window(
                now_pl=now_pl,
                pending_sessions=pending_sessions,
                pending_trainings_count=pending_trainings,
                start_delay_minutes=settings.SCHEDULER_START_DELAY_MINUTES,
                session_interval_minutes=settings.SCHEDULER_SESSION_POLL_INTERVAL_MINUTES,
                post_window_hours=settings.SCHEDULER_POST_WINDOW_HOURS,
                official_recheck_minutes=settings.SCHEDULER_OFFICIAL_RECHECK_MINUTES,
                training_lookback_hours=settings.SCHEDULER_TRAINING_LOOKBACK_HOURS,
                training_interval_minutes=settings.SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES,
                idle_max_sleep_minutes=settings.SCHEDULER_IDLE_MAX_SLEEP_MINUTES,
            )

            if decision["should_run_now"] and db is not None:
                logger.info(f"[Scheduler] Start cyklu ({decision['mode']}): {decision['reason']}")
                await run_auto_refresh_cycle(db)
                now_after = datetime.datetime.now(WARSAW_TZ)
                pending_after, trainings_after = await _fetch_schedule_snapshot(db, now_after)
                delay_seconds, mode_label = compute_next_scheduler_delay_seconds(
                    now_after, pending_after, trainings_after
                )
            else:
                delay_seconds = decision["delay_seconds"]
                mode_label = decision["mode"]
                logger.info(f"[Scheduler] Pominięto cykl ({mode_label}): {decision['reason']}")

            logger.info(f"[Scheduler] Następne wybudzenie za {delay_seconds}s (tryb: {mode_label}).")
            await asyncio.sleep(delay_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Błąd w pętli auto-odświeżania sesji: {e}")
            await asyncio.sleep(900)
