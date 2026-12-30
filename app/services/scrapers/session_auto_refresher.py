import asyncio
import datetime
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from pymongo.errors import DuplicateKeyError

from app.config import settings
from app.infrastructure.cache import clear_cache
from app.services.dictionaries.country_loader import load_countries_dict
from app.services.draft_service import get_current_fis_season_code, notify_season_started_for_session
from app.services.prediction.calendar_service import parse_date_range_end, parse_date_range_start
from app.services.prediction.retrain_state import mark_model_needs_retrain
from app.services.scrapers.data_validation import validate_session_payload
from app.services.scrapers.event_scraper import WARSAW_TZ, fetch_event_details
from app.services.scrapers.generate_results import process_single_race
from app.services.scrapers.live_results_service import (
    get_live_results_snapshot,
    is_live_session_complete,
    persist_live_session_provisional,
)
from app.services.scrapers.results_job_manager import (
    compare_core_results,
    generate_full_checksum,
    merge_live_telemetry_into_fis_results,
)
from app.services.scrapers.schedule_window import (
    SCHEDULER_POST_WINDOW_HOURS,
    SCHEDULER_START_DELAY_MINUTES,
    TRAINING_PDF_TYPE_REGEX,
    TRAINING_SESSION_ID_SUFFIX_REGEX,
    TRAINING_WINDOW_OFFSETS,
    detect_new_training_pdf_urls,
    evaluate_schedule_window,
    extract_training_pdf_url_set,
    get_unprocessed_training_pdf_docs,
    parse_session_start_dt,
    parse_utc_datetime,
)
from app.services.scrapers.scraper import fetch_fis_calendar
from app.services.scrapers.sync_coordinator import get_sync_coordinator, run_in_scraper_executor

logger = logging.getLogger(__name__)

# Backwards-compatible aliases pointing to the single source of truth in schedule_window.py
AUTO_REFRESH_START_DELAY_MINUTES = SCHEDULER_START_DELAY_MINUTES
AUTO_REFRESH_MAX_WINDOW_HOURS = SCHEDULER_POST_WINDOW_HOURS
STARTUP_GRACE_SECONDS = 120

_TRAINING_PDF_TYPE_REGEX = TRAINING_PDF_TYPE_REGEX
_TRAINING_WINDOW_OFFSETS = TRAINING_WINDOW_OFFSETS

CALENDAR_SYNC_STATE_ID = "calendar_sync_state"
CALENDAR_SYNC_UPCOMING_DAYS = 21

ESM_PRICE_SYNC_STATE_ID = "esm_price_sync_state"
ESM_PRICE_RETRY_MINUTES = settings.ESM_PRICE_RETRY_MINUTES
ESM_PRICE_MAX_ATTEMPTS = settings.ESM_PRICE_MAX_ATTEMPTS
ESM_PRICE_MAX_WINDOW_HOURS = settings.ESM_PRICE_MAX_WINDOW_HOURS
_POST_COMPETITION_TRIGGER_SOURCES = {"competition", "retry", "review_approve"}


async def is_esm_price_sync_due(
    db,
    now_utc: Optional[datetime.datetime] = None,
) -> Tuple[bool, str]:
    """
    Lekki helper sprawdzający, czy należy uruchomić synchronizację cen ESM:
    - 'esm_price_retry': gdy pending=True i now >= next_retry_at w oknie MAX_WINDOW_HOURS / MAX_ATTEMPTS.
    - 'esm_daily_sync': gdy ESM_PRICE_DAILY_SYNC_ENABLED=True, konfiguracja ESM jest kompletna
      oraz brak dokumentu stanu LUB now >= next_scheduled_sync_at.
    """
    if db is None:
        return False, "no_db"

    from app.config import get_missing_esm_env_keys

    now_dt = now_utc or datetime.datetime.now(datetime.timezone.utc)
    max_attempts = max(1, int(settings.ESM_PRICE_MAX_ATTEMPTS))
    max_window_hours = max(1, int(settings.ESM_PRICE_MAX_WINDOW_HOURS))
    missing_keys = get_missing_esm_env_keys()

    state = await db["system_events"].find_one(
        {"_id": ESM_PRICE_SYNC_STATE_ID},
        {
            "pending": 1,
            "next_retry_at": 1,
            "attempts": 1,
            "triggered_at": 1,
            "next_scheduled_sync_at": 1,
            "last_status": 1,
            "missing_env_keys": 1,
        },
    )

    if state and state.get("pending") is True:
        triggered_at = parse_utc_datetime(state.get("triggered_at"))
        next_retry_at = parse_utc_datetime(state.get("next_retry_at"))
        attempts = int(state.get("attempts") or 0)
        within_window = triggered_at is None or now_dt <= (
            triggered_at + datetime.timedelta(hours=max_window_hours)
        )
        if attempts < max_attempts and within_window and (next_retry_at is None or now_dt >= next_retry_at):
            if not missing_keys:
                return True, "esm_price_retry"

    if not settings.ESM_PRICE_DAILY_SYNC_ENABLED:
        return False, "disabled"

    if missing_keys:
        return False, "skipped_no_config"

    if state is None:
        return True, "esm_daily_sync"

    next_scheduled = parse_utc_datetime(state.get("next_scheduled_sync_at"))
    if next_scheduled is None or now_dt >= next_scheduled:
        return True, "esm_daily_sync"

    return False, "not_due"


async def sync_esm_prices_with_retry(
    db,
    session_id: Optional[str] = None,
    countries_dict: Optional[Dict[str, Any]] = None,
    is_new_trigger: bool = False,
    trigger_source: str = "competition",
    include_raw: bool = False,
) -> Dict[str, Any]:
    """
    Synchronizuje ceny ESM z automatycznym mechanizmem retry i fallbackiem dziennym w system_events
    (_id: 'esm_price_sync_state'). Błąd ESM lub brak sekretów nigdy nie przerywa głównej synchronizacji.
    """
    result: Dict[str, Any] = {
        "status": "skipped",
        "changed_count": 0,
        "price_changed_count": 0,
        "status_changed_count": 0,
        "saved_count": 0,
    }
    if db is None:
        return result

    retry_minutes = max(1, int(settings.ESM_PRICE_RETRY_MINUTES))
    max_attempts = max(1, int(settings.ESM_PRICE_MAX_ATTEMPTS))
    max_window_hours = max(1, int(settings.ESM_PRICE_MAX_WINDOW_HOURS))
    daily_interval_hours = max(1, int(settings.ESM_PRICE_DAILY_SYNC_INTERVAL_HOURS))

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    next_scheduled_sync_at = now_utc + datetime.timedelta(hours=daily_interval_hours)
    state_col = db["system_events"]
    is_post_competition = trigger_source in _POST_COMPETITION_TRIGGER_SOURCES

    if is_new_trigger:
        triggered_at = now_utc
        attempts_so_far = 0
        target_session_id = session_id
        await state_col.update_one(
            {"_id": ESM_PRICE_SYNC_STATE_ID},
            {
                "$set": {
                    "pending": is_post_competition,
                    "triggered_by_session_id": target_session_id,
                    "triggered_at": triggered_at,
                    "attempts": 0,
                    "next_retry_at": None,
                    "last_status": "pending",
                    "last_error": None,
                    "last_trigger_source": trigger_source,
                    "updated_at": now_utc,
                }
            },
            upsert=True,
        )
    elif trigger_source == "daily":
        state = await state_col.find_one({"_id": ESM_PRICE_SYNC_STATE_ID}) or {}
        triggered_at = parse_utc_datetime(state.get("triggered_at")) or now_utc
        attempts_so_far = int(state.get("attempts") or 0)
        target_session_id = session_id or state.get("triggered_by_session_id")
    else:
        state = await state_col.find_one({"_id": ESM_PRICE_SYNC_STATE_ID})
        if not state or not state.get("pending"):
            result["status"] = "no_pending"
            return result

        triggered_at = parse_utc_datetime(state.get("triggered_at")) or now_utc
        attempts_so_far = int(state.get("attempts") or 0)
        next_retry_at = parse_utc_datetime(state.get("next_retry_at"))
        target_session_id = session_id or state.get("triggered_by_session_id")
        window_end = triggered_at + datetime.timedelta(hours=max_window_hours)

        if attempts_so_far >= max_attempts or now_utc > window_end:
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        "pending": False,
                        "next_retry_at": None,
                        "next_scheduled_sync_at": next_scheduled_sync_at,
                        "last_status": "exhausted",
                        "last_trigger_source": trigger_source,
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
            trigger_source=trigger_source,
        )
        esm_status = esm_res.get("status")
        esm_summary = esm_res.get("summary") or {}
        esm_details = esm_res.get("details") or {}
        price_changed_count = int(
            esm_summary.get("price_changed_count")
            if esm_summary.get("price_changed_count") is not None
            else (esm_summary.get("changed_count") or 0)
        )
        status_changed_count = int(esm_summary.get("status_changed_count") or 0)
        saved_count = int(esm_summary.get("successfully_saved_to_db") or 0)
        unmatched_list = esm_details.get("not_found_in_db") or []
        unmatched_count = int(esm_summary.get("not_found_in_db_count") or len(unmatched_list))
        unmatched_sample = [str(name) for name in unmatched_list[:15]]
        duplicate_count = int(esm_summary.get("duplicate_in_fis_count") or 0)
        missing_env_keys = list(esm_res.get("missing_env_keys") or [])

        result["changed_count"] = price_changed_count
        result["price_changed_count"] = price_changed_count
        result["status_changed_count"] = status_changed_count
        result["saved_count"] = saved_count
        if include_raw:
            result["esm_result"] = esm_res

        common_state_fields: Dict[str, Any] = {
            "last_checked_at": now_utc,
            "next_scheduled_sync_at": next_scheduled_sync_at,
            "last_changed_count": price_changed_count,
            "last_price_changed_count": price_changed_count,
            "last_status_changed_count": status_changed_count,
            "last_unmatched_count": unmatched_count,
            "last_unmatched_sample": unmatched_sample,
            "last_duplicate_count": duplicate_count,
            "missing_env_keys": missing_env_keys,
            "last_trigger_source": trigger_source,
            "updated_at": now_utc,
        }

        if esm_status == "skipped_no_config":
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        **common_state_fields,
                        "pending": False,
                        "next_retry_at": None,
                        "last_status": "skipped_no_config",
                        "last_error": None,
                    }
                },
                upsert=True,
            )
            result["status"] = "skipped_no_config"
            result["missing_env_keys"] = missing_env_keys
            return result

        if saved_count > 0 or price_changed_count > 0 or status_changed_count > 0:
            clear_cache("short")
            clear_cache("medium")
            common_state_fields["last_synced_at"] = now_utc

        if price_changed_count > 0:
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        **common_state_fields,
                        "pending": False,
                        "attempts": attempts_so_far + 1,
                        "next_retry_at": None,
                        "last_status": "synced",
                        "last_error": None,
                    }
                },
                upsert=True,
            )
            logger.info(
                f"[ESM] Zsynchronizowano ceny ({trigger_source}, session={target_session_id}): "
                f"price_changed={price_changed_count}, status_changed={status_changed_count}, saved={saved_count}."
            )
            result["status"] = "synced"
            return result

        # price_changed_count == 0 (ew. status_changed_count > 0)
        new_attempts = attempts_so_far + 1
        next_retry = now_utc + datetime.timedelta(minutes=retry_minutes)
        window_end = triggered_at + datetime.timedelta(hours=max_window_hours)
        keep_pending = is_post_competition and new_attempts < max_attempts and next_retry <= window_end

        if status_changed_count > 0:
            last_status = "synced_status_only"
        elif keep_pending:
            last_status = "waiting_retry"
        elif is_post_competition:
            last_status = "exhausted"
        else:
            last_status = "no_change"

        await state_col.update_one(
            {"_id": ESM_PRICE_SYNC_STATE_ID},
            {
                "$set": {
                    **common_state_fields,
                    "pending": keep_pending,
                    "attempts": new_attempts,
                    "next_retry_at": next_retry if keep_pending else None,
                    "last_status": last_status,
                    "last_error": None,
                }
            },
            upsert=True,
        )
        logger.info(
            f"[ESM] Brak zmian cen ({trigger_source}, status_changed={status_changed_count}, "
            f"attempt {new_attempts}/{max_attempts}). "
            f"{'Retry zaplanowany na ' + next_retry.isoformat() if keep_pending else f'Status: {last_status}.'}"
        )
        result["status"] = last_status
        return result
    except Exception as exc:
        new_attempts = attempts_so_far + 1
        next_retry = now_utc + datetime.timedelta(minutes=retry_minutes)
        window_end = triggered_at + datetime.timedelta(hours=max_window_hours)
        keep_pending = is_post_competition and new_attempts < max_attempts and next_retry <= window_end
        err_status = "error_retry" if keep_pending else ("exhausted" if is_post_competition else "error_daily")
        try:
            await state_col.update_one(
                {"_id": ESM_PRICE_SYNC_STATE_ID},
                {
                    "$set": {
                        "pending": keep_pending,
                        "attempts": new_attempts,
                        "next_retry_at": next_retry if keep_pending else None,
                        "last_checked_at": now_utc,
                        "next_scheduled_sync_at": next_scheduled_sync_at,
                        "last_trigger_source": trigger_source,
                        "last_status": err_status,
                        "last_error": str(exc)[:500],
                        "updated_at": now_utc,
                    }
                },
                upsert=True,
            )
        except Exception:
            pass
        logger.warning(
            f"[ESM] Błąd synchronizacji cen ({trigger_source}, attempt {new_attempts}/{max_attempts}): {exc}"
        )
        result["status"] = err_status
        result["error"] = str(exc)[:500]
        return result


def _build_training_reset_fields(
    session_doc: Dict[str, Any],
    new_documents: Optional[List[Dict[str, Any]]],
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Jeśli w new_documents pojawił się nowy URL PDF treningu/serii próbnej (nieobecny w processed_training_urls),
    zwraca pola do aktualizacji w MongoDB (trainings_processed=False + ewentualny seed legacy
    processed_training_urls dla starych sesji oznaczonych jako trainings_processed=True).
    """
    new_pdf_urls = detect_new_training_pdf_urls(session_doc, new_documents)
    if not new_pdf_urls:
        return {}, []
    reset_fields: Dict[str, Any] = {"trainings_processed": False}
    if session_doc.get("trainings_processed") is True and not isinstance(session_doc.get("processed_training_urls"), list):
        legacy_urls = sorted(extract_training_pdf_url_set(session_doc.get("documents")))
        if legacy_urls:
            reset_fields["processed_training_urls"] = legacy_urls
    return reset_fields, new_pdf_urls


def _has_training_pdf_doc(session_doc: Dict[str, Any]) -> bool:
    return bool(get_unprocessed_training_pdf_docs(session_doc))


async def is_calendar_sync_due(
    db,
    now_utc: Optional[datetime.datetime] = None,
    season: Optional[str] = None,
) -> Tuple[bool, str, str]:
    """
    Sprawdza, czy należy uruchomić Auto-Season Calendar Sync:
    - jeśli AUTO_CALENDAR_SYNC_ENABLED=False -> False
    - True gdy: brak dokumentu calendar_sync_state LUB now >= next_run_at
      LUB count_documents({"season": cur_season}) == 0.
    """
    cur_season = str(season or get_current_fis_season_code()).strip()
    if not settings.AUTO_CALENDAR_SYNC_ENABLED or db is None:
        return False, "disabled", cur_season

    now_dt = now_utc or datetime.datetime.now(datetime.timezone.utc)
    state = await db["system_events"].find_one(
        {"_id": CALENDAR_SYNC_STATE_ID},
        {"next_run_at": 1, "season": 1, "categories": 1},
    )
    season_count = await db["sessions"].count_documents({"season": cur_season})

    if state is None:
        return True, "missing_state", cur_season
    if season_count == 0:
        return True, "empty_season", cur_season
    if settings.FANTASY_PK_ENABLED:
        synced_cats = {str(c).strip().upper() for c in (state.get("categories") or []) if str(c).strip()}
        if "COC" not in synced_cats:
            return True, "fantasy_pk_coc_missing", cur_season

    next_run_at = parse_utc_datetime(state.get("next_run_at"))
    if next_run_at is None or now_dt >= next_run_at:
        return True, "interval_due", cur_season

    return False, "not_due", cur_season


async def sync_season_calendar_metadata(
    db,
    season: Optional[str] = None,
    categories: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Bezobsługowa synchronizacja kalendarza FIS (auto-seed nowego sezonu 2028+ oraz cykliczne
    odświeżanie zmian metadanych bez nadpisywania wyników istniejących sesji).
    - Nowe sesje wstawia jako PENDING (results_data={"results": []}, is_cancelled=False, auto_refresh_exhausted=False).
    - Dla istniejących sesji bez wyników aktualizuje wyłącznie: date, time, documents, raceUrl, codex, title, event_id.
    - Jeśli pojawił się nowy URL PDF treningu/próbnej nieobecny w processed_training_urls -> trainings_processed=False.
    - Zapisuje znacznik w system_events (_id: "calendar_sync_state").
    """
    cur_season = str(season or get_current_fis_season_code()).strip()
    if categories is None:
        cat_list = [c.strip().upper() for c in str(settings.AUTO_CALENDAR_CATEGORIES or "").split(",") if c.strip()]
        if settings.FANTASY_PK_ENABLED and "COC" not in cat_list:
            cat_list.append("COC")
    else:
        cat_list = [str(c).strip().upper() for c in categories if str(c).strip()]

    now_pl = datetime.datetime.now(WARSAW_TZ)
    now_utc = now_pl.astimezone(datetime.timezone.utc)
    today_date = now_pl.date()
    upcoming_horizon = today_date + datetime.timedelta(days=CALENDAR_SYNC_UPCOMING_DAYS)
    default_year = int(cur_season) if cur_season.isdigit() else now_pl.year
    interval_hours = max(1, int(settings.AUTO_CALENDAR_SYNC_INTERVAL_HOURS))

    summary: Dict[str, Any] = {
        "season": cur_season,
        "categories": cat_list,
        "events_checked": 0,
        "inserted_count": 0,
        "updated_meta_count": 0,
    }
    if db is None:
        return summary

    sessions_col = db["sessions"]
    existing_event_ids = {
        str(eid).strip()
        for eid in await sessions_col.distinct("event_id", {"season": cur_season})
        if eid is not None and str(eid).strip()
    }

    for cat in cat_list:
        try:
            calendar = await run_in_scraper_executor(
                fetch_fis_calendar,
                seasoncode=cur_season,
                categorycode=cat,
                gendercode="M",
                seasonmonth="",
                eventselection="actual",
            ) or []
        except Exception as exc:
            logger.warning(f"[CalendarSync] Błąd pobierania kalendarza {cur_season}/{cat}: {exc}")
            continue

        for event in calendar:
            event_id = str(event.get("id") or "").strip()
            if not event_id:
                continue

            is_missing_in_db = event_id not in existing_event_ids
            if event.get("is_cancelled") is True and is_missing_in_db:
                continue

            raw_date_label = str(event.get("date") or "").strip()
            try:
                ev_start = parse_date_range_start(raw_date_label, default_year)
                ev_end = parse_date_range_end(raw_date_label, default_year)
                is_upcoming_21d = ev_end >= today_date and ev_start <= upcoming_horizon
            except Exception:
                is_upcoming_21d = False

            if not (is_missing_in_db or is_upcoming_21d):
                continue

            summary["events_checked"] += 1
            event_place = str(event.get("place") or "").strip() or "UNKNOWN"
            event_country = str(event.get("country") or "").strip() or "UNKNOWN"

            try:
                details = await run_in_scraper_executor(
                    fetch_event_details,
                    sectorcode="JP",
                    eventid=event_id,
                    seasoncode=cur_season,
                    filter_gender="M",
                    mode="IND",
                    categorycode=cat,
                ) or []
            except Exception as exc:
                logger.warning(f"[CalendarSync] Błąd pobierania eventu {event_id} ({cur_season}/{cat}): {exc}")
                continue

            existing_projection = {
                "_id": 1,
                "event_id": 1,
                "date": 1,
                "time": 1,
                "documents": 1,
                "raceUrl": 1,
                "codex": 1,
                "title": 1,
                "training_date": 1,
                "training_time": 1,
                "training_codex": 1,
                "trial_date": 1,
                "trial_time": 1,
                "trainings_processed": 1,
                "processed_training_urls": 1,
                "results_data.results": {"$slice": 1},
            }
            for race in details:
                race_id = str(race.get("raceId") or "").strip()
                codex = str(race.get("codex") or "").strip() or None
                if not race_id and not codex:
                    continue

                existing = None
                if race_id and codex:
                    existing = await sessions_col.find_one({"_id": f"{race_id}_{codex}"}, existing_projection)
                if not existing and race_id:
                    existing = await sessions_col.find_one(
                        {
                            "raceId": race_id,
                            "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)(?:_\\d+)?$", "$options": "i"}},
                        },
                        existing_projection,
                    )
                if not existing and race.get("date") and race.get("session_type"):
                    existing = await sessions_col.find_one(
                        {
                            "date": race.get("date"),
                            "event_place": event_place,
                            "session_type": race.get("session_type"),
                            "category_code": cat,
                            "gender": race.get("gender") or "M",
                            "title": race.get("title") or "",
                            "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)(?:_\\d+)?$", "$options": "i"}},
                        },
                        existing_projection,
                    )

                if existing is None:
                    new_id = (
                        f"{race_id}_{codex}"
                        if (race_id and codex)
                        else (race_id or f"PENDING_{cur_season}_{event_id}_{codex}")
                    )
                    new_doc: Dict[str, Any] = {
                        "_id": new_id,
                        "raceId": race_id or None,
                        "raceUrl": race.get("raceUrl"),
                        "codex": codex,
                        "title": race.get("title") or "",
                        "event_id": event_id,
                        "event_place": event_place,
                        "event_country": event_country,
                        "season": cur_season,
                        "category_code": cat,
                        "race_category": race.get("race_category") or cat,
                        "session_type": race.get("session_type") or "COMPETITION",
                        "type": race.get("type") or "IND",
                        "gender": race.get("gender") or "M",
                        "date": race.get("date"),
                        "time": race.get("time"),
                        "training_date": race.get("training_date"),
                        "training_time": race.get("training_time"),
                        "training_codex": race.get("training_codex"),
                        "trial_date": race.get("trial_date"),
                        "trial_time": race.get("trial_time"),
                        "documents": race.get("documents") or [],
                        "results_status": "PENDING",
                        "results_data": {"results": []},
                        "is_cancelled": False,
                        "auto_refresh_exhausted": False,
                        "trainings_processed": False,
                        "last_checked": now_utc,
                    }
                    try:
                        await sessions_col.insert_one(new_doc)
                        summary["inserted_count"] += 1
                        existing_event_ids.add(event_id)
                    except DuplicateKeyError:
                        continue
                else:
                    existing_results = (existing.get("results_data") or {}).get("results")
                    has_results = isinstance(existing_results, list) and len(existing_results) > 0
                    if has_results:
                        continue

                    meta_updates: Dict[str, Any] = {}
                    for fld in (
                        "date",
                        "time",
                        "documents",
                        "raceUrl",
                        "codex",
                        "title",
                        "training_date",
                        "training_time",
                        "training_codex",
                        "trial_date",
                        "trial_time",
                    ):
                        new_val = race.get(fld)
                        if new_val and new_val != existing.get(fld):
                            meta_updates[fld] = new_val
                    if event_id and existing.get("event_id") != event_id:
                        meta_updates["event_id"] = event_id

                    training_reset, _new_urls = _build_training_reset_fields(existing, race.get("documents"))
                    if training_reset:
                        meta_updates.update(training_reset)

                    if meta_updates:
                        meta_updates["last_checked"] = now_utc
                        await sessions_col.update_one({"_id": existing["_id"]}, {"$set": meta_updates})
                        summary["updated_meta_count"] += 1

    next_run_at = now_utc + datetime.timedelta(hours=interval_hours)
    await db["system_events"].update_one(
        {"_id": CALENDAR_SYNC_STATE_ID},
        {
            "$set": {
                "last_run_at": now_utc,
                "season": cur_season,
                "categories": cat_list,
                "events_checked": summary["events_checked"],
                "inserted_count": summary["inserted_count"],
                "updated_meta_count": summary["updated_meta_count"],
                "next_run_at": next_run_at,
            }
        },
        upsert=True,
    )
    logger.info(
        f"[CalendarSync] Sezon {cur_season}: sprawdzono {summary['events_checked']} eventów, "
        f"dodano {summary['inserted_count']} sesji PENDING, zaktualizowano metadane {summary['updated_meta_count']} sesji. "
        f"Następny sync: {next_run_at.isoformat()}."
    )
    if settings.FANTASY_PK_ENABLED:
        try:
            from app.services.fantasy_pk.gameweek_service import sync_pk_gameweeks_from_sessions

            await sync_pk_gameweeks_from_sessions(db, season=cur_season)
        except Exception as pk_exc:
            logger.warning(f"[Fantasy PK] Błąd synchronizacji kolejek PK po sync kalendarza: {pk_exc}")
    return summary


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
    force_calendar_sync: bool = False,
) -> Dict[str, int]:
    """
    Pojedynczy cykl automatycznego odświeżania:
    0. Jeśli włączony AUTO_CALENDAR_SYNC_ENABLED i kalendarz wymaga sync (brak stanu / upłynął interwał /
       0 sesji bieżącego sezonu FIS) -> synchronizuje metadane kalendarza i seeduje przyszłe sesje PENDING.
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
        "calendar_inserted": 0,
        "calendar_updated_meta": 0,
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
        # 0. Auto-Season Calendar Sync (bezobsługowy seed 2028+ oraz cykliczne odświeżanie metadanych)
        if settings.AUTO_CALENDAR_SYNC_ENABLED:
            try:
                cal_due, cal_reason, cal_season = await is_calendar_sync_due(db)
                if force_calendar_sync or cal_due:
                    logger.info(
                        f"[CalendarSync] Uruchamiam synchronizację kalendarza sezonu {cal_season} "
                        f"(powód: {'forced' if force_calendar_sync else cal_reason})."
                    )
                    cal_res = await sync_season_calendar_metadata(db, season=cal_season)
                    summary["calendar_inserted"] = int(cal_res.get("inserted_count") or 0)
                    summary["calendar_updated_meta"] = int(cal_res.get("updated_meta_count") or 0)
            except Exception as cal_exc:
                logger.warning(f"[CalendarSync] Synchronizacja kalendarza nie powiodła się: {cal_exc}")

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
        triggered_coc_official_session_ids: List[str] = []
        triggered_engine_tier_official_session_ids: List[str] = []
        _engine_tier_categories = {"WC", "OWG", "WSC", "SFWC", "FC"}

        def _register_training_target(session_doc: Dict[str, Any], force_include: bool = False) -> None:
            sid = session_doc.get("_id")
            if sid and sid not in seen_training_ids and (force_include or _has_training_pdf_doc(session_doc)):
                seen_training_ids.add(sid)
                target_training_session_ids.append(str(sid))

        for session in candidates:
            if coordinator.stop_requested:
                break
            state = evaluate_session_auto_refresh_state(session, now_pl=now_pl)
            if state == "skip":
                continue

            event_id = str(session.get("event_id") or "").strip()
            season = str(session.get("season") or "").strip()
            category = str(session.get("category_code") or "WC").strip().upper()
            gender = str(session.get("gender") or "M").strip().upper()
            race_id = str(session.get("raceId") or "").strip()
            mode = "TEAM" if str(session.get("type") or "").upper() == "TEAM" else "IND"

            if state == "provisional_wait":
                if event_id and season:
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
                            training_reset, new_pdf_urls = _build_training_reset_fields(session, matched.get("documents"))
                            if training_reset:
                                doc_updates.update(training_reset)
                            await db["sessions"].update_one({"_id": session["_id"]}, {"$set": doc_updates})
                            updated_view = dict(session)
                            updated_view.update(doc_updates)
                            _register_training_target(updated_view, force_include=bool(new_pdf_urls))
                            continue
                    except Exception as e:
                        logger.warning(f"Odświeżanie metadanych PROVISIONAL eventu {event_id} nie powiodło się: {e}")
                _register_training_target(session)
                continue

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
                            training_reset, new_pdf_urls = _build_training_reset_fields(session, matched.get("documents"))
                            if training_reset:
                                doc_updates.update(training_reset)
                            await db["sessions"].update_one({"_id": session["_id"]}, {"$set": doc_updates})
                            updated_view = dict(session)
                            updated_view.update(doc_updates)
                            _register_training_target(updated_view, force_include=bool(new_pdf_urls))
                    except Exception as e:
                        logger.warning(f"Odświeżanie metadanych eventu {event_id} nie powiodło się: {e}")
                        _register_training_target(session)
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

            # Jeśli LIVE_ENABLED=true i trwa aktywne okno sesji, sprawdź najpierw ukończenie snapshotu LIVE
            # przed odpytaniem pełnego HTML FIS.
            if state == "due" and settings.LIVE_ENABLED and session.get("codex"):
                try:
                    live_snapshot = await get_live_results_snapshot(
                        db,
                        session_id=str(session.get("_id") or ""),
                    )
                    if is_live_session_complete(live_snapshot):
                        live_save = await persist_live_session_provisional(db, session, live_snapshot)
                        if live_save.get("saved"):
                            summary["updated"] += 1
                            summary["provisional"] += 1
                            # Celowo NIE uruchamiamy triggera cen ESM po zapisie COMPETITION jako PROVISIONAL z LIVE:
                            # czekamy na oficjalną weryfikację LIVE -> FIS_VERIFIED (lub akceptację kwarantanny LIVE_VS_FIS_DIFF),
                            # aby nie odpytywać ESM sekundę po zakończeniu skoku, zanim ceny zostaną przeliczone.
                            _register_training_target(session)
                            continue
                        if live_save.get("quarantined"):
                            summary["quarantined"] += 1
                            _register_training_target(session)
                            continue
                        if live_save.get("status") in {"unchanged", "skipped_official", "skipped_non_live_provisional"}:
                            _register_training_target(session)
                            continue
                except Exception as live_exc:
                    logger.warning(f"Sprawdzenie LIVE dla sesji {session.get('_id')} nie powiodło się: {live_exc}")

            try:
                candidate_doc = dict(session)
                training_reset: Dict[str, Any] = {}
                new_pdf_urls: List[str] = []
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
                        training_reset, new_pdf_urls = _build_training_reset_fields(session, matched.get("documents"))
                        if training_reset:
                            candidate_doc.update(training_reset)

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
                            candidate_doc["live_finished_at"] = session.get("live_finished_at") or now_utc
                            candidate_doc["auto_refresh_exhausted"] = False
                            candidate_doc.pop("review_reason", None)
                            candidate_doc.pop("anomaly_flags", None)
                            candidate_doc.pop("original_checksum", None)

                            await db["sessions"].replace_one({"_id": session["_id"]}, candidate_doc, upsert=True)
                            await db["sessions_review"].delete_one({"_id": session["_id"]})
                            await notify_season_started_for_session(db, candidate_doc)
                            label = f"{candidate_doc.get('event_place') or ''} ({candidate_doc.get('date') or ''})".strip()
                            await mark_model_needs_retrain(db, session_label=label)
                            clear_cache("short")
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
                                        **training_reset,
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
                                    **training_reset,
                                }
                            },
                        )
                elif state == "recheck_due":
                    existing_checksum = session.get("checksum") or generate_full_checksum(session)
                    existing_source = str(session.get("results_source") or "").strip().upper()
                    is_live_provisional = existing_source == "LIVE"

                    if is_live_provisional and new_results:
                        live_results = (session.get("results_data") or {}).get("results") or []
                        live_diffs = compare_core_results(live_results, new_results)
                        merged_results = merge_live_telemetry_into_fis_results(live_results, new_results)

                        candidate_doc["results_data"] = dict(scraped_race["results_data"])
                        candidate_doc["results_data"]["results"] = merged_results
                        candidate_doc["results_data"]["is_cancelled"] = False
                        candidate_doc["is_cancelled"] = False
                        for fld, src_fld in (("hillSize", "hillSize"), ("hill_size_unit", "hill_size_unit"), ("hillType", "hillType")):
                            if scraped_race.get(src_fld):
                                candidate_doc[fld] = scraped_race[src_fld]
                        candidate_doc["last_checked"] = now_utc
                        candidate_doc["scrape_status"] = "OK"
                        candidate_doc["results_status"] = "OFFICIAL"
                        candidate_doc["results_source"] = "FIS_VERIFIED"
                        candidate_doc["results_verified_at"] = now_utc
                        candidate_doc["live_finished_at"] = session.get("live_finished_at") or now_utc
                        candidate_doc["auto_refresh_exhausted"] = True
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
                                        "documents": candidate_doc.get("documents") or [],
                                        "auto_refresh_exhausted": True,
                                        "last_checked": now_utc,
                                        **training_reset,
                                    }
                                },
                            )
                            summary["quarantined"] += 1
                            logger.warning(
                                f"[Validation Gate] Anomalia przy weryfikacji LIVE->FIS sesji {session.get('_id')}: {anomaly_flags}"
                            )
                        elif not live_diffs:
                            candidate_doc["previous_checksum"] = existing_checksum
                            candidate_doc.pop("review_reason", None)
                            candidate_doc.pop("anomaly_flags", None)
                            candidate_doc.pop("original_checksum", None)
                            candidate_doc.pop("live_diff_summary", None)
                            await db["sessions"].replace_one({"_id": session["_id"]}, candidate_doc, upsert=True)
                            await db["sessions_review"].delete_one({"_id": session["_id"]})
                            clear_cache("short")
                            clear_cache("medium")
                            summary["verified_official"] += 1
                            if str(candidate_doc.get("session_type") or "").strip().upper() == "COMPETITION":
                                triggered_competition_session_id = str(candidate_doc.get("_id") or "")
                                if (candidate_doc.get("results_data") or {}).get("results"):
                                    if settings.FANTASY_PK_ENABLED and category == "COC":
                                        triggered_coc_official_session_ids.append(str(candidate_doc.get("_id") or ""))
                                    elif category in _engine_tier_categories and mode != "TEAM":
                                        triggered_engine_tier_official_session_ids.append(str(candidate_doc.get("_id") or ""))
                        else:
                            review_doc = dict(candidate_doc)
                            review_doc["review_reason"] = "LIVE_VS_FIS_DIFF"
                            review_doc["anomaly_flags"] = ["LIVE_VS_FIS_DIFF"]
                            review_doc["live_diff_summary"] = live_diffs
                            review_doc["original_checksum"] = existing_checksum
                            review_doc["previous_checksum"] = existing_checksum
                            await db["sessions_review"].replace_one({"_id": session["_id"]}, review_doc, upsert=True)
                            await db["sessions"].update_one(
                                {"_id": session["_id"]},
                                {
                                    "$set": {
                                        "documents": candidate_doc.get("documents") or [],
                                        "auto_refresh_exhausted": True,
                                        "last_checked": now_utc,
                                        **training_reset,
                                    }
                                },
                            )
                            summary["quarantined"] += 1
                            logger.warning(
                                f"[LIVE vs FIS] Wykryto {len(live_diffs)} różnic dla sesji {session.get('_id')} — kwarantanna sessions_review."
                            )
                        _register_training_target(candidate_doc, force_include=bool(new_pdf_urls))
                        continue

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
                                    "documents": candidate_doc.get("documents") or [],
                                    "auto_refresh_exhausted": True,
                                    "last_checked": now_utc,
                                    **training_reset,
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
                                    **training_reset,
                                }
                            },
                        )
                        await db["sessions_review"].delete_one({"_id": session["_id"]})
                        clear_cache("short")
                        clear_cache("medium")
                        summary["verified_official"] += 1
                        if (
                            str(candidate_doc.get("session_type") or "").strip().upper() == "COMPETITION"
                            and (session.get("results_data") or {}).get("results")
                        ):
                            if settings.FANTASY_PK_ENABLED and category == "COC":
                                triggered_coc_official_session_ids.append(str(session.get("_id") or ""))
                            elif category in _engine_tier_categories and mode != "TEAM":
                                triggered_engine_tier_official_session_ids.append(str(session.get("_id") or ""))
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
                        clear_cache("short")
                        clear_cache("medium")
                        summary["updated"] += 1
                        summary["verified_official"] += 1
                        if str(candidate_doc.get("session_type") or "").strip().upper() == "COMPETITION":
                            triggered_competition_session_id = str(candidate_doc.get("_id") or "")
                            if (candidate_doc.get("results_data") or {}).get("results"):
                                if settings.FANTASY_PK_ENABLED and category == "COC":
                                    triggered_coc_official_session_ids.append(str(candidate_doc.get("_id") or ""))
                                elif category in _engine_tier_categories and mode != "TEAM":
                                    triggered_engine_tier_official_session_ids.append(str(candidate_doc.get("_id") or ""))

                _register_training_target(candidate_doc, force_include=bool(new_pdf_urls))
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
                    trigger_source="competition",
                )
                summary["esm_triggered"] = 1
                summary["esm_changed_count"] = int(esm_result.get("changed_count") or 0)
            except Exception as e:
                logger.warning(f"[ESM] Nieoczekiwany błąd triggera cen po konkursie {triggered_competition_session_id}: {e}")

        # Fantasy PK (BETA): przeliczenie cen PK + rozliczenie kolejki PK po oficjalnym konkursie COC
        if triggered_coc_official_session_ids:
            if settings.FANTASY_PK_ENABLED:
                try:
                    from app.services.fantasy_pk.scoring_service import handle_official_coc_competitions

                    await handle_official_coc_competitions(db, triggered_coc_official_session_ids)
                except Exception as pk_exc:
                    logger.warning(
                        f"[Fantasy PK] Błąd rozliczania po konkursach COC {triggered_coc_official_session_ids}: {pk_exc}"
                    )
            else:
                try:
                    from app.services.fantasy_pk.pricing_engine import update_pk_prices_for_session

                    for coc_sid in dict.fromkeys(triggered_coc_official_session_ids):
                        await update_pk_prices_for_session(db, coc_sid)
                except Exception as pk_exc:
                    logger.warning(
                        f"[FantaSKI Pricing] Błąd aktualizacji cen COC dla {triggered_coc_official_session_ids}: {pk_exc}"
                    )

        # Silnik cen FantaSKI (WC / FC): idempotentna aktualizacja po oficjalnych konkursach indywidualnych
        if triggered_engine_tier_official_session_ids:
            try:
                from app.services.fantasy_pk.pricing_engine import update_engine_tier_prices_for_session

                for tier_sid in dict.fromkeys(triggered_engine_tier_official_session_ids):
                    await update_engine_tier_prices_for_session(db, tier_sid)
            except Exception as tier_exc:
                logger.warning(
                    f"[FantaSKI Pricing] Błąd aktualizacji cen WC/FC dla {triggered_engine_tier_official_session_ids}: {tier_exc}"
                )

        # Celowane automatyczne dociąganie PDF treningowych / serii próbnych
        try:
            from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager

            pdf_mgr = get_pdf_training_job_manager()
            if not pdf_mgr.is_running:
                if include_all_season_trainings:
                    cur_season = get_current_fis_season_code()
                    pending_q: Dict[str, Any] = {
                        "_id": {"$not": {"$regex": TRAINING_SESSION_ID_SUFFIX_REGEX, "$options": "i"}},
                        "trainings_processed": {"$ne": True},
                        "season": cur_season,
                        "documents.type": {
                            "$regex": TRAINING_PDF_TYPE_REGEX,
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
                            clear_cache("short")
                            clear_cache("medium")
                else:
                    # W trybie automatycznym ograniczamy się wyłącznie do konkretnych _id sesji
                    # z bieżącego okna kalendarza (bez skanu całego sezonu / 7 dni).
                    window_training_docs = (
                        await db["sessions"]
                        .find(
                            {
                                "_id": {"$not": {"$regex": TRAINING_SESSION_ID_SUFFIX_REGEX, "$options": "i"}},
                                "date": {"$in": window_dates},
                                "trainings_processed": {"$ne": True},
                                "documents.type": {
                                    "$regex": TRAINING_PDF_TYPE_REGEX,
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
                            clear_cache("short")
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
                "_id": {"$not": {"$regex": TRAINING_SESSION_ID_SUFFIX_REGEX, "$options": "i"}},
                "date": {"$in": window_dates},
                "trainings_processed": {"$ne": True},
                "documents.type": {
                    "$regex": TRAINING_PDF_TYPE_REGEX,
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

            cal_due = False
            cal_reason = "disabled"
            if db is not None and settings.AUTO_CALENDAR_SYNC_ENABLED:
                cal_due, cal_reason, _cal_season = await is_calendar_sync_due(db)

            esm_due = False
            esm_reason = "disabled"
            if db is not None:
                esm_due, esm_reason = await is_esm_price_sync_due(db)

            if (decision["should_run_now"] or cal_due) and db is not None:
                active_mode = decision["mode"] if decision["should_run_now"] else f"calendar_sync_{cal_reason}"
                active_reason = decision["reason"] if decision["should_run_now"] else f"Auto-Season Calendar Sync ({cal_reason})."
                logger.info(f"[Scheduler] Start cyklu ({active_mode}): {active_reason}")
                sync_summary = await run_auto_refresh_cycle(db)
                if esm_due and not sync_summary.get("esm_triggered"):
                    esm_source = "daily" if esm_reason == "esm_daily_sync" else "retry"
                    await sync_esm_prices_with_retry(
                        db,
                        countries_dict=load_countries_dict(),
                        is_new_trigger=False,
                        trigger_source=esm_source,
                    )
                now_after = datetime.datetime.now(WARSAW_TZ)
                pending_after, trainings_after = await _fetch_schedule_snapshot(db, now_after)
                delay_seconds, mode_label = compute_next_scheduler_delay_seconds(
                    now_after, pending_after, trainings_after
                )
            elif esm_due and db is not None:
                esm_source = "daily" if esm_reason == "esm_daily_sync" else "retry"
                logger.info(f"[Scheduler] Start cyklu ESM ({esm_reason}).")
                await sync_esm_prices_with_retry(
                    db,
                    countries_dict=load_countries_dict(),
                    is_new_trigger=False,
                    trigger_source=esm_source,
                )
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
