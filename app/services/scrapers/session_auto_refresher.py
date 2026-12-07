import asyncio
import datetime
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.infrastructure.cache import clear_cache
from app.services.draft_service import get_current_fis_season_code, notify_season_started_for_session
from app.services.prediction.retrain_state import mark_model_needs_retrain
from app.services.scrapers.event_scraper import WARSAW_TZ, fetch_event_details
from app.services.scrapers.generate_results import process_single_race
from app.services.scrapers.schedule_window import evaluate_schedule_window, parse_session_start_dt
from app.services.scrapers.sync_coordinator import get_sync_coordinator, run_in_scraper_executor

logger = logging.getLogger(__name__)

AUTO_REFRESH_START_DELAY_MINUTES = 45
AUTO_REFRESH_MAX_WINDOW_HOURS = 20
STARTUP_GRACE_SECONDS = 120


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
        session_interval_minutes=settings.SCHEDULER_SESSION_POLL_INTERVAL_MINUTES,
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
    - 'skip': sesja ma już wyniki albo wyczerpano okno automatycznego sprawdzania
    - 'wait': nie minął jeszcze próg czasu od planowanego startu sesji
    - 'due': w oknie sprawdzania -> sprawdź wyniki na FIS
    - 'exhausted': minęło > AUTO_REFRESH_MAX_WINDOW_HOURS od startu bez wyników
    """
    res = (session_doc.get("results_data") or {}).get("results")
    if isinstance(res, list) and len(res) > 0:
        return "skip"
    if session_doc.get("auto_refresh_exhausted") is True:
        return "skip"

    date_str = str(session_doc.get("date") or "").strip()[:10]
    if not date_str:
        return "skip"
    try:
        s_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        return "skip"

    now_dt = now_pl or datetime.datetime.now(WARSAW_TZ)

    hh, mm = 12, 0
    time_str = str(session_doc.get("time") or "").strip()
    m = re.match(r"^(\d{1,2}):(\d{2})", time_str)
    if m:
        parsed_h, parsed_m = int(m.group(1)), int(m.group(2))
        if 0 <= parsed_h <= 23 and 0 <= parsed_m <= 59:
            hh, mm = parsed_h, parsed_m

    start_dt = datetime.datetime.combine(s_date, datetime.time(hh, mm), tzinfo=WARSAW_TZ)
    check_from = start_dt + datetime.timedelta(minutes=AUTO_REFRESH_START_DELAY_MINUTES)
    check_until = start_dt + datetime.timedelta(hours=AUTO_REFRESH_MAX_WINDOW_HOURS)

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
    1. Sprawdza sesje z dzisiaj/wczoraj, dla których minęło >= 1,5h od startu (co 5 minut do 5h od startu).
    2. Gdy pojawią się wyniki -> zapisuje, oznacza model ML do dotrenowania i przestaje sprawdzać.
    3. Jeśli pojawią się nieprzetworzone linki PDF do treningów/serii próbnych -> uruchamia ich ekstrakcję.
    """
    summary = {"checked": 0, "updated": 0, "exhausted": 0, "trainings_triggered": 0, "skipped_locked": 0}
    if db is None:
        return summary

    coordinator = get_sync_coordinator()
    if not await coordinator.try_acquire("auto_refresh"):
        logger.info(f"Pomijam cykl auto_refresh — aktywne inne zadanie synchronizacji: {coordinator.active_job_name}")
        summary["skipped_locked"] = 1
        return summary

    try:
        now_pl = datetime.datetime.now(WARSAW_TZ)
        date_window = [
            (now_pl.date() + datetime.timedelta(days=offset)).isoformat()
            for offset in (-1, 0, 1, 2)
        ]

        candidates = await db["sessions"].find(
            {
                "date": {"$in": date_window},
                "auto_refresh_exhausted": {"$ne": True},
                "results_data.results.0": {"$exists": False},
            }
        ).to_list(length=100)

        event_details_cache: Dict[tuple, List[Dict[str, Any]]] = {}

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
                            doc_updates: Dict[str, Any] = {"last_checked": datetime.datetime.utcnow()}
                            for fld in ("date", "time", "documents", "raceUrl", "codex", "title"):
                                if matched.get(fld):
                                    doc_updates[fld] = matched[fld]
                            await db["sessions"].update_one({"_id": session["_id"]}, {"$set": doc_updates})
                    except Exception as e:
                        logger.warning(f"Odświeżanie metadanych eventu {event_id} nie powiodło się: {e}")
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
                                session[fld] = matched[fld]

                scraped_race = await run_in_scraper_executor(
                    process_single_race,
                    {
                        "title": session.get("title") or "",
                        "raceUrl": session.get("raceUrl"),
                        "date": session.get("date"),
                        "time": session.get("time"),
                    },
                )
                new_results = (scraped_race.get("results_data") or {}).get("results") or []
                if new_results:
                    session["results_data"] = scraped_race["results_data"]
                    session["results_data"]["is_cancelled"] = False
                    session["is_cancelled"] = False
                    for fld, src_fld in (("hillSize", "hillSize"), ("hill_size_unit", "hill_size_unit"), ("hillType", "hillType")):
                        if scraped_race.get(src_fld):
                            session[fld] = scraped_race[src_fld]
                    session["last_checked"] = datetime.datetime.utcnow()
                    session["scrape_status"] = "OK"
                    session["auto_refresh_exhausted"] = True

                    await db["sessions"].replace_one({"_id": session["_id"]}, session, upsert=True)
                    await notify_season_started_for_session(db, session)
                    label = f"{session.get('event_place') or ''} ({session.get('date') or ''})".strip()
                    await mark_model_needs_retrain(db, session_label=label)
                    clear_cache("medium")
                    summary["updated"] += 1
                else:
                    await db["sessions"].update_one(
                        {"_id": session["_id"]},
                        {
                            "$set": {
                                "documents": session.get("documents") or [],
                                "last_checked": datetime.datetime.utcnow(),
                            }
                        },
                    )
            except Exception as e:
                logger.warning(f"Auto-refresh sesji {session.get('_id')} nie powiódł się: {e}")

        # Automatyczne dociąganie nowych PDF treningowych / serii próbnych (limit 25-50 sesji)
        try:
            from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager

            pdf_mgr = get_pdf_training_job_manager()
            if not pdf_mgr.is_running:
                cur_season = get_current_fis_season_code()
                date_cutoff = None if include_all_season_trainings else (now_pl.date() - datetime.timedelta(days=7)).isoformat()
                pending_q: Dict[str, Any] = {
                    "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
                    "trainings_processed": {"$ne": True},
                    "documents.type": {
                        "$regex": "Results.*Training|Training.*Results|Results.*Trial|Official.*Training",
                        "$options": "i",
                    },
                }
                if date_cutoff:
                    pending_q["date"] = {"$gte": date_cutoff}
                else:
                    pending_q["season"] = cur_season

                pending_trainings = await db["sessions"].count_documents(pending_q)
                if pending_trainings > 0:
                    res = await pdf_mgr.run_job(
                        db,
                        season=cur_season,
                        max_sessions=50 if include_all_season_trainings else 25,
                        date_from=date_cutoff,
                        persist_status_to_db=persist_worker_status,
                    )
                    summary["trainings_triggered"] = int(res.get("processed_sessions_in_batch") or 0)
                    if (res.get("saved_to_review") or 0) > 0:
                        await mark_model_needs_retrain(db, session_label="Nowe treningi / serie próbne (PDF)")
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
            for offset in (-2, -1, 0, 1, 2, 3)
        ]
        pending_sessions = await db["sessions"].find(
            {
                "date": {"$in": window_dates},
                "auto_refresh_exhausted": {"$ne": True},
                "results_data.results.0": {"$exists": False},
            },
            {"_id": 0, "date": 1, "time": 1, "session_type": 1, "title": 1},
        ).to_list(length=100)

        seven_days_ago = (now_pl.date() - datetime.timedelta(days=7)).isoformat()
        pending_trainings = await db["sessions"].count_documents(
            {
                "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
                "date": {"$gte": seven_days_ago},
                "trainings_processed": {"$ne": True},
                "documents.type": {
                    "$regex": "Results.*Training|Training.*Results|Results.*Trial|Official.*Training",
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
                session_interval_minutes=settings.SCHEDULER_SESSION_POLL_INTERVAL_MINUTES,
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
