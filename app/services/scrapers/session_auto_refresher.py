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
from app.services.scrapers.sync_coordinator import get_sync_coordinator, run_in_scraper_executor

logger = logging.getLogger(__name__)

AUTO_REFRESH_START_DELAY_MINUTES = 45
AUTO_REFRESH_MAX_WINDOW_HOURS = 20
STARTUP_GRACE_SECONDS = 120


def _parse_session_start_dt(session_doc: Dict[str, Any]) -> Optional[datetime.datetime]:
    date_str = str(session_doc.get("date") or "").strip()[:10]
    if not date_str:
        return None
    try:
        s_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        return None

    hh, mm = 12, 0
    time_str = str(session_doc.get("time") or "").strip()
    m = re.match(r"^(\d{1,2}):(\d{2})", time_str)
    if m:
        parsed_h, parsed_m = int(m.group(1)), int(m.group(2))
        if 0 <= parsed_h <= 23 and 0 <= parsed_m <= 59:
            hh, mm = parsed_h, parsed_m
    return datetime.datetime.combine(s_date, datetime.time(hh, mm), tzinfo=WARSAW_TZ)


def _is_in_night_break(now_pl: datetime.datetime) -> bool:
    night_start = settings.SCHEDULER_NIGHT_START_HOUR
    night_end = settings.SCHEDULER_NIGHT_END_HOUR
    h = now_pl.hour
    if night_start > night_end:
        return h >= night_start or h < night_end
    return night_start <= h < night_end


def compute_next_scheduler_delay_seconds(
    now_pl: datetime.datetime,
    active_sessions_today: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[int, str]:
    """
    Oblicza dynamiczny czas snu (w sekundach) do kolejnego uruchomienia schedulera w strefie Europe/Warsaw:
    - Przerwa nocna (domyślnie 23:00-07:00): 0 wywołań, sen do 07:00.
    - Okno konkursowe (domyślnie 14:00-20:00): co 30 min (wyrównane do :00/:30),
      lub co 15 min jeśli w bazie na dziś jest aktywna sesja w oknie [start+30m, start+150m] bez wyników.
    - Poza oknem konkursowym w dzień (07:00-14:00 oraz 20:00-23:00): co 3h (10800s), wyrównane do slotów dziennych.
    """
    night_start = settings.SCHEDULER_NIGHT_START_HOUR
    night_end = settings.SCHEDULER_NIGHT_END_HOUR
    peak_start = settings.SCHEDULER_PEAK_START_HOUR
    peak_end = settings.SCHEDULER_PEAK_END_HOUR
    peak_interval = max(15, int(settings.SCHEDULER_PEAK_INTERVAL_MINUTES))
    offpeak_interval = max(30, int(settings.SCHEDULER_OFFPEAK_INTERVAL_MINUTES))

    # 1. Przerwa nocna
    if _is_in_night_break(now_pl):
        target_date = now_pl.date()
        if now_pl.hour >= night_start:
            target_date = target_date + datetime.timedelta(days=1)
        wake_dt = datetime.datetime.combine(target_date, datetime.time(night_end, 0), tzinfo=WARSAW_TZ)
        delay = max(60, int((wake_dt - now_pl).total_seconds()))
        return delay, "night_sleep"

    # 2. Sprawdzenie czy jesteśmy w oknie gęstszego sprawdzania wokół startu dzisiejszych zawodów
    dense_match = False
    for s in active_sessions_today or []:
        s_type = str(s.get("session_type") or "").upper()
        title_up = str(s.get("title") or "").upper()
        if s_type in {"TRAINING", "TRIAL"} or "TRAINING" in title_up or "TRIAL" in title_up:
            continue
        start_dt = _parse_session_start_dt(s)
        if start_dt is None:
            continue
        win_start = start_dt + datetime.timedelta(minutes=30)
        win_end = start_dt + datetime.timedelta(minutes=150)
        if win_start <= now_pl <= win_end:
            dense_match = True
            break

    # 3. Okno konkursowe (14:00 - 20:00)
    if peak_start <= now_pl.hour < peak_end:
        step_min = 15 if dense_match else peak_interval
        total_min = now_pl.hour * 60 + now_pl.minute
        next_slot_min = ((total_min // step_min) + 1) * step_min
        next_h, next_m = divmod(next_slot_min, 60)
        if next_h >= 24:
            next_dt = datetime.datetime.combine(now_pl.date() + datetime.timedelta(days=1), datetime.time(0, 0), tzinfo=WARSAW_TZ)
        else:
            next_dt = datetime.datetime.combine(now_pl.date(), datetime.time(next_h, next_m), tzinfo=WARSAW_TZ)
        delay = max(60, int((next_dt - now_pl).total_seconds()))
        return delay, ("peak_dense_15m" if dense_match else "peak_30m")

    # 4. Poza oknem konkursowym w dzień (07:00-14:00 oraz 20:00-23:00)
    if dense_match:
        # Nawet poza 14-20, jeśli właśnie trwa opóźniony/wczesny konkurs w oknie [start+30m, start+150m]
        step_min = 15
        total_min = now_pl.hour * 60 + now_pl.minute
        next_slot_min = ((total_min // step_min) + 1) * step_min
        next_h, next_m = divmod(next_slot_min, 60)
        next_dt = datetime.datetime.combine(now_pl.date(), datetime.time(min(next_h, 23), next_m if next_h < 24 else 0), tzinfo=WARSAW_TZ)
        return max(60, int((next_dt - now_pl).total_seconds())), "offpeak_dense_15m"

    next_dt = now_pl + datetime.timedelta(minutes=offpeak_interval)
    if now_pl.hour < peak_start:
        peak_dt = datetime.datetime.combine(now_pl.date(), datetime.time(peak_start, 0), tzinfo=WARSAW_TZ)
        if next_dt > peak_dt:
            next_dt = peak_dt
    elif now_pl.hour >= peak_end:
        night_dt = datetime.datetime.combine(now_pl.date(), datetime.time(night_start, 0), tzinfo=WARSAW_TZ)
        if next_dt > night_dt:
            next_dt = night_dt

    delay = max(60, int((next_dt - now_pl).total_seconds()))
    return delay, "offpeak_3h"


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


async def run_auto_refresh_cycle(db) -> Dict[str, int]:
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
        today_iso = now_pl.date().isoformat()
        yesterday_iso = (now_pl.date() - datetime.timedelta(days=1)).isoformat()

        candidates = await db["sessions"].find(
            {
                "date": {"$in": [today_iso, yesterday_iso]},
                "auto_refresh_exhausted": {"$ne": True},
                "results_data.results.0": {"$exists": False},
            }
        ).to_list(length=100)

        for session in candidates:
            if coordinator.stop_requested:
                break
            state = evaluate_session_auto_refresh_state(session, now_pl=now_pl)
            if state in ("skip", "wait"):
                continue
            if state == "exhausted":
                await db["sessions"].update_one(
                    {"_id": session["_id"]},
                    {"$set": {"auto_refresh_exhausted": True}},
                )
                summary["exhausted"] += 1
                continue

            summary["checked"] += 1
            event_id = str(session.get("event_id") or "").strip()
            season = str(session.get("season") or "").strip()
            category = str(session.get("category_code") or "WC").strip().upper()
            gender = str(session.get("gender") or "M").strip().upper()
            race_id = str(session.get("raceId") or "").strip()
            mode = "TEAM" if str(session.get("type") or "").upper() == "TEAM" else "IND"

            try:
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

        # Automatyczne dociąganie nowych PDF treningowych / serii próbnych (z ostatnich 2 dni, limit 25 sesji)
        try:
            from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager

            pdf_mgr = get_pdf_training_job_manager()
            if not pdf_mgr.is_running:
                two_days_ago = (now_pl.date() - datetime.timedelta(days=2)).isoformat()
                pending_trainings = await db["sessions"].count_documents(
                    {
                        "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
                        "date": {"$gte": two_days_ago},
                        "trainings_processed": {"$ne": True},
                        "documents.type": {
                            "$regex": "Results.*Training|Training.*Results|Results.*Trial|Official.*Training",
                            "$options": "i",
                        },
                    }
                )
                if pending_trainings > 0:
                    res = await pdf_mgr.run_job(
                        db,
                        season=get_current_fis_season_code(),
                        max_sessions=25,
                        date_from=two_days_ago,
                    )
                    summary["trainings_triggered"] = int(res.get("processed_sessions_in_batch") or 0)
                    if (res.get("saved_to_review") or 0) > 0:
                        await mark_model_needs_retrain(db, session_label="Nowe treningi / serie próbne (PDF)")
        except Exception as e:
            logger.warning(f"Auto-refresh treningów PDF nie powiódł się: {e}")

        return summary
    finally:
        coordinator.release()


async def _fetch_today_pending_sessions(db, today_iso: str) -> List[Dict[str, Any]]:
    if db is None:
        return []
    try:
        return await db["sessions"].find(
            {
                "date": today_iso,
                "results_data.results.0": {"$exists": False},
            },
            {"_id": 0, "date": 1, "time": 1, "session_type": 1, "title": 1},
        ).to_list(length=50)
    except Exception:
        return []


async def session_auto_refresh_loop(app) -> None:
    """Dynamiczna pętla schedulera działająca w oknach czasowych (Europe/Warsaw)."""
    await asyncio.sleep(STARTUP_GRACE_SECONDS)
    while True:
        try:
            db = getattr(app, "database", None)
            now_pl = datetime.datetime.now(WARSAW_TZ)

            if not _is_in_night_break(now_pl) and db is not None:
                await run_auto_refresh_cycle(db)

            now_after = datetime.datetime.now(WARSAW_TZ)
            active_today = await _fetch_today_pending_sessions(db, now_after.date().isoformat())
            delay_seconds, mode_label = compute_next_scheduler_delay_seconds(now_after, active_today)
            logger.info(f"[Scheduler] Następny cykl za {delay_seconds}s (tryb: {mode_label}).")
            await asyncio.sleep(delay_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Błąd w pętli auto-odświeżania sesji: {e}")
            await asyncio.sleep(900)
