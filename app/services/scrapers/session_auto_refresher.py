import asyncio
import datetime
import logging
import re
from typing import Any, Dict, Optional

from app.infrastructure.cache import clear_cache
from app.services.draft_service import get_current_fis_season_code, notify_season_started_for_session
from app.services.prediction.retrain_state import mark_model_needs_retrain
from app.services.scrapers.event_scraper import WARSAW_TZ, fetch_event_details
from app.services.scrapers.generate_results import process_single_race

logger = logging.getLogger(__name__)

AUTO_REFRESH_START_DELAY_MINUTES = 60
AUTO_REFRESH_MAX_WINDOW_HOURS = 3
AUTO_REFRESH_POLL_INTERVAL_SECONDS = 300


def evaluate_session_auto_refresh_state(
    session_doc: Dict[str, Any],
    now_pl: Optional[datetime.datetime] = None,
) -> str:
    """
    Określa stan sesji dla automatycznego odświeżania:
    - 'skip': sesja ma już wyniki albo wyczerpano okno automatycznego sprawdzania
    - 'wait': nie minęła jeszcze 1h od planowanego startu sesji
    - 'due': minęło >= 1h i <= 3h od startu sesji -> sprawdź wyniki na FIS
    - 'exhausted': minęło > 3h od startu bez wyników -> oznacz jako zakończoną dla automatu (dalej tylko admin ręcznie)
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
    summary = {"checked": 0, "updated": 0, "exhausted": 0, "trainings_triggered": 0}
    if db is None:
        return summary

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
                details = await asyncio.to_thread(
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

            scraped_race = await asyncio.to_thread(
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

    # Automatyczne dociąganie nowych PDF treningowych / serii próbnych (z ostatnich 2 dni)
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
                res = await pdf_mgr.run_job(db, season=get_current_fis_season_code())
                summary["trainings_triggered"] = int(res.get("processed_sessions_in_batch") or 0)
                if (res.get("saved_to_review") or 0) > 0:
                    await mark_model_needs_retrain(db, session_label="Nowe treningi / serie próbne (PDF)")
    except Exception as e:
        logger.warning(f"Auto-refresh treningów PDF nie powiódł się: {e}")

    return summary


async def session_auto_refresh_loop(app) -> None:
    """Pętla działająca w tle co 5 minut przez cały czas życia aplikacji."""
    await asyncio.sleep(20)
    while True:
        try:
            db = getattr(app, "database", None)
            if db is not None:
                await run_auto_refresh_cycle(db)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Błąd w pętli auto-odświeżania sesji: {e}")
        await asyncio.sleep(AUTO_REFRESH_POLL_INTERVAL_SECONDS)
