"""
Zewnętrzny worker synchronizacji FantaSKI (HTML + PDF treningowe + opcjonalny auto-retrain NN).
Przeznaczony do uruchamiania z GitHub Actions (cron co 10 min) lub ręcznie z CLI:
  python -m app.scripts.run_sync_worker --check-only   # Lekki gate (<2s, tylko pymongo)
  python -m app.scripts.run_sync_worker --run          # Pełna synchronizacja i dotrenowanie ML
  python -m app.scripts.run_sync_worker --run --force  # Wymuszone uruchomienie poza oknem
"""

import argparse
import asyncio
import datetime
import logging
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.services.scrapers.schedule_window import (
    DEFAULT_IDLE_MAX_SLEEP_MINUTES,
    SCHEDULER_OFFICIAL_RECHECK_MINUTES,
    SCHEDULER_POST_WINDOW_HOURS,
    SCHEDULER_SESSION_POLL_INTERVAL_MINUTES,
    SCHEDULER_START_DELAY_MINUTES,
    SCHEDULER_TRAINING_LOOKBACK_HOURS,
    SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES,
    WARSAW_TZ,
    evaluate_schedule_window,
    parse_utc_datetime,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sync_worker")

_WORKER_SESSION_PROJECTION = {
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


def _write_github_output(key: str, value: str) -> None:
    gh_out = os.getenv("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def run_check_only(force: bool = False) -> bool:
    """
    Lekki tryb Gate dla GitHub Actions: używa wyłącznie pymongo i stdlib (bez PyTorch/FastAPI/PyMuPDF).
    Zwraca True, jeśli aktualnie trwa okno sesji, treningów (X-1), są nieprzetworzone PDF-y lub model wymaga retrainu.
    """
    if force or os.getenv("FORCE_SYNC", "").lower() in {"1", "true", "yes"}:
        logger.info("[Gate] Wymuszone uruchomienie (FORCE_SYNC / --force).")
        _write_github_output("should_run", "true")
        _write_github_output("reason", "forced")
        return True

    mongo_url = os.getenv("MONGO_URL", "").strip()
    db_name = os.getenv("MONGO_DB_NAME", "FIS_DATA_DB_PROD").strip()
    if not mongo_url:
        logger.error("[Gate] Brak zmiennej środowiskowej MONGO_URL.")
        _write_github_output("should_run", "false")
        return False

    from pymongo import MongoClient

    client = MongoClient(mongo_url, serverSelectionTimeoutMS=8000)
    try:
        db = client[db_name]
        now_pl = datetime.datetime.now(WARSAW_TZ)
        window_dates = [
            (now_pl.date() + datetime.timedelta(days=offset)).isoformat()
            for offset in (-2, -1, 0, 1, 2, 3)
        ]

        pending_sessions = list(
            db["sessions"]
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
            .limit(100)
        )

        pending_trainings = db["sessions"].count_documents(
            {
                "_id": {"$not": {"$regex": "_(TRAINING|TRIAL)$", "$options": "i"}},
                "date": {"$in": window_dates},
                "trainings_processed": {"$ne": True},
                "documents.type": {
                    "$regex": "Results.*Training|Training.*Results|Results.*Trial|Official.*Training",
                    "$options": "i",
                },
            }
        )

        auto_retrain = os.getenv("AUTO_RETRAIN_IN_WORKER", "true").lower() in {"1", "true", "yes"}
        needs_retrain = False
        if auto_retrain:
            retrain_doc = db["system_events"].find_one({"_id": "ml_retrain_state"}, {"needs_retrain": 1})
            needs_retrain = bool(retrain_doc and retrain_doc.get("needs_retrain"))

        esm_retry_due = False
        esm_doc = db["system_events"].find_one(
            {"_id": "esm_price_sync_state"},
            {"pending": 1, "next_retry_at": 1, "attempts": 1, "triggered_at": 1},
        )
        if esm_doc and esm_doc.get("pending") is True:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            next_retry = parse_utc_datetime(esm_doc.get("next_retry_at"))
            triggered_at = parse_utc_datetime(esm_doc.get("triggered_at"))
            attempts = int(esm_doc.get("attempts") or 0)
            within_window = triggered_at is None or now_utc <= (triggered_at + datetime.timedelta(hours=4))
            if attempts < 3 and within_window and (next_retry is None or now_utc >= next_retry):
                esm_retry_due = True

        decision = evaluate_schedule_window(
            now_pl=now_pl,
            pending_sessions=pending_sessions,
            pending_trainings_count=int(pending_trainings),
            start_delay_minutes=int(os.getenv("SCHEDULER_START_DELAY_MINUTES", str(SCHEDULER_START_DELAY_MINUTES))),
            session_interval_minutes=int(
                os.getenv("SCHEDULER_SESSION_POLL_INTERVAL_MINUTES", str(SCHEDULER_SESSION_POLL_INTERVAL_MINUTES))
            ),
            post_window_hours=int(os.getenv("SCHEDULER_POST_WINDOW_HOURS", str(SCHEDULER_POST_WINDOW_HOURS))),
            official_recheck_minutes=int(
                os.getenv("SCHEDULER_OFFICIAL_RECHECK_MINUTES", str(SCHEDULER_OFFICIAL_RECHECK_MINUTES))
            ),
            training_lookback_hours=int(
                os.getenv("SCHEDULER_TRAINING_LOOKBACK_HOURS", str(SCHEDULER_TRAINING_LOOKBACK_HOURS))
            ),
            training_interval_minutes=int(
                os.getenv("SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES", str(SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES))
            ),
            idle_max_sleep_minutes=int(os.getenv("SCHEDULER_IDLE_MAX_SLEEP_MINUTES", str(DEFAULT_IDLE_MAX_SLEEP_MINUTES))),
        )

        should_run = bool(decision["should_run_now"])
        reason = decision["mode"]

        # W oknie przedkonkursowym (dzień X-1, tryb 60m) przy cronie 10m przepuszczamy tylko slot :00..:09
        if should_run and reason == "training_day_60m" and now_pl.minute >= 10 and not needs_retrain and not esm_retry_due:
            should_run = False
            reason = "training_day_60m_throttled"

        if not should_run and esm_retry_due:
            should_run = True
            reason = "esm_price_retry"
        elif not should_run and needs_retrain:
            should_run = True
            reason = "needs_retrain"

        logger.info(
            f"[Gate] should_run={should_run} | tryb={reason} | {decision['reason']} "
            f"| pending_sessions={len(pending_sessions)} | pending_trainings={pending_trainings} "
            f"| needs_retrain={needs_retrain} | esm_retry_due={esm_retry_due}"
        )
        _write_github_output("should_run", "true" if should_run else "false")
        _write_github_output("reason", reason)
        return should_run
    finally:
        client.close()


async def run_worker_async(force: bool = False) -> int:
    """Wykonuje cykl synchronizacji HTML + PDF oraz (jeśli potrzebne) dotrenowuje model NN w MongoDB."""
    from motor.motor_asyncio import AsyncIOMotorClient
    from app.config import settings
    from app.services.prediction.hyperparams_service import load_active_hyperparams_from_db
    from app.services.prediction.ml_storage import save_nn_artifacts_to_db
    from app.services.prediction.neural_network import get_prediction_manager
    from app.services.prediction.retrain_state import clear_model_needs_retrain, get_model_retrain_state
    from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager
    from app.services.dictionaries.country_loader import load_countries_dict
    from app.services.scrapers.session_auto_refresher import (
        ESM_PRICE_SYNC_STATE_ID,
        _fetch_schedule_snapshot,
        run_auto_refresh_cycle,
        sync_esm_prices_with_retry,
    )
    from app.services.scrapers.worker_status_store import write_worker_training_status

    client = AsyncIOMotorClient(settings.MONGO_URL, serverSelectionTimeoutMS=10000)
    try:
        db = client[settings.MONGO_DB_NAME]
        now_pl = datetime.datetime.now(WARSAW_TZ)
        pdf_mgr = get_pdf_training_job_manager()

        is_forced = force or os.getenv("FORCE_SYNC", "").lower() in {"1", "true", "yes"}
        esm_doc = await db["system_events"].find_one(
            {"_id": ESM_PRICE_SYNC_STATE_ID},
            {"pending": 1, "next_retry_at": 1, "attempts": 1, "triggered_at": 1},
        )
        esm_retry_due = False
        if esm_doc and esm_doc.get("pending") is True:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            next_retry = parse_utc_datetime(esm_doc.get("next_retry_at"))
            triggered_at = parse_utc_datetime(esm_doc.get("triggered_at"))
            attempts = int(esm_doc.get("attempts") or 0)
            within_window = triggered_at is None or now_utc <= (triggered_at + datetime.timedelta(hours=4))
            if attempts < 3 and within_window and (next_retry is None or now_utc >= next_retry):
                esm_retry_due = True

        if not is_forced:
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
            retrain_state = await get_model_retrain_state(db)
            if not decision["should_run_now"] and not retrain_state.get("needs_retrain") and not esm_retry_due:
                logger.info(f"[Worker] Poza oknem sesji/treningów ({decision['mode']}): {decision['reason']}")
                return 0

        await write_worker_training_status(
            db,
            {
                **pdf_mgr.get_status(),
                "is_running": True,
                "percent_complete": 10.0,
                "current_item": "Synchronizacja wyników HTML i metadanych z FIS...",
                "last_message": "Worker GitHub Actions rozpoczął cykl synchronizacji.",
            },
            stage="html_sync",
        )

        logger.info(f"[Worker] Start synchronizacji w bazie: {settings.MONGO_DB_NAME} (forced={is_forced})")
        sync_summary = await run_auto_refresh_cycle(
            db,
            include_all_season_trainings=is_forced,
            persist_worker_status=True,
        )
        logger.info(f"[Worker] Zakończono sync: {sync_summary}")

        if esm_retry_due and not sync_summary.get("esm_triggered"):
            try:
                esm_retry_res = await sync_esm_prices_with_retry(
                    db,
                    countries_dict=load_countries_dict(),
                    is_new_trigger=False,
                )
                logger.info(f"[Worker] ESM retry wynik: {esm_retry_res}")
            except Exception as exc:
                logger.warning(f"[Worker] Nieoczekiwany błąd ESM retry: {exc}")

        auto_retrain = os.getenv("AUTO_RETRAIN_IN_WORKER", "true").lower() in {"1", "true", "yes"}
        retrain_state = await get_model_retrain_state(db)
        if auto_retrain and retrain_state.get("needs_retrain"):
            logger.info(
                f"[Worker] Wykryto needs_retrain=True ({retrain_state.get('last_new_session_label')}). "
                f"Rozpoczynam trening SkiJumpingNN..."
            )
            await write_worker_training_status(
                db,
                {
                    **pdf_mgr.get_status(),
                    "is_running": True,
                    "percent_complete": 90.0,
                    "current_item": "Dotrenowywanie modelu SkiJumpingNN...",
                    "last_message": "Trwa aktualizacja wag sieci neuronowej w MongoDB.",
                },
                stage="ml_retrain",
            )
            await load_active_hyperparams_from_db(db)
            sessions = await (
                db["sessions"]
                .find({"results_data.results": {"$exists": True, "$ne": []}}, _WORKER_SESSION_PROJECTION)
                .to_list(length=10000)
            )
            manager = get_prediction_manager()
            manager.mark_training_started()
            manager.train(sessions)
            saved = await save_nn_artifacts_to_db(db, manager)
            if saved:
                await clear_model_needs_retrain(db)
                logger.info("[Worker] Zapisano zaktualizowane wagi NN i ekstraktor cech do MongoDB.")
            else:
                logger.warning("[Worker] Nie udało się zapisać artefaktów ML do MongoDB.")
        else:
            logger.info("[Worker] Model NN aktualny (needs_retrain=False) — pomijam trening.")

        final_status = pdf_mgr.get_status()
        final_status["is_running"] = False
        final_status["percent_complete"] = 100.0
        final_status["current_item"] = None
        if not final_status.get("last_message"):
            final_status["last_message"] = (
                f"Zakończono cykl workera (sprawdzono HTML: {sync_summary.get('checked', 0)}, "
                f"zaktualizowano: {sync_summary.get('updated', 0)}, "
                f"sesje PDF: {sync_summary.get('trainings_triggered', 0)})."
            )
        await write_worker_training_status(db, final_status, stage="completed")
        return 0
    except Exception as exc:
        try:
            await write_worker_training_status(
                client[settings.MONGO_DB_NAME],
                {
                    **get_pdf_training_job_manager().get_status(),
                    "is_running": False,
                    "current_item": None,
                    "last_message": f"Błąd workera: {exc}",
                },
                stage="error",
            )
        except Exception:
            pass
        raise
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="FantaSKI External Sync & ML Worker")
    parser.add_argument("--check-only", action="store_true", help="Lekkie sprawdzenie okna sesji (pymongo)")
    parser.add_argument("--run", action="store_true", help="Wykonaj pełną synchronizację i ewentualny retrain")
    parser.add_argument("--force", action="store_true", help="Wymuś uruchomienie niezależnie od okna sesji")
    args = parser.parse_args()

    if args.check_only:
        run_check_only(force=args.force)
        return 0

    return asyncio.run(run_worker_async(force=args.force))


if __name__ == "__main__":
    raise SystemExit(main())
