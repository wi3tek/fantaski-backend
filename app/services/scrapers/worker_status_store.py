import datetime
import time
from typing import Any, Dict, Optional

WORKER_STATUS_DOC_ID = "external_worker_training_status"
STALE_RUNNING_SECONDS = 25 * 60  # 25 min (workflow timeout = 20 min)


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


async def write_worker_training_status(
    db,
    status_payload: Dict[str, Any],
    *,
    stage: str = "trainings_pdf",
    source: str = "github_actions",
) -> None:
    """Zapisuje bieżący postęp workera do MongoDB (system_events), aby Web API mogło zasilać pasek postępu UI."""
    if db is None:
        return
    try:
        doc = {
            "_id": WORKER_STATUS_DOC_ID,
            **status_payload,
            "stage": stage,
            "source": source,
            "updated_at": _now_iso(),
            "updated_at_ts": time.time(),
        }
        await db["system_events"].replace_one({"_id": WORKER_STATUS_DOC_ID}, doc, upsert=True)
    except Exception:
        pass


async def mark_worker_queued(db, reason: str = "") -> None:
    """Zapisuje stan początkowy zaraz po wysłaniu workflow_dispatch do GitHub Actions."""
    await write_worker_training_status(
        db,
        {
            "is_running": True,
            "stop_requested": False,
            "total_sessions": 0,
            "total_files": 0,
            "files_done": 0,
            "saved_to_review": 0,
            "unchanged_files": 0,
            "empty_files": 0,
            "failed_files": 0,
            "percent_complete": 2.0,
            "current_item": "Uruchamianie workera GitHub Actions (7 GB RAM)...",
            "last_message": f"Zlecono synchronizację w tle ({reason})." if reason else "Zlecono synchronizację w tle.",
            "elapsed_seconds": 0,
            "distinct_doc_types_in_batch": [],
            "errors": [],
            "last_result": None,
        },
        stage="queued",
        source="github_actions",
    )


async def request_worker_stop(db) -> None:
    """Ustawia flagę stop_requested w dokumencie statusu zewnętrznego workera."""
    if db is None:
        return
    try:
        await db["system_events"].update_one(
            {"_id": WORKER_STATUS_DOC_ID},
            {
                "$set": {
                    "stop_requested": True,
                    "last_message": "Wysłano sygnał zatrzymania do workera GitHub Actions...",
                    "updated_at": _now_iso(),
                    "updated_at_ts": time.time(),
                }
            },
        )
    except Exception:
        pass


async def is_worker_stop_requested(db) -> bool:
    """Sprawdza czy administrator zażądał zatrzymania workera przez API."""
    if db is None:
        return False
    try:
        doc = await db["system_events"].find_one({"_id": WORKER_STATUS_DOC_ID}, {"stop_requested": 1})
        return bool(doc and doc.get("stop_requested"))
    except Exception:
        return False


async def read_worker_training_status(db) -> Optional[Dict[str, Any]]:
    """Odczytuje status zewnętrznego workera z MongoDB (chroni przed zawieszonym is_running po awarii)."""
    if db is None:
        return None
    try:
        doc = await db["system_events"].find_one({"_id": WORKER_STATUS_DOC_ID})
        if not doc:
            return None
        doc.pop("_id", None)
        ts = float(doc.get("updated_at_ts") or 0.0)
        if doc.get("is_running") and ts > 0 and (time.time() - ts) > STALE_RUNNING_SECONDS:
            doc["is_running"] = False
            doc["last_message"] = "Worker przekroczył limit czasu lub został przerwany."
        return doc
    except Exception:
        return None
