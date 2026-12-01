import datetime
from typing import Any, Dict

STATE_DOC_ID = "ml_retrain_state"


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


async def mark_model_needs_retrain(db, session_label: str = "") -> None:
    """Oznacza model ML jako wymagający ponownego trenowania po pojawieniu się nowych wyników."""
    if db is None:
        return
    try:
        update_set: Dict[str, Any] = {
            "needs_retrain": True,
            "last_new_session_at": _now_iso(),
        }
        if session_label:
            update_set["last_new_session_label"] = str(session_label).strip()[:160]

        await db["system_events"].update_one(
            {"_id": STATE_DOC_ID},
            {
                "$set": update_set,
                "$inc": {"new_sessions_since_train": 1},
            },
            upsert=True,
        )
    except Exception:
        pass


async def clear_model_needs_retrain(db) -> None:
    """Resetuje flagę potrzeby dotrenowania po zakończonym treningu modelu NN."""
    if db is None:
        return
    try:
        await db["system_events"].update_one(
            {"_id": STATE_DOC_ID},
            {
                "$set": {
                    "needs_retrain": False,
                    "new_sessions_since_train": 0,
                    "last_retrained_at": _now_iso(),
                }
            },
            upsert=True,
        )
    except Exception:
        pass


async def get_model_retrain_state(db) -> Dict[str, Any]:
    """Zwraca informację, czy od ostatniego treningu pojawiły się nowe sesje z wynikami."""
    if db is None:
        return {"needs_retrain": False, "new_sessions_since_train": 0, "last_new_session_label": ""}
    try:
        doc = await db["system_events"].find_one({"_id": STATE_DOC_ID})
        if not doc:
            return {"needs_retrain": False, "new_sessions_since_train": 0, "last_new_session_label": ""}
        return {
            "needs_retrain": bool(doc.get("needs_retrain", False)),
            "new_sessions_since_train": int(doc.get("new_sessions_since_train") or 0),
            "last_new_session_label": str(doc.get("last_new_session_label") or ""),
            "last_new_session_at": doc.get("last_new_session_at"),
        }
    except Exception:
        return {"needs_retrain": False, "new_sessions_since_train": 0, "last_new_session_label": ""}
