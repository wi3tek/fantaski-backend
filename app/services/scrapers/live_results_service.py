import datetime
from typing import Any, Dict, Optional

from app.services.scrapers.event_scraper import WARSAW_TZ


async def get_live_results_snapshot(
    db,
    live_url: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Moduł przygotowany pod wyniki LIVE z dedykowanego endpointu FIS.
    Po dostarczeniu docelowego URL oraz reguł korelacji zostanie tu podpięty parser live.
    """
    now_pl = datetime.datetime.now(WARSAW_TZ).isoformat()
    if not live_url:
        return {
            "configured": False,
            "status": "AWAITING_LIVE_URL",
            "live_url": None,
            "session_id": session_id,
            "updated_at": now_pl,
            "entries": [],
        }

    return {
        "configured": True,
        "status": "READY",
        "live_url": live_url,
        "session_id": session_id,
        "updated_at": now_pl,
        "entries": [],
    }
