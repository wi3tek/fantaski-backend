import logging
import httpx
from app.config import settings
from app.services.scrapers.worker_status_store import mark_worker_queued

logger = logging.getLogger(__name__)


async def trigger_github_sync_worker(reason: str = "", db=None) -> bool:
    """
    Opcjonalnie uruchamia workflow GitHub Actions (7 GB RAM) przez workflow_dispatch,
    gdy Web API na Render Free (512 MB RAM) ma wyłączone parsowanie PDF w procesie.
    Zwraca True jeśli GitHub przyjął zlecenie (HTTP 204).
    """
    token = (settings.GITHUB_DISPATCH_TOKEN or "").strip()
    repo = (settings.GITHUB_REPO or "").strip()
    if not token or not repo:
        return False

    workflow_file = (settings.GITHUB_WORKFLOW_FILE or "sync-worker.yml").strip()
    ref = (settings.GITHUB_WORKFLOW_REF or "main").strip()
    url = f"https://api.github.com/repos/{repo}/actions/workflows/{workflow_file}/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    payload = {
        "ref": ref,
        "inputs": {"force_sync": "true"},
    }

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code in (200, 201, 204):
                logger.info(f"[GitHubDispatch] Uruchomiono workflow {workflow_file} ({reason}).")
                if db is not None:
                    await mark_worker_queued(db, reason=reason)
                return True
            logger.warning(f"[GitHubDispatch] Niepowodzenie ({resp.status_code}): {resp.text[:200]}")
            return False
    except Exception as e:
        logger.warning(f"[GitHubDispatch] Błąd połączenia z GitHub API: {e}")
        return False
