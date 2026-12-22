import gc
import logging
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.infrastructure.cache import clear_cache
from app.services.prediction.retrain_state import mark_model_needs_retrain
from app.services.scrapers.pdf_training_scraper import get_pdf_training_job_manager
from app.services.scrapers.results_job_manager import get_results_job_manager

logger = logging.getLogger(__name__)


async def run_unified_session_sync(
    db: AsyncIOMotorDatabase,
    *,
    job_mode: str = "scrape",
    seasons: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    mode: str = "IND",
    only_missing: bool = True,
    season: Optional[str] = None,
    only_429: bool = False,
    include_trainings: bool = False,
    season_from: Optional[int] = None,
    season_to: Optional[int] = None,
    force_reprocess: bool = False,
    max_pdf_sessions: int = 2000,
    pdf_date_from: Optional[str] = None,
    direct_save: bool = False,
) -> Dict[str, Any]:
    """
    Zunifikowany pipeline synchronizacji sesji (HTML + PDF) w jednym spójnym cyklu:
    - Etap A: Wyniki HTML (COMPETITION, QUA) i metadane eventów (w tym świeże linki PDF).
    - Etap B: Załączniki PDF (TRAINING, TRIAL) dla zaktualizowanych/okresowych sesji.
    - Etap C: Jednorazowe czyszczenie cache ('medium', 'short') oraz gc.collect().
    """
    results_mgr = get_results_job_manager()
    pdf_mgr = get_pdf_training_job_manager()
    summary: Dict[str, Any] = {"html_done": False, "pdf_result": None}

    # --- ETAP A: HTML (Eventy i Sesje) ---
    if job_mode == "scrape" and seasons and categories:
        await results_mgr.run_results_scrape(
            db,
            seasons=seasons,
            categories=categories,
            mode=mode,
            only_missing=only_missing,
            direct_save=direct_save,
        )
        summary["html_done"] = True
        if (results_mgr.inserted + results_mgr.recovered_missing) > 0:
            await mark_model_needs_retrain(db, session_label="Nowe wyniki konkursów (HTML)")
    elif job_mode == "retry_missing":
        await results_mgr.run_retry_missing(
            db,
            season=season,
            only_429=only_429,
        )
        summary["html_done"] = True
        if results_mgr.recovered_missing > 0:
            await mark_model_needs_retrain(db, session_label="Uzupełnione wyniki konkursów (HTML)")

    # --- ETAP B: PDF (Treningi i Serie Próbne) ---
    from app.config import settings
    from app.services.scrapers.github_dispatch import trigger_github_sync_worker

    run_pdf = (job_mode == "pdf_only") or (include_trainings and not results_mgr.stop_requested)
    if run_pdf:
        if job_mode != "pdf_only" and not settings.ALLOW_IN_PROCESS_PDF_PARSING:
            await trigger_github_sync_worker("unified_sync_etap_b", db=db)
        else:
            target_season = season or (seasons[0] if seasons and len(seasons) == 1 else None)
            pdf_res = await pdf_mgr.run_job(
                db=db,
                season=target_season,
                season_from=season_from,
                season_to=season_to,
                categories=categories,
                force_reprocess=force_reprocess,
                max_sessions=max_pdf_sessions,
                date_from=pdf_date_from,
                direct_save=direct_save,
            )
            summary["pdf_result"] = pdf_res
            if (pdf_res.get("saved_to_review") or 0) > 0 or (pdf_res.get("saved_direct") or 0) > 0:
                await mark_model_needs_retrain(db, session_label="Nowe treningi / serie próbne (PDF)")

    # --- ETAP C: Czyszczenie i Cache ---
    clear_cache("medium")
    clear_cache("short")
    gc.collect()
    return summary
