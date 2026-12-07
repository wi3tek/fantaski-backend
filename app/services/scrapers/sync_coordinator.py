import asyncio
import functools
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional, TypeVar

from fastapi import HTTPException

T = TypeVar("T")

# Dedykowane, ograniczone pule wątków (zamiast nieograniczonego domyślnego executora asyncio.to_thread)
SCRAPER_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="scraper-io")
ML_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ml-cpu")


async def run_in_scraper_executor(func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Wykonuje synchroniczne I/O lub parsowanie PDF w dedykowanej puli SCRAPER_EXECUTOR."""
    loop = asyncio.get_running_loop()
    call = functools.partial(func, *args, **kwargs) if (args or kwargs) else func
    return await loop.run_in_executor(SCRAPER_EXECUTOR, call)


async def run_in_ml_executor(func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Wykonuje ciężkie obliczenia ML (PyTorch / scikit-learn) w dedykowanej puli ML_EXECUTOR."""
    loop = asyncio.get_running_loop()
    call = functools.partial(func, *args, **kwargs) if (args or kwargs) else func
    return await loop.run_in_executor(ML_EXECUTOR, call)


class SyncLockManager:
    """
    Globalny koordynator współbieżności dla zadań scrapingu/synchronizacji oraz ciężkich zadań ML.
    Zapobiega nakładaniu się ręcznych zadań admina, auto-schedulera i równoległych treningów PyTorch.
    """

    def __init__(self) -> None:
        self._sync_lock = asyncio.Lock()
        self.active_job_name: Optional[str] = None
        self.started_at: Optional[float] = None
        self.stop_requested: bool = False

        self._ml_lock = asyncio.Lock()
        self.active_ml_job: Optional[str] = None
        self.ml_started_at: Optional[float] = None

    @property
    def is_locked(self) -> bool:
        return self._sync_lock.locked()

    @property
    def is_ml_locked(self) -> bool:
        return self._ml_lock.locked()

    async def try_acquire(self, job_name: str) -> bool:
        """Nieblokująca próba przejęcia globalnego locka synchronizacji."""
        if self._sync_lock.locked():
            return False
        await self._sync_lock.acquire()
        self.active_job_name = job_name
        self.started_at = time.time()
        self.stop_requested = False
        return True

    async def acquire_or_raise_409(self, job_name: str) -> None:
        """Przejmuje globalny lock synchronizacji lub rzuca HTTP 409 Conflict."""
        acquired = await self.try_acquire(job_name)
        if not acquired:
            current = self.active_job_name or "inne zadanie"
            raise HTTPException(
                status_code=409,
                detail=f"Trwa inne zadanie synchronizacji: {current}. Poczekaj na jego zakończenie przed uruchomieniem kolejnego.",
            )

    def release(self) -> None:
        """Zwalnia globalny lock synchronizacji."""
        self.active_job_name = None
        self.started_at = None
        self.stop_requested = False
        if self._sync_lock.locked():
            self._sync_lock.release()

    def request_stop(self) -> None:
        if self._sync_lock.locked():
            self.stop_requested = True

    async def try_acquire_ml(self, job_name: str) -> bool:
        """Nieblokująca próba przejęcia globalnego locka ML."""
        if self._ml_lock.locked():
            return False
        await self._ml_lock.acquire()
        self.active_ml_job = job_name
        self.ml_started_at = time.time()
        return True

    async def acquire_ml_or_raise_409(self, job_name: str) -> None:
        """Przejmuje globalny lock ML lub rzuca HTTP 409 Conflict."""
        acquired = await self.try_acquire_ml(job_name)
        if not acquired:
            current = self.active_ml_job or "inne zadanie ML"
            raise HTTPException(
                status_code=409,
                detail=f"Trwa inne zadanie ML: {current}. Poczekaj na jego zakończenie.",
            )

    def release_ml(self) -> None:
        """Zwalnia globalny lock ML."""
        self.active_ml_job = None
        self.ml_started_at = None
        if self._ml_lock.locked():
            self._ml_lock.release()

    def get_status(self) -> Dict[str, Any]:
        return {
            "is_locked": self.is_locked,
            "active_job_name": self.active_job_name,
            "started_at": self.started_at,
            "stop_requested": self.stop_requested,
            "is_ml_locked": self.is_ml_locked,
            "active_ml_job": self.active_ml_job,
            "ml_started_at": self.ml_started_at,
        }


_sync_coordinator = SyncLockManager()


def get_sync_coordinator() -> SyncLockManager:
    return _sync_coordinator
