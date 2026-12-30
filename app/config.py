import os
from pathlib import Path
from typing import List
import json
from pydantic_settings import BaseSettings

from app.services.scrapers.schedule_window import (
    DEFAULT_IDLE_MAX_SLEEP_MINUTES,
    SCHEDULER_OFFICIAL_RECHECK_MINUTES,
    SCHEDULER_POST_WINDOW_HOURS,
    SCHEDULER_SESSION_POLL_INTERVAL_MINUTES,
    SCHEDULER_START_DELAY_MINUTES,
    SCHEDULER_TRAINING_LOOKBACK_HOURS,
    SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES,
)

BASE_DIR = Path(__file__).resolve().parent.parent

APP_ENV = os.getenv("APP_ENV", os.getenv("ENVIRONMENT", "dev")).lower()
if APP_ENV == "test":
    env_file_path = str(BASE_DIR / ".env.test") if (BASE_DIR / ".env.test").exists() else str(BASE_DIR / ".env")
    default_db_name = "FIS_DATA_DB_TEST"
    default_env = "test"
elif APP_ENV in ["prod", "production"]:
    env_file_path = str(BASE_DIR / ".env.prod") if (BASE_DIR / ".env.prod").exists() else str(BASE_DIR / ".env")
    default_db_name = "FIS_DATA_DB_PROD"
    default_env = "production"
else:
    env_file_path = str(BASE_DIR / ".env.dev") if (BASE_DIR / ".env.dev").exists() else str(BASE_DIR / ".env")
    default_db_name = "FIS_DATA_DB_DEV"
    default_env = "development"

class Settings(BaseSettings):
    # MongoDB
    MONGO_URL: str = "mongodb://localhost:27017/"
    MONGO_DB_NAME: str = default_db_name

    # Authentication & Security
    JWT_SECRET: str = "change-me-to-a-very-long-random-secret-in-production-123456789"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    GOOGLE_CLIENT_ID: str = ""
    INITIAL_ADMIN_EMAIL: str = ""

    # External APIs (konfigurowane wyłącznie przez .env / zmienne środowiskowe)
    GEMINI_API_KEY: str = ""
    CONFIG_EMAIL: str = ""
    CONFIG_PASS: str = ""
    ESM_API_BASE: str = ""
    ESM_AUTH_URL: str = ""
    ESM_DATA_URL: str = ""
    ESM_DEFAULT_LEAGUE_ID: str = ""

    # AI Model
    AI_MODEL: str = "gemini-2.5-pro"
    MEDIA_STATS_AI_MODEL: str = "gemini-2.5-flash"
    MEDIA_STATS_FALLBACK_AI_MODEL: str = "gemini-2.5-flash-lite"

    # CORS & Web
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:4173,http://127.0.0.1:5173,http://127.0.0.1:4173"

    # Environment & Dev security
    ENVIRONMENT: str = default_env
    ENABLE_DEV_LOGIN: bool = default_env != "production"

    # In-process scheduler & dynamic session-window settings
    # (ustaw ENABLE_IN_PROCESS_SCHEDULER=false przy zewnętrznym workerze GitHub Actions)
    ENABLE_IN_PROCESS_SCHEDULER: bool = True
    # Synchronizacja indeksów MongoDB przy starcie API (w production domyślnie false — uruchamiane skryptem/deployem)
    RUN_INDEX_SYNC_ON_STARTUP: bool = default_env != "production"
    # Na produkcji (Render 512 MB RAM) ciężkie parsowanie PDF (PyMuPDF find_tables) powinno działać w workerze GitHub Actions
    ALLOW_IN_PROCESS_PDF_PARSING: bool = default_env != "production"
    # Auto-Season Calendar Sync (bezobsługowe przejście na kolejne sezony: 2028, 2029, ...)
    AUTO_CALENDAR_SYNC_ENABLED: bool = True
    AUTO_CALENDAR_SYNC_INTERVAL_HOURS: int = 24
    AUTO_CALENDAR_CATEGORIES: str = "WC,GP,OWG,WSC,SFWC"
    # Fantasy PK (BETA) — w pełni odizolowany moduł Pucharu Kontynentalnego (COC)
    FANTASY_PK_ENABLED: bool = False
    PK_SEASON_START_UTC: str = ""
    # Automatyczna synchronizacja cen ESM (retry po konkursie + fallback dzienny)
    ESM_PRICE_RETRY_MINUTES: int = 40
    ESM_PRICE_MAX_ATTEMPTS: int = 5
    ESM_PRICE_MAX_WINDOW_HOURS: int = 12
    ESM_PRICE_DAILY_SYNC_ENABLED: bool = True
    ESM_PRICE_DAILY_SYNC_INTERVAL_HOURS: int = 24
    SCHEDULER_START_DELAY_MINUTES: int = SCHEDULER_START_DELAY_MINUTES
    SCHEDULER_SESSION_POLL_INTERVAL_MINUTES: int = SCHEDULER_SESSION_POLL_INTERVAL_MINUTES
    SCHEDULER_POST_WINDOW_HOURS: int = SCHEDULER_POST_WINDOW_HOURS
    SCHEDULER_OFFICIAL_RECHECK_MINUTES: int = SCHEDULER_OFFICIAL_RECHECK_MINUTES
    SCHEDULER_TRAINING_LOOKBACK_HOURS: int = SCHEDULER_TRAINING_LOOKBACK_HOURS
    SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES: int = SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES
    SCHEDULER_IDLE_MAX_SLEEP_MINUTES: int = DEFAULT_IDLE_MAX_SLEEP_MINUTES

    # Opcjonalny trigger GitHub Actions workflow_dispatch z poziomu API
    GITHUB_DISPATCH_TOKEN: str = ""
    GITHUB_REPO: str = ""
    GITHUB_WORKFLOW_FILE: str = "sync-worker.yml"
    GITHUB_WORKFLOW_REF: str = "main"

    # Prywatne proxy wyników LIVE (URL-e wyłącznie przez .env / sekrety hostingu)
    LIVE_ENABLED: bool = False
    LIVE_PRIMARY_URL_TEMPLATE: str = ""
    LIVE_FALLBACK_URL_TEMPLATE: str = ""
    LIVE_FALLBACK_STATUS_URL_TEMPLATE: str = ""
    LIVE_CACHE_TTL_SECONDS: int = 3

    # Legacy basic auth users
    API_USERS_RAW: str = '{}'

    class Config:
        env_file = env_file_path
        env_file_encoding = "utf-8"
        extra = "ignore"

# Instancja ustawień, z której korzysta aplikacja
settings = Settings()

# Backwards compatibility aliases
GEMINI_API_KEY = settings.GEMINI_API_KEY
CONFIG_EMAIL = settings.CONFIG_EMAIL
CONFIG_PASS = settings.CONFIG_PASS
ESM_API_BASE = settings.ESM_API_BASE
ESM_AUTH_URL = settings.ESM_AUTH_URL
ESM_DATA_URL = settings.ESM_DATA_URL
ESM_DEFAULT_LEAGUE_ID = settings.ESM_DEFAULT_LEAGUE_ID
AI_MODEL = settings.AI_MODEL
INITIAL_ADMIN_EMAIL = settings.INITIAL_ADMIN_EMAIL

ESM_REQUIRED_ENV_KEYS = ("ESM_AUTH_URL", "ESM_DATA_URL", "CONFIG_EMAIL", "CONFIG_PASS")


def get_missing_esm_env_keys() -> List[str]:
    """Zwraca wyłącznie nazwy brakujących zmiennych środowiskowych ESM (nigdy wartości!)."""
    return [
        key
        for key in ESM_REQUIRED_ENV_KEYS
        if not str(globals().get(key, "") or "").strip()
    ]

try:
    API_USERS = json.loads(settings.API_USERS_RAW)
except Exception:
    API_USERS = {}

FIS_BASE_URL = "https://www.fis-ski.com/DB/"

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Punktacja Pucharu Świata - Indywidualna (miejsca 1-30)
COMPETITION_POINTS = {
    1: 100, 2: 80, 3: 60, 4: 50, 5: 45, 6: 40, 7: 36, 8: 32, 9: 29, 10: 26,
    11: 24, 12: 22, 13: 20, 14: 18, 15: 16, 16: 15, 17: 14, 18: 13, 19: 12, 20: 11,
    21: 10, 22: 9, 23: 8, 24: 7, 25: 6, 26: 5, 27: 4, 28: 3, 29: 2, 30: 1
}

# Punktacja Pucharu Świata - Drużynowa (miejsca 1-8)
TEAM_POINTS = {
    1: 400, 2: 350, 3: 300, 4: 250, 5: 200, 6: 150, 7: 100, 8: 50
}

# Punktacja Pucharu Świata - Duety / Super Team (miejsca 1-12)
SUPER_TEAM_POINTS = {
    1: 200, 2: 160, 3: 120, 4: 100, 5: 90, 6: 80, 7: 70, 8: 60, 9: 50, 10: 40, 11: 30, 12: 20
}

# --- FILTRY ---
EXCLUDED_TITLES_GLOBAL = [
    "Overall Standings"
]

TEAM_COMPETITION_PREFIXES = [
    "Super Team",
    "Team"
]
