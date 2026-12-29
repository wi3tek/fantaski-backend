from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from app.controller.auth_controller import router as auth_router
from app.controller.athletes_controller import router as athletes_router
from app.controller.admin_controller import router as admin_router
from app.controller.stats_controller import router as stats_router
from app.controller.pdf_scraper_controller import router as pdf_router
from app.controller.hills_controller import router as hills_router
from app.controller.prediction_controller import router as prediction_router
from app.controller.esm_controller import router as esm_router
from app.controller.draft_controller import router as draft_router
from app.controller.fantasy_pk_controller import router as fantasy_pk_router
from app.controller.support_controller import router as support_router
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from fastapi import Request
from app.config import settings
from app.infrastructure.limiter import limiter
from app.services.dictionaries.country_loader import load_countries_dict
from contextlib import asynccontextmanager
from fastapi import FastAPI
import logging
import re
from motor.motor_asyncio import AsyncIOMotorClient


class _RedactTokenFilter(logging.Filter):
    """Maskuje ewentualne parametry ?token=... w logach dostępowych Uvicorn."""

    _PATTERN = re.compile(r"([?&](?:token|access_token|id_token)=)[^&\s\"']+", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            masked = self._PATTERN.sub(r"\1***", rendered)
            if masked != rendered:
                record.msg = masked
                record.args = ()
        except Exception:
            pass
        return True


logging.getLogger("uvicorn.access").addFilter(_RedactTokenFilter())
try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass

def load_dictionaries():
    """
    Ładuje zlokalizowane słowniki aplikacyjne (kraje, sesje, zawody, skocznie) do pamięci RAM.
    """
    dictionaries = {
        "countries": {},
        "sessions": {
            "COMPETITION": {"pl": "Konkurs", "eng": "Competition"},
            "QUA": {"pl": "Kwalifikacje", "eng": "Qualifications"},
            "TRAINING": {"pl": "Trening", "eng": "Training"},
            "TRIAL": {"pl": "Seria próbna", "eng": "Trial Round"}
        },
        "categories": {
            "WC": {"pl": "Puchar Świata", "eng": "World Cup"},
            "COC": {"pl": "Puchar Kontynentalny", "eng": "Continental Cup"},
            "FC": {"pl": "FIS Cup", "eng": "FIS Cup"},
            "GP": {"pl": "Letnie Grand Prix", "eng": "Grand Prix"},
            "OWG": {"pl": "Igrzyska Olimpijskie", "eng": "Olympic Winter Games"},
            "WSC": {"pl": "Mistrzostwa Świata", "eng": "World Ski Championships"},
            "SFWC": {"pl": "MŚ w Lotach", "eng": "Ski Flying World Championships"},
            "WJC": {"pl": "MŚ Juniorów", "eng": "World Junior Championships"}
        },
        "hill_type": {
            "LARGE": {"pl": "Duża", "eng": "Large"},
            "NORMAL": {"pl": "Normalna", "eng": "Normal"},
            "FLYING": {"pl": "Mamucia", "eng": "Flying"}
        }
    }

    # Ładowanie krajów z pliku CSV (lekki helper współdzielony z workerem)
    dictionaries["countries"] = load_countries_dict()
    if dictionaries["countries"]:
        print(f" Loaded {len(dictionaries['countries'])} countries with PL/ENG names from CSV.")

    return dictionaries

# ... funkcja lifespan i inicjalizacja app = FastAPI(lifespan=lifespan) bez zmian ...

# 2. Zarządzanie cyklem życia aplikacji (Lifespan) dla MongoDB
# --- FRAGMENT: Cykl życia aplikacji (Lifespan) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Potwierdzenie profilu środowiskowego w konsoli startowej
    env_name = settings.ENVIRONMENT.upper()
    env_badge = "🧪 TEST" if env_name in ["TEST", "TESTING"] else ("🚀 PROD" if env_name in ["PROD", "PRODUCTION"] else "🛠️ DEV")
    print("\n" + "=" * 65)
    print(f"🎿  FantaSKI Backend API  |  Aktywny profil: {env_badge}")
    print(f"🗄️   Baza danych MongoDB:   {settings.MONGO_DB_NAME}")
    print(f"🌐  Środowisko:            {settings.ENVIRONMENT}")
    print(f"🔐  Logowanie dev-login:   {'WŁĄCZONE (tylko dev/test)' if settings.ENABLE_DEV_LOGIN else 'WYŁĄCZONE (bezpieczne)'}")
    print("=" * 65 + "\n")

    from app.services.auth_service import INSECURE_DEFAULT_JWT_SECRET
    if settings.ENVIRONMENT == "production":
        if not settings.JWT_SECRET or settings.JWT_SECRET == INSECURE_DEFAULT_JWT_SECRET or len(settings.JWT_SECRET) < 32:
            raise RuntimeError("BŁĄD BEZPIECZEŃSTWA: Na produkcji ustaw silny JWT_SECRET (>= 32 znaki) w zmiennych środowiskowych!")

    # Uruchamiane przy starcie aplikacji (optymalizacja puli połączeń)
    app.mongodb_client = AsyncIOMotorClient(
        settings.MONGO_URL,
        maxPoolSize=25,
        minPoolSize=1,
        serverSelectionTimeoutMS=5000
    )
    app.database = app.mongodb_client[settings.MONGO_DB_NAME]
    print(f"Połączono z MongoDB! [Baza: {settings.MONGO_DB_NAME}]")

    try:
        from app.services.prediction.hyperparams_service import load_active_hyperparams_from_db
        await load_active_hyperparams_from_db(app.database)
    except Exception as e:
        print(f"Uwaga: Nie udało się załadować hiperparametrów predykcji z MongoDB: {e}")

    # Automatyczne zapewnienie kompletu indeksów produkcyjnych (users, draft, notifications, sessions, athletes, hills)
    try:
        from app.scripts.setup_indexes import ensure_all_indexes
        await ensure_all_indexes(app.database)
    except Exception as e:
        print(f"Błąd podczas tworzenia indeksów MongoDB: {e}")

    # Ładowanie modelu NN (wagi + stan ekstraktora gzip) oraz raportów backtest/auto-tuner z MongoDB
    try:
        from app.services.prediction.ml_storage import load_ml_artifacts_from_db
        await load_ml_artifacts_from_db(app.database)
    except Exception as e:
        print(f"Uwaga: Nie udało się załadować artefaktów ML z MongoDB: {e}")

    app.state.dicts = load_dictionaries()

    # NOWOŚĆ: Agregacja w MongoDB do zbudowania hill_dictionary
    try:
        # $group zgrupujebnam unikalne kombinacje tych 4 pól z kolekcji sessions
        cursor = app.database["sessions"].aggregate([
            {
                "$group": {
                    "_id": {
                        "name": "$event_place",
                        "hill_country": "$event_country",
                        "hill_size": "$hillSize",
                        "hill_type": "$hillType"
                    }
                }
            }
        ])

        hills = []
        async for doc in cursor:
            h = doc["_id"]
            if h.get("name"):
                hills.append(h)

        # Sortowanie alfabetyczne po nazwie miejscowości
        hills.sort(key=lambda x: x["name"])
        app.state.dicts["hills"] = hills
        print(f"Załadowano {len(hills)} unikalnych konfiguracji skoczni z MongoDB do RAM.")

    except Exception as e:
        print(f"Błąd podczas budowania słownika skoczni z MongoDB: {e}")
        app.state.dicts["hills"] = []

    print("Wszystkie słowniki aplikacyjne zostały pomyślnie załadowane do RAM.")

    bootstrap_pricing_task = None
    if settings.ENVIRONMENT.lower() not in {"test", "testing"}:
        import asyncio
        from app.services.fantasy_pk.pricing_engine import ensure_engine_prices_bootstrapped

        async def _bootstrap_engine_prices_bg(db):
            try:
                res = await ensure_engine_prices_bootstrapped(db)
                if res.get("status") == "bootstrapped":
                    print(
                        f"[FantaSKI Pricing] Auto-bootstrap wycen ({res.get('seasons')}) "
                        f"zakończony dla cykli: {res.get('replayed_tiers')}"
                    )
            except Exception as pricing_exc:
                print(f"[FantaSKI Pricing] Błąd auto-bootstrapu wycen przy starcie: {pricing_exc}")

        bootstrap_pricing_task = asyncio.create_task(_bootstrap_engine_prices_bg(app.database))

    auto_refresh_task = None
    if settings.ENVIRONMENT.lower() not in {"test", "testing"} and settings.ENABLE_IN_PROCESS_SCHEDULER:
        import asyncio
        from app.services.scrapers.session_auto_refresher import session_auto_refresh_loop

        auto_refresh_task = asyncio.create_task(session_auto_refresh_loop(app))
        print("Uruchomiono dynamiczny scheduler odświeżania sesji i treningów (ENABLE_IN_PROCESS_SCHEDULER=True).")
    else:
        print("Scheduler in-process wyłączony (ENABLE_IN_PROCESS_SCHEDULER=False lub środowisko testowe).")

    yield  # Tu aplikacja działa i obsługuje żądania

    if bootstrap_pricing_task is not None and not bootstrap_pricing_task.done():
        bootstrap_pricing_task.cancel()
        try:
            await bootstrap_pricing_task
        except Exception:
            pass

    if auto_refresh_task is not None:
        auto_refresh_task.cancel()
        try:
            await auto_refresh_task
        except Exception:
            pass

    # Uruchamiane przy wyłączaniu aplikacji
    app.mongodb_client.close()
    print("Rozłączono z MongoDB.")

_is_prod = getattr(settings, "ENVIRONMENT", "development") == "production"
app = FastAPI(
    title="FantaSKI API",
    description="Backend API platformy FantaSKI — wyniki, analityka i predykcje skoków narciarskich",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if _is_prod else "/docs",
    redoc_url=None if _is_prod else "/redoc",
    openapi_url=None if _is_prod else "/openapi.json",
)

# Podpinamy limiter pod FastAPI
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS
cors_list = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
is_wildcard = "*" in cors_list or not cors_list

app.add_middleware(GZipMiddleware, minimum_size=1000)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if is_wildcard else cors_list,
    allow_credentials=not is_wildcard,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# Nagłówki bezpieczeństwa HTTP (Security Headers)
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
    if getattr(settings, "ENVIRONMENT", "development") == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response

# Healthcheck
@app.api_route("/health", methods=["GET", "HEAD"], tags=["Health"])
async def healthcheck():
    return {"status": "ok", "service": "FantaSKI API"}

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(athletes_router)
app.include_router(stats_router)
app.include_router(pdf_router, prefix="/api/v1")
app.include_router(hills_router)
app.include_router(prediction_router)
app.include_router(esm_router)
app.include_router(draft_router)
app.include_router(fantasy_pk_router)
app.include_router(support_router)

