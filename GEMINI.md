# Fantaski Backend Guidelines
- **Stack:** Python 3, FastAPI (0.115+), Uvicorn, Pydantic v2 (`pydantic-settings`), Motor & PyMongo (async MongoDB), PyJWT, Google Auth, SlowAPI, Cachetools.
- **Data / ML / Scraping:** `google-genai`, `torch` (CPU), `scikit-learn`, `numpy`, `pandas`, `pdfplumber`, `PyMuPDF` (`fitz`), `beautifulsoup4`, `httpx`.
- **Directory Map (`app/`):**
  - `controller/` (FastAPI routers) -> `services/` (`prediction/`, `scrapers/pdf/`, `stats/`, `weather/`, `dictionaries/`) -> `repository/` (MongoDB).
  - `model/` (Pydantic schemas), `infrastructure/` (DB, auth, external clients), `dictionaries/`, `model_weights/` (ML binaries), `scripts/`.

## Token & Execution Rules (STRICT)
- **Diffs only:** Output ONLY modified functions, classes, or blocks. NEVER rewrite entire unchanged files.
- **No filler:** Skip greetings, introductions, and summaries. Go straight to code.
- **Targeted reads:** Read ONLY files explicitly passed via `@file` or direct imports. Never scan the repo—use the directory map above.
- **Debugging:** Trace errors strictly along imports (`controller -> services -> repository`). Do not run repo-wide text searches.
- **Conventions:**
  - Use `async/await` for I/O (`motor`, `httpx`), but offload CPU-bound/blocking calls (`torch`, `scikit-learn`, `fitz`, `pdfplumber`) via `asyncio.to_thread()` so the event loop is never blocked.
  - Enforce strict Python type hints and Pydantic v2 idioms (`model_dump()`, `ConfigDict`).
- **No unrequested tests:** Do NOT write or update `pytest` tests unless explicitly asked.