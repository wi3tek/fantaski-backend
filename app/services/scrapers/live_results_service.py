import asyncio
import copy
import datetime
import hashlib
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import httpx
from bs4 import BeautifulSoup
from cachetools import TTLCache

from app.config import (
    COMPETITION_POINTS,
    DEFAULT_HEADERS,
    SUPER_TEAM_POINTS,
    TEAM_POINTS,
    settings,
)
from app.infrastructure.cache import register_cache_clear_hook
from app.services.competition_metadata import (
    detect_tournament_info,
    is_generic_tour_place as _is_generic_tour_place,
    is_missing_event_country as _is_missing_event_country,
    resolve_hill_from_db,
)
from app.services.hill_service import normalize_hill_type, normalize_place_name
from app.services.scrapers.event_scraper import parse_fis_datetime_to_warsaw
from app.services.scrapers.schedule_window import WARSAW_TZ, parse_session_start_dt, parse_utc_datetime

logger = logging.getLogger(__name__)

# Pamięć podręczna wyników LIVE (TTL z konfiguracji) i blokady single-flight per kategoria + codex
_LIVE_CACHE: TTLCache = TTLCache(maxsize=64, ttl=max(1, int(settings.LIVE_CACHE_TTL_SECONDS or 3)))
_LIVE_CACHE_TTL_CONFIGURED: int = max(1, int(settings.LIVE_CACHE_TTL_SECONDS or 3))
_LIVE_STATUS_CACHE: TTLCache = TTLCache(maxsize=8, ttl=15)
_R1_ENTRIES_CACHE: TTLCache = TTLCache(maxsize=64, ttl=6 * 3600)
_ATHLETE_BY_FIS_CACHE: TTLCache = TTLCache(maxsize=2, ttl=6 * 3600)
_FIS_SCHEDULE_CACHE: TTLCache = TTLCache(maxsize=64, ttl=600)
_FIS_LIVE_SERVERS_CACHE: TTLCache = TTLCache(maxsize=2, ttl=300)
_CODEX_LOCKS: Dict[Tuple[int, str], asyncio.Lock] = {}

_LIVE_SUPPORTED_CATEGORIES = ("WC", "COC")
_WC_EXCLUDED_CATEGORIES = ("COC", "FC")
_LIVE_STATE_PRIORITY = {"IDLE": 0, "STARTING_SOON": 1, "LIVE": 2}
_LIVE_PULSE_PRIORITY = {"none": 0, "soft": 1, "strong": 2}


_AUTO_FINALIZE_IN_FLIGHT: set = set()


def _clear_live_status_cache_hook(cache_tier: Optional[str] = None) -> None:
    if cache_tier is None or cache_tier in {"short", "medium"}:
        _LIVE_STATUS_CACHE.clear()
        _FIS_SCHEDULE_CACHE.clear()
        _get_live_cache().clear()


register_cache_clear_hook(_clear_live_status_cache_hook)

_PRIMARY_TIMEOUT = httpx.Timeout(connect=4.0, read=7.0, write=4.0, pool=4.0)
_FALLBACK_TIMEOUT = httpx.Timeout(connect=4.0, read=7.0, write=4.0, pool=4.0)
_FIS_SCHEDULE_TIMEOUT = httpx.Timeout(connect=2.5, read=4.5, write=2.5, pool=2.5)

LIVE_PRELIM_COLLECTION = "live_prelim_sessions"

_ACTIVE_SESSION_TYPES = {"QUA", "QUALIFICATION", "COMPETITION"}
_TRAINING_SESSION_TYPES = {"TRAINING", "TRIAL"}
_TRAINING_ROUND_CODES = {"t1", "t2", "t3", "t4", "tr", "trial"}
_ACTIVE_ROUND_CODES = {
    "t1", "t2", "t3", "t4", "tr", "trial",
    "q", "q1", "qua", "qualification",
    "r1", "r2", "r3", "r4", "1", "2", "3", "4",
}
_FINISHED_STATUS_TOKENS = (
    "official", "finished", "ended", "final", "complete", "cancelled", "canceled",
)
_COMPLETED_ONLY_TOKENS = (
    "official", "finished", "ended", "final", "complete",
)
_CANCELLED_STATUS_TOKENS = ("cancelled", "canceled")
_INTERMEDIATE_MESSAGE_TOKENS = (
    "round 1", "1st round", "first round", "pause", "break", "delay", "delayed", "interrupted",
)
_UNSCORED_FINAL_STATUSES = {"DSQ", "DNS", "DNF", "NPS", "SCR"}
_LIVE_TELEMETRY_KEYS = ("speed", "wind", "wind_comp", "gate", "gate_comp")
_LIVE_STATUS_TOKENS = (
    "live", "in progress", "running", "interrupted", "delay", "delayed", "break",
)
_STARTING_STATUS_TOKENS = (
    "start", "scheduled", "countdown", "waiting", "ready", "upcoming", "open",
)
_DISALLOWED_META_KEYS = {"url", "href", "link", "src", "endpoint", "source_url", "live_url"}

_SESSION_PROJECTION = {
    "_id": 1,
    "event_id": 1,
    "title": 1,
    "event_place": 1,
    "event_country": 1,
    "session_type": 1,
    "type": 1,
    "category_code": 1,
    "hillSize": 1,
    "hillType": 1,
    "season": 1,
    "date": 1,
    "time": 1,
    "training_date": 1,
    "training_time": 1,
    "training_codex": 1,
    "trial_date": 1,
    "trial_time": 1,
    "codex": 1,
    "raceId": 1,
    "gender": 1,
    "is_cancelled": 1,
    "live_finished_at": 1,
    "results_status": 1,
    "documents": 1,
    "trainings_processed": 1,
    "processed_training_urls": 1,
    "raceUrl": 1,
    "results_data.is_cancelled": 1,
    "results_data.results": {"$slice": 1},
}


# ==========================================
# POMOCNICZE: CACHE, BLOKADY, URL I KONWERSJE
# ==========================================
def _get_live_cache() -> TTLCache:
    global _LIVE_CACHE, _LIVE_CACHE_TTL_CONFIGURED
    desired_ttl = max(1, int(settings.LIVE_CACHE_TTL_SECONDS or 3))
    if desired_ttl != _LIVE_CACHE_TTL_CONFIGURED:
        _LIVE_CACHE = TTLCache(maxsize=64, ttl=desired_ttl)
        _LIVE_CACHE_TTL_CONFIGURED = desired_ttl
    return _LIVE_CACHE


def _normalize_live_category(category: Optional[str]) -> str:
    raw = str(category or "WC").strip().upper()
    if raw in {"COC", "PK", "CONTINENTAL"}:
        return "COC"
    return "WC"


def _matches_live_category(doc: Dict[str, Any], norm_category: str) -> bool:
    doc_cat = str(doc.get("category_code") or "").strip().upper()
    if norm_category == "COC":
        return doc_cat == "COC"
    return doc_cat not in _WC_EXCLUDED_CATEGORIES


def _snapshot_cache_key(category: str, codex: str) -> str:
    return f"snap:{_normalize_live_category(category)}:{codex}"


def _get_codex_lock(codex: str) -> asyncio.Lock:
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    key = (loop_id, codex)
    lock = _CODEX_LOCKS.get(key)
    if lock is None:
        # Ogranicz rozmiar słownika blokad
        if len(_CODEX_LOCKS) > 128:
            _CODEX_LOCKS.clear()
        lock = asyncio.Lock()
        _CODEX_LOCKS[key] = lock
    return lock


def _normalize_codex(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    digits = re.sub(r"\D", "", str(raw).strip())
    if not digits:
        return None
    try:
        codex_int = int(digits)
    except ValueError:
        return None
    if codex_int <= 0 or codex_int > 99999:
        return None
    return str(codex_int)


def _build_url(template: str, codex: str, sector_lower: str = "jp") -> Optional[str]:
    """Buduje wewnętrzny URL ze zmiennych środowiskowych (nigdy nie trafia do odpowiedzi API)."""
    tpl = str(template or "").strip()
    norm_codex = _normalize_codex(codex)
    if not tpl or not norm_codex:
        return None
    codex_int = int(norm_codex)
    try:
        built = tpl.format(
            codex=norm_codex,
            codex_pad4=f"{codex_int:04d}",
            sector_lower=sector_lower.lower(),
        )
    except (KeyError, ValueError, IndexError):
        logger.warning("Nieprawidłowy szablon URL LIVE (błędny placeholder).")
        return None
    if not built.startswith(("https://", "http://")):
        return None
    sep = "&" if "?" in built else "?"
    return f"{built}{sep}t={int(time.time() * 1000)}"


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return round(float(val), 2)
    text = str(val).strip().replace(",", ".")
    if not text or text in {"-", "--", "N/A", "n/a"}:
        return None
    # Obsłuż znak np. "+1.2" lub jednostki "132.5 m"
    m = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not m:
        return None
    try:
        return round(float(m.group(0)), 2)
    except ValueError:
        return None


def _to_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    text = str(val).strip()
    if not text or text in {"-", "--"}:
        return None
    m = re.match(r"^[=*#]*\s*(\d+)", text)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _first_of(obj: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in obj and obj[k] is not None and obj[k] != "":
            return obj[k]
    lower_map = {str(k).lower(): v for k, v in obj.items()}
    for k in keys:
        lk = k.lower()
        if lk in lower_map and lower_map[lk] is not None and lower_map[lk] != "":
            return lower_map[lk]
    return None


def _sanitize_for_output(value: Any) -> Any:
    """Usuwa ewentualne klucze z URL-ami źródłowymi z zagnieżdżonych struktur zewnętrznych."""
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in value.items():
            kl = str(k).lower()
            if kl in _DISALLOWED_META_KEYS or kl.endswith("_url") or kl.endswith("href"):
                continue
            if isinstance(v, str) and v.strip().startswith(("http://", "https://")):
                continue
            cleaned[k] = _sanitize_for_output(v)
        return cleaned
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, str) and item.strip().startswith(("http://", "https://")):
                continue
            out.append(_sanitize_for_output(item))
        return out
    return value


def _normalize_name_key(name: str) -> str:
    clean = re.sub(r"[^A-Z\s]", " ", str(name or "").upper())
    return re.sub(r"\s+", " ", clean).strip()


def _extract_fis_code(row: Dict[str, Any]) -> Optional[str]:
    raw = _first_of(row, "fiscode", "fis_code", "fisid", "fis_id", "competitorid")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text


def _is_session_cancelled(doc: Dict[str, Any]) -> bool:
    has_results = bool((doc.get("results_data") or {}).get("results"))
    if has_results:
        return False
    return bool(
        doc.get("is_cancelled") is True
        or (doc.get("results_data") or {}).get("is_cancelled") is True
    )


def _normalize_session_type(doc: Dict[str, Any]) -> str:
    return str(doc.get("session_type") or "").strip().upper()


def _is_competition_context(session_doc: Optional[Dict[str, Any]], round_code: Optional[str], raceinfo: Dict[str, Any]) -> bool:
    rc = str(round_code or "").strip().lower()
    if rc in {"t1", "t2", "t3", "t4", "tr", "trial", "q", "q1", "qua", "qualification"}:
        return False
    disc = str(raceinfo.get("discipline") or "").strip().lower()
    if "qualif" in disc or "training" in disc or "trial" in disc:
        return False
    if session_doc:
        stype = _normalize_session_type(session_doc)
        if stype == "COMPETITION":
            return True
        if stype in {"QUA", "QUALIFICATION", "TRAINING", "TRIAL"}:
            return False
    if rc in {"r1", "r2", "r3", "r4", "1", "2", "3", "4", "final", "official"}:
        return True
    return False


def _compute_competition_points(
    rank: Optional[int],
    is_competition: bool,
    is_team: bool,
    discipline: Optional[str],
) -> Optional[int]:
    if not is_competition:
        return None
    if rank is None or rank <= 0:
        return 0
    if is_team:
        disc_low = str(discipline or "").lower()
        if "super" in disc_low or "duet" in disc_low or "pair" in disc_low:
            return SUPER_TEAM_POINTS.get(rank, 0)
        return TEAM_POINTS.get(rank, 0)
    return COMPETITION_POINTS.get(rank, 0)


def _normalize_round_code(raw_status: Any, runno: Any = None) -> Optional[str]:
    candidate: Any = None
    if isinstance(raw_status, dict):
        candidate = _first_of(raw_status, "code", "round", "round_code", "state", "phase", "short")
    elif isinstance(raw_status, str):
        candidate = raw_status
    if not candidate and runno is not None:
        r_str = str(runno).strip()
        if r_str.isdigit():
            return f"r{r_str}"
        candidate = r_str
    if not candidate:
        return None
    text = str(candidate).strip().lower()
    if not text:
        return None
    if re.fullmatch(r"[tq]\d?|[r]\d|tr|final|official|unofficial|trial|qua|live", text):
        return text
    if "qualif" in text:
        return "q"
    if "trial" in text:
        return "tr"
    m_train = re.search(r"training\s*(\d)", text)
    if m_train:
        return f"t{m_train.group(1)}"
    m_round = re.search(r"round\s*(\d)", text)
    if m_round:
        return f"r{m_round.group(1)}"
    return text[:20]


def _extract_status_label(raw_status: Any, event: Dict[str, Any]) -> Optional[str]:
    if isinstance(raw_status, dict):
        lbl = _first_of(raw_status, "label", "text", "name", "description", "title", "status")
        if lbl:
            return str(lbl).strip()
    elif isinstance(raw_status, str) and raw_status.strip():
        return raw_status.strip()
    ev_st = _first_of(event, "status_label", "status")
    return str(ev_st).strip() if ev_st else None


# ==========================================
# CACHE ZAWODNIKÓW (fis_code -> athletes)
# ==========================================
async def _get_athletes_lookup(db) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    """Ładuje lekką mapę zawodników z db['athletes'] z cache TTL 6h (jak w pdf_training_scraper)."""
    cached = _ATHLETE_BY_FIS_CACHE.get("lookup")
    if cached is not None:
        return cached
    if db is None:
        return {}, {}

    by_fis: Dict[str, Dict[str, Any]] = {}
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        cursor = db["athletes"].find(
            {},
            {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1, "price": 1},
        ).batch_size(500)
        async for a in cursor:
            fc_raw = a.get("fis_code")
            full_name = str(a.get("full_name") or "").strip()
            country = str(a.get("country_code") or "").strip().upper()
            price_val = a.get("price")
            try:
                price_num = float(price_val) if price_val is not None and float(price_val) > 0 else None
            except (TypeError, ValueError):
                price_num = None
            info = {
                "fis_code": str(fc_raw).strip() if fc_raw is not None else None,
                "name": full_name,
                "country": country,
                "price": price_num,
            }
            if fc_raw is not None:
                fc_str = str(fc_raw).strip()
                if fc_str:
                    by_fis[fc_str] = info
                    if fc_str.isdigit():
                        by_fis[str(int(fc_str))] = info
            if full_name and country:
                by_name_country[(_normalize_name_key(full_name), country)] = info
    except Exception as exc:
        logger.warning("Nie udało się załadować cache zawodników dla LIVE: %s", type(exc).__name__)
        return {}, {}

    result = (by_fis, by_name_country)
    _ATHLETE_BY_FIS_CACHE["lookup"] = result
    return result


def _match_athlete(
    fis_code: Optional[str],
    name: str,
    country: str,
    by_fis: Dict[str, Dict[str, Any]],
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if fis_code:
        fc = str(fis_code).strip()
        if fc in by_fis:
            return by_fis[fc]
        if fc.isdigit() and str(int(fc)) in by_fis:
            return by_fis[str(int(fc))]
    if name and country:
        return by_name_country.get((_normalize_name_key(name), country.upper()))
    return None


# ==========================================
# DYNAMICZNY WYBÓR SESJI Z BAZY
# ==========================================
def _extract_summary_documents(doc: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    if not doc:
        return []
    raw_docs = doc.get("documents")
    if not isinstance(raw_docs, list):
        return []
    out: List[Dict[str, str]] = []
    for item in raw_docs[:8]:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or not url.startswith(("https://", "http://")):
            continue
        doc_type = str(item.get("type") or item.get("name") or "PDF").strip()
        out.append({"type": doc_type, "url": url})
    return out


def _compute_summary_is_tcs_ko(summary: Dict[str, Any], tournament_tag: Optional[str]) -> bool:
    if tournament_tag != "TCS":
        return False
    if str(summary.get("session_type") or "").strip().upper() != "COMPETITION":
        return False
    if str(summary.get("category_code") or "").strip().upper() != "WC":
        return False
    comp_type = str(summary.get("type") or "").strip().upper()
    if comp_type in {"TEAM", "MIXED", "MIXED_TEAM", "SUPER_TEAM"}:
        return False
    title_low = str(summary.get("title") or "").strip().lower()
    if any(tok in title_low for tok in ("team", "mixed", "duet", "drużyn")):
        return False
    return True


def _serialize_session_summary(
    doc: Optional[Dict[str, Any]],
    round_code: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not doc:
        return None
    raw_place = str(doc.get("event_place") or "").strip()
    raw_country = str(doc.get("event_country") or "").strip().upper()
    norm_place = (
        raw_place
        if _is_generic_tour_place(raw_place)
        else normalize_place_name(raw_place, raw_country)
    )
    raw_hs = doc.get("hillSize")
    try:
        hill_size = int(raw_hs) if raw_hs is not None and int(raw_hs) > 0 else None
    except (TypeError, ValueError):
        hill_size = None
    raw_ht = str(doc.get("hillType") or "").strip().upper()
    hill_type = normalize_hill_type(raw_ht, hill_size) if (raw_ht or hill_size) else ""
    raw_title = str(doc.get("title") or "").strip()
    comp_mode = str(doc.get("type") or "").strip().upper()
    if not comp_mode and raw_title:
        comp_mode = "TEAM" if "team" in raw_title.lower() else "IND"
    has_results = bool((doc.get("results_data") or {}).get("results"))
    raw_res_status = str(doc.get("results_status") or "").strip().upper()
    if not raw_res_status:
        raw_res_status = "OFFICIAL" if has_results else "PENDING"

    return {
        "id": str(doc.get("_id") or ""),
        "event_id": str(doc.get("event_id") or ""),
        "event_place": norm_place,
        "event_country": raw_country,
        "category_code": str(doc.get("category_code") or "").strip().upper(),
        "title": raw_title,
        "session_type": _normalize_session_type(doc),
        "type": comp_mode,
        "hill_size": hill_size,
        "hill_type": hill_type,
        "season": str(doc.get("season") or "").strip(),
        "date": str(doc.get("date") or "")[:10],
        "time": str(doc.get("time") or ""),
        "training_date": str(doc.get("training_date") or "")[:10] or None,
        "training_time": str(doc.get("training_time") or "").strip() or None,
        "training_codex": _normalize_codex(doc.get("training_codex")),
        "trial_date": str(doc.get("trial_date") or "")[:10] or None,
        "trial_time": str(doc.get("trial_time") or "").strip() or None,
        "codex": _normalize_codex(doc.get("codex")),
        "round_code": round_code,
        "has_results": has_results,
        "results_status": raw_res_status,
        "documents": _extract_summary_documents(doc),
        "race_url": str(doc.get("raceUrl") or "").strip() or None,
        "is_tcs_ko": False,
        "tournament_tag": None,
        "tournament_season": None,
    }


async def _resolve_session_display_summary(
    db,
    doc: Optional[Dict[str, Any]],
    round_code: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    summary = _serialize_session_summary(doc, round_code=round_code)
    if not summary:
        return summary
    if db is None:
        t_tag, t_season = detect_tournament_info(
            summary.get("event_place"),
            summary.get("date"),
            summary.get("category_code"),
            summary.get("season"),
        )
        summary["tournament_tag"] = t_tag
        summary["tournament_season"] = t_season
        summary["is_tcs_ko"] = _compute_summary_is_tcs_ko(summary, t_tag)
        return summary

    need_place = _is_generic_tour_place(summary.get("event_place") or "")
    need_country = _is_missing_event_country(summary.get("event_country"))
    need_cat = not summary.get("category_code")
    need_time = not str(summary.get("time") or "").strip()
    need_hill = not summary.get("hill_size") or not summary.get("hill_type")

    if need_place or need_country or need_cat or need_time or need_hill:
        # Spróbuj uzupełnić rzeczywistą nazwę miejscowości, flagę, godzinę i skocznię z sąsiednich sesji
        d_str = summary.get("date") or ""
        or_clauses = []
        if summary.get("event_id"):
            or_clauses.append({"event_id": summary["event_id"]})
        if d_str and len(d_str) == 10:
            try:
                d0 = datetime.date.fromisoformat(d_str)
                d_min = (d0 - datetime.timedelta(days=2)).isoformat()
                d_max = (d0 + datetime.timedelta(days=1)).isoformat()
                or_clauses.append({"date": {"$gte": d_min, "$lte": d_max}})
            except ValueError:
                pass

        if or_clauses:
            siblings = await db["sessions"].find(
                {"$or": or_clauses, "is_cancelled": {"$ne": True}},
                {
                    "event_id": 1,
                    "event_place": 1,
                    "event_country": 1,
                    "category_code": 1,
                    "hillSize": 1,
                    "hillType": 1,
                    "season": 1,
                    "date": 1,
                    "time": 1,
                    "session_type": 1,
                },
            ).to_list(length=30)

            target_cat = summary.get("category_code") or "WC"
            target_type = str(summary.get("session_type") or "").strip().upper()
            for sib in siblings:
                sib_place = str(sib.get("event_place") or "").strip()
                sib_country = str(sib.get("event_country") or "").strip().upper()
                sib_cat = str(sib.get("category_code") or "").strip().upper()
                sib_date = str(sib.get("date") or "")[:10]
                sib_time = str(sib.get("time") or "").strip()
                sib_type = _normalize_session_type(sib)
                if sib_cat and target_cat and sib_cat != target_cat:
                    continue
                if need_place and sib_place and not _is_generic_tour_place(sib_place):
                    summary["event_place"] = normalize_place_name(sib_place, sib_country)
                    need_place = False
                if need_country and not _is_missing_event_country(sib_country):
                    summary["event_country"] = sib_country
                    need_country = False
                if need_cat and sib_cat:
                    summary["category_code"] = sib_cat
                    need_cat = False
                if (
                    need_time
                    and sib_time
                    and d_str
                    and sib_date == d_str
                    and target_type
                    and sib_type == target_type
                ):
                    summary["time"] = sib_time
                    need_time = False
                if need_hill and sib.get("hillSize"):
                    try:
                        sib_hs = int(sib["hillSize"])
                        if sib_hs > 0:
                            summary["hill_size"] = sib_hs
                            summary["hill_type"] = normalize_hill_type(sib.get("hillType"), sib_hs)
                            need_hill = False
                    except (TypeError, ValueError):
                        pass
                if not summary.get("season") and sib.get("season"):
                    summary["season"] = str(sib["season"]).strip()
                if not (need_place or need_country or need_cat or need_time or need_hill):
                    break

    # Jeśli nadal brakuje dokładnego rozmiaru skoczni lub kraju (przy znanej miejscowości), sięgnij do `hills`
    if not _is_generic_tour_place(summary.get("event_place") or "") and (
        _is_missing_event_country(summary.get("event_country"))
        or not summary.get("hill_size")
        or not summary.get("hill_type")
    ):
        hill = await resolve_hill_from_db(
            db,
            summary.get("event_place"),
            preferred_size=summary.get("hill_size"),
            preferred_type=summary.get("hill_type") or None,
            title=summary.get("title"),
        )
        if hill:
            if _is_missing_event_country(summary.get("event_country")) and hill.get("country_code"):
                hc = str(hill["country_code"]).strip().upper()
                if not _is_missing_event_country(hc):
                    summary["event_country"] = hc
            if not summary.get("hill_size") and hill.get("size"):
                try:
                    summary["hill_size"] = int(hill["size"])
                except (TypeError, ValueError):
                    pass
            if (not summary.get("hill_type") or summary.get("hill_size")) and (hill.get("type") or summary.get("hill_size")):
                summary["hill_type"] = normalize_hill_type(hill.get("type"), summary.get("hill_size"))

    if _is_missing_event_country(summary.get("event_country")):
        summary["event_country"] = ""

    t_tag, t_season = detect_tournament_info(
        summary.get("event_place"),
        summary.get("date"),
        summary.get("category_code"),
        summary.get("season"),
    )
    summary["tournament_tag"] = t_tag
    summary["tournament_season"] = t_season
    summary["is_tcs_ko"] = _compute_summary_is_tcs_ko(summary, t_tag)

    return summary


def _extract_fis_schedule_info(
    html_text: str,
    *,
    session_type: Optional[str] = None,
    fallback_date: Optional[str] = None,
    target_gender: Optional[str] = "M",
) -> Dict[str, Any]:
    """
    Wyciąga z HTML strony FIS (`results.html` lub `event-details.html`) planowane godziny
    Oficjalnego Treningu (`training_time`), Serii Próbnej (`trial_time`) oraz głównej sesji
    (`main_time`), przeliczone na strefę `Europe/Warsaw`.
    """
    raw = str(html_text or "").strip()
    out: Dict[str, Any] = {}
    if not raw:
        return out

    soup = BeautifulSoup(raw, "html.parser")
    stype_up = str(session_type or "").strip().upper()
    gender_up = str(target_gender or "").strip().upper()

    # 1. Sprawdź wiersze `div.table-row` (układ `event-details.html` FIS)
    training_hits: List[Tuple[str, str, Optional[str]]] = []
    trial_hits: List[Tuple[str, str]] = []
    main_hits: List[Tuple[str, str]] = []

    _attachment_skip_tokens = (
        "start list",
        ".pdf",
        "media stats",
        "results training",
        "training results",
        "results trial",
        "trial results",
        "extended start list",
        "kb)",
        "mb)",
    )

    for row in soup.select("div.table-row, tr, li, div.g-row, div.program-row"):
        row_text = re.sub(r"\s+", " ", row.get_text(" ", strip=True))
        if not row_text or len(row_text) > 320:
            continue
        low = row_text.lower()

        g_el = row.select_one("div.gender__item")
        if g_el and gender_up in {"M", "W"}:
            row_gender = re.sub(r"\s+", "", g_el.get_text(strip=True)).upper()
            if row_gender in {"M", "W"} and row_gender != gender_up:
                continue

        date_div = row.find(attrs={"data-date": True}) or row.select_one(".timezone-date")
        time_div = row.find(attrs={"data-time": True}) or row.select_one(".timezone-time")
        is_attachment_row = (
            (not date_div and not time_div and bool(row.select_one("a[data-ga-download], .drop-btn__item")))
            or any(skip in low for skip in _attachment_skip_tokens)
        )
        if is_attachment_row and not (date_div or time_div):
            continue

        pl_date: Optional[str] = None
        pl_time: Optional[str] = None

        if time_div or date_div:
            d_raw, t_raw = parse_fis_datetime_to_warsaw(date_div, time_div)
            pl_date = str(d_raw or fallback_date or "")[:10] or None
            if t_raw and re.match(r"^\d{1,2}:\d{2}$", str(t_raw).strip()):
                hh_i, mm_i = map(int, str(t_raw).strip().split(":"))
                pl_time = f"{hh_i:02d}:{mm_i:02d}"

        if not pl_time:
            if is_attachment_row:
                continue
            m_time = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", row_text)
            if m_time:
                hh_i, mm_i = int(m_time.group(1)), int(m_time.group(2))
                pl_time = f"{hh_i:02d}:{mm_i:02d}"
                if not pl_date and fallback_date:
                    pl_date = str(fallback_date)[:10]

        if not pl_time:
            continue

        cat_el = row.select_one("a.g-lg-2, div.g-xs-12")
        cat_txt = re.sub(r"\s+", " ", cat_el.get_text(" ", strip=True)).upper() if cat_el else ""

        if "trial" in low or cat_txt in {"TRI", "TRL"}:
            if not is_attachment_row:
                trial_hits.append((pl_date or str(fallback_date or "")[:10], pl_time))
                continue

        if "training" in low or "official training" in low or re.search(r"\bo\.t\.", low) or cat_txt in {"TRA", "TRN"}:
            if not is_attachment_row:
                codex_el = row.select_one("[data-ga-codex]")
                tr_codex = _normalize_codex(codex_el.get("data-ga-codex")) if codex_el else None
                training_hits.append((pl_date or str(fallback_date or "")[:10], pl_time, tr_codex))
                continue

        is_qua_row = cat_txt == "QUA" or "qualification" in low
        is_comp_row = cat_txt in {"WC", "GP", "OWG", "WSC", "SFWC", "COC"} or (
            "competition" in low and "training" not in low and "trial" not in low and "qualification" not in low
        )
        if stype_up in {"QUA", "QUALIFICATION"} and is_qua_row:
            if not fallback_date or not pl_date or pl_date == str(fallback_date)[:10]:
                main_hits.append((pl_date or str(fallback_date or "")[:10], pl_time))
        elif stype_up == "COMPETITION" and is_comp_row:
            if not fallback_date or not pl_date or pl_date == str(fallback_date)[:10]:
                main_hits.append((pl_date or str(fallback_date or "")[:10], pl_time))

    fb_date_str = str(fallback_date or "")[:10]
    if main_hits:
        main_hits.sort(key=lambda item: (item[0], item[1]))
        out["main_date"] = main_hits[0][0]
        out["main_time"] = main_hits[0][1]
    if training_hits:
        same_day_tr = [h for h in training_hits if fb_date_str and h[0] == fb_date_str]
        chosen_tr = sorted(same_day_tr or training_hits, key=lambda item: (item[0], item[1]))[0]
        out["training_date"] = chosen_tr[0]
        out["training_time"] = chosen_tr[1]
        if chosen_tr[2]:
            out["training_codex"] = chosen_tr[2]
    if trial_hits:
        same_day_tri = [h for h in trial_hits if fb_date_str and h[0] == fb_date_str]
        chosen_tri = sorted(same_day_tri or trial_hits, key=lambda item: (item[0], item[1]))[0]
        out["trial_date"] = chosen_tri[0]
        out["trial_time"] = chosen_tri[1]

    return out


def _extract_trial_time_from_fis_html(
    html_text: str,
    fallback_date: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Wyciąga planowaną godzinę Serii Próbnej (Trial Round) ze strony harmonogramu FIS (czas Europe/Warsaw)."""
    info = _extract_fis_schedule_info(html_text, session_type="COMPETITION", fallback_date=fallback_date)
    if info.get("trial_time"):
        return {
            "trial_date": str(info.get("trial_date") or fallback_date or "")[:10],
            "trial_time": str(info["trial_time"]),
        }
    return None


async def _get_fis_event_schedule_info(
    race_url: Optional[str] = None,
    *,
    event_id: Optional[str] = None,
    season: Optional[str] = None,
    session_type: Optional[str] = None,
    fallback_date: Optional[str] = None,
    target_gender: str = "M",
) -> Dict[str, Any]:
    clean_url = str(race_url or "").strip()
    clean_ev = str(event_id or "").strip()
    clean_season = str(season or "").strip()
    stype_up = str(session_type or "").strip().upper()
    if not clean_ev and clean_url:
        m_ev = re.search(r"[?&]eventid=(\d+)", clean_url, re.IGNORECASE)
        if m_ev:
            clean_ev = m_ev.group(1)
    if not clean_season and clean_url:
        m_se = re.search(r"[?&]seasoncode=(\d+)", clean_url, re.IGNORECASE)
        if m_se:
            clean_season = m_se.group(1)
    if not clean_url and not clean_ev:
        return {}

    cache_key = f"{clean_url}|{clean_ev}|{clean_season}|{stype_up}|{fallback_date or ''}|{target_gender}"
    if cache_key in _FIS_SCHEDULE_CACHE:
        return dict(_FIS_SCHEDULE_CACHE[cache_key] or {})

    merged: Dict[str, Any] = {}
    urls_to_check: List[str] = []
    if clean_url.startswith(("https://", "http://")):
        urls_to_check.append(clean_url)
    if clean_ev:
        from app import config as app_config

        ev_url = f"{app_config.FIS_BASE_URL.rstrip('/')}/general/event-details.html?sectorcode=JP&eventid={clean_ev}"
        if clean_season:
            ev_url += f"&seasoncode={clean_season}"
        urls_to_check.append(ev_url)

    try:
        async with httpx.AsyncClient(headers=DEFAULT_HEADERS, follow_redirects=True) as client:
            for url_item in urls_to_check:
                resp = await client.get(url_item, timeout=_FIS_SCHEDULE_TIMEOUT)
                if resp.status_code != 200 or not resp.text:
                    continue
                parsed = _extract_fis_schedule_info(
                    resp.text,
                    session_type=stype_up,
                    fallback_date=fallback_date,
                    target_gender=target_gender,
                )
                for k, v in parsed.items():
                    if v and not merged.get(k):
                        merged[k] = v
                need_prelim = (
                    (stype_up in {"QUA", "QUALIFICATION"} and not merged.get("training_time"))
                    or (stype_up == "COMPETITION" and not merged.get("trial_time"))
                )
                if merged.get("main_time") and not need_prelim:
                    break
    except Exception as exc:
        logger.debug("FIS schedule lookup error: %s", type(exc).__name__)

    _FIS_SCHEDULE_CACHE[cache_key] = merged
    return dict(merged)


async def _get_fis_trial_schedule_info(
    race_url: Optional[str],
    fallback_date: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    info = await _get_fis_event_schedule_info(
        race_url,
        session_type="COMPETITION",
        fallback_date=fallback_date,
    )
    if info.get("trial_time"):
        return {
            "trial_date": str(info.get("trial_date") or fallback_date or "")[:10],
            "trial_time": str(info["trial_time"]),
        }
    return None


def _has_session_prelim_results_pdf(
    doc: Optional[Dict[str, Any]],
    prelim_type: str,
) -> bool:
    """Sprawdza, czy dokument sesji ma już załączony oficjalny PDF z wynikami treningu lub serii próbnej."""
    if not isinstance(doc, dict):
        return False
    pt_up = str(prelim_type or "").strip().upper()
    keyword = "trial" if pt_up == "TRIAL" else "training"
    for item in doc.get("documents") or []:
        if not isinstance(item, dict):
            continue
        if not str(item.get("url") or "").strip():
            continue
        dtype = str(item.get("type") or item.get("name") or "").strip().lower()
        if not dtype or "start list" in dtype:
            continue
        if keyword in dtype:
            return True
    return False


async def _enrich_summary_with_fis_schedule(
    summary: Optional[Dict[str, Any]],
    doc: Optional[Dict[str, Any]],
    db=None,
) -> Optional[Dict[str, Any]]:
    if not summary or not doc:
        return summary
    stype = str(summary.get("session_type") or "").strip().upper()
    if stype not in _ACTIVE_SESSION_TYPES:
        return summary

    is_qua_type = stype in {"QUA", "QUALIFICATION"}
    is_comp_type = stype == "COMPETITION"

    # Twarda blokada: jeśli sesja ma już załącznik PDF z wynikami treningu/próbnej, ta faza jest zakończona
    tr_done_by_doc = is_qua_type and _has_session_prelim_results_pdf(doc, "TRAINING")
    tri_done_by_doc = is_comp_type and _has_session_prelim_results_pdf(doc, "TRIAL")
    if tr_done_by_doc:
        summary["training_time"] = None
        summary["training_date"] = None
        summary["training_codex"] = None
    if tri_done_by_doc:
        summary["trial_time"] = None
        summary["trial_date"] = None

    need_main_time = not str(summary.get("time") or "").strip()
    need_training = is_qua_type and not tr_done_by_doc and not summary.get("training_time")
    need_trial = is_comp_type and not tri_done_by_doc and not summary.get("trial_time")
    check_existing_prelim_done = bool(
        (is_qua_type and not tr_done_by_doc and summary.get("training_time"))
        or (is_comp_type and not tri_done_by_doc and summary.get("trial_time"))
    )
    if not (need_main_time or need_training or need_trial or check_existing_prelim_done):
        return summary

    d_str = str(summary.get("date") or "")[:10]
    try:
        today_pl = datetime.datetime.now(WARSAW_TZ).date()
        if d_str and (datetime.date.fromisoformat(d_str) - today_pl).days > 4:
            return summary
    except ValueError:
        return summary

    race_url = str(doc.get("raceUrl") or summary.get("race_url") or "").strip() or None
    event_id = str(doc.get("event_id") or summary.get("event_id") or "").strip() or None
    season = str(doc.get("season") or summary.get("season") or "").strip() or None
    event_place = str(doc.get("event_place") or summary.get("event_place") or "").strip() or None
    doc_race_id = str(doc.get("raceId") or "").strip() or None

    # Fallback z bazy: sprawdź sesje TRAINING/TRIAL zarówno w `sessions` (PDF), jak i w `live_prelim_sessions` (LIVE)
    if db is not None and (need_training or need_trial or check_existing_prelim_done or (not event_id and not race_url)):
        try:
            sibling_or: List[Dict[str, Any]] = []
            if event_id:
                sibling_or.append({"event_id": event_id})
            if doc_race_id:
                sibling_or.append({"raceId": doc_race_id})
            if event_place and d_str:
                try:
                    base_d = datetime.date.fromisoformat(d_str)
                    sibling_or.append(
                        {
                            "event_place": event_place,
                            "date": {
                                "$gte": (base_d - datetime.timedelta(days=3)).isoformat(),
                                "$lte": (base_d + datetime.timedelta(days=3)).isoformat(),
                            },
                        }
                    )
                except ValueError:
                    pass
            if sibling_or:
                sib_proj = {
                    "event_id": 1,
                    "raceId": 1,
                    "raceUrl": 1,
                    "season": 1,
                    "category_code": 1,
                    "session_type": 1,
                    "date": 1,
                    "time": 1,
                    "gender": 1,
                    "title": 1,
                    "live_finished_at": 1,
                    "results_status": 1,
                    "results_source": 1,
                    "results_data.results": {"$slice": 1},
                }
                siblings = await db["sessions"].find({"$or": sibling_or}, sib_proj).to_list(length=40)
                try:
                    prelim_siblings = await db[LIVE_PRELIM_COLLECTION].find({"$or": sibling_or}, sib_proj).to_list(length=20)
                except Exception:
                    prelim_siblings = []

                target_gender = str(doc.get("gender") or "M").strip().upper()
                doc_cat = str(doc.get("category_code") or "").strip().upper()
                tr_times: List[Tuple[str, str]] = []
                tri_times: List[Tuple[str, str]] = []
                has_completed_tr_today = tr_done_by_doc
                has_completed_tri_today = tri_done_by_doc

                for sib in list(siblings or []) + list(prelim_siblings or []):
                    sib_cat = str(sib.get("category_code") or "").strip().upper()
                    if doc_cat and sib_cat and sib_cat != doc_cat:
                        continue
                    if not event_id and sib.get("event_id"):
                        event_id = str(sib["event_id"]).strip() or None
                    if not race_url and sib.get("raceUrl"):
                        race_url = str(sib["raceUrl"]).strip() or None
                    if not season and sib.get("season"):
                        season = str(sib["season"]).strip() or None

                    sib_gender = str(sib.get("gender") or "M").strip().upper()
                    if sib_gender in {"M", "W"} and target_gender in {"M", "W"} and sib_gender != target_gender:
                        continue
                    sib_date = str(sib.get("date") or "")[:10]
                    sib_type = _normalize_session_type(sib)
                    sib_race_id = str(sib.get("raceId") or "").strip()
                    sib_res = (sib.get("results_data") or {}).get("results")
                    sib_finished = (
                        bool(sib.get("live_finished_at"))
                        or str(sib.get("results_status") or "").strip().upper() in {"OFFICIAL", "PROVISIONAL"}
                        or (isinstance(sib_res, list) and len(sib_res) > 0)
                    )
                    same_target_day_or_race = bool(
                        (d_str and sib_date == d_str)
                        or (doc_race_id and sib_race_id and sib_race_id == doc_race_id)
                    )
                    if sib_finished:
                        if same_target_day_or_race:
                            if sib_type == "TRAINING":
                                has_completed_tr_today = True
                            elif sib_type == "TRIAL":
                                has_completed_tri_today = True
                        continue

                    sib_time = str(sib.get("time") or "").strip()
                    if not sib_time or not re.match(r"^\d{1,2}:\d{2}$", sib_time):
                        continue
                    if sib_type == "TRAINING":
                        tr_times.append((sib_date, sib_time))
                    elif sib_type == "TRIAL":
                        tri_times.append((sib_date, sib_time))

                if has_completed_tr_today:
                    summary["training_time"] = None
                    summary["training_date"] = None
                    summary["training_codex"] = None
                    need_training = False
                elif need_training and tr_times:
                    same_day_tr = [t for t in tr_times if d_str and t[0] == d_str]
                    chosen = sorted(same_day_tr or tr_times)[0]
                    summary["training_date"] = chosen[0] or d_str or None
                    summary["training_time"] = chosen[1]
                    need_training = False

                if has_completed_tri_today:
                    summary["trial_time"] = None
                    summary["trial_date"] = None
                    need_trial = False
                elif need_trial and tri_times:
                    same_day_tri = [t for t in tri_times if d_str and t[0] == d_str]
                    chosen = sorted(same_day_tri or tri_times)[0]
                    summary["trial_date"] = chosen[0] or d_str or None
                    summary["trial_time"] = chosen[1]
                    need_trial = False
        except Exception as exc:
            logger.debug("DB sibling schedule lookup error: %s", type(exc).__name__)

    now_pl = datetime.datetime.now(WARSAW_TZ)
    if summary.get("training_time"):
        tr_dt_existing = parse_session_start_dt({
            "date": str(summary.get("training_date") or d_str or "")[:10],
            "time": summary["training_time"],
        })
        if tr_dt_existing is not None and tr_dt_existing < now_pl - datetime.timedelta(minutes=15):
            summary["training_time"] = None
            summary["training_date"] = None
            summary["training_codex"] = None
    if summary.get("trial_time"):
        tri_dt_existing = parse_session_start_dt({
            "date": str(summary.get("trial_date") or d_str or "")[:10],
            "time": summary["trial_time"],
        })
        if tri_dt_existing is not None and tri_dt_existing < now_pl - datetime.timedelta(minutes=15):
            summary["trial_time"] = None
            summary["trial_date"] = None

    if not (need_main_time or need_training or need_trial):
        return summary

    sched = await _get_fis_event_schedule_info(
        race_url,
        event_id=event_id,
        season=season,
        session_type=stype,
        fallback_date=d_str or None,
        target_gender=str(doc.get("gender") or "M"),
    )
    if sched.get("main_time") and not str(summary.get("time") or "").strip():
        summary["time"] = sched["main_time"]
    if need_training and sched.get("training_time") and not summary.get("training_time"):
        tr_d = str(sched.get("training_date") or d_str or "")[:10]
        tr_dt = parse_session_start_dt({"date": tr_d, "time": sched["training_time"]})
        if tr_dt is None or tr_dt >= now_pl - datetime.timedelta(minutes=15):
            summary["training_time"] = sched["training_time"]
            summary["training_date"] = tr_d or None
    if need_trial and sched.get("trial_time") and not summary.get("trial_time"):
        tri_d = str(sched.get("trial_date") or d_str or "")[:10]
        tri_dt = parse_session_start_dt({"date": tri_d, "time": sched["trial_time"]})
        if tri_dt is None or tri_dt >= now_pl - datetime.timedelta(minutes=15):
            summary["trial_time"] = sched["trial_time"]
            summary["trial_date"] = tri_d or None
    return summary


async def find_active_or_next_live_session(
    db,
    session_id: Optional[str] = None,
    codex_override: Optional[str] = None,
    category: str = "WC",
) -> Dict[str, Any]:
    """
    Dynamicznie wybiera aktywną lub najbliższą sesję LIVE z bazy dla wskazanego cyklu ('WC' | 'COC'):
    - okno aktywne [start-60min, start+3h] w strefie Europe/Warsaw dla QUA / COMPETITION
    - okno miękkie [start-4h, start-60min) (soft_pre_session) lub dzień z TRAINING/TRIAL/QUA
    - next_session: najbliższa przyszła sesja QUA / COMPETITION na dziś lub najbliższe dni
    """
    norm_cat = _normalize_live_category(category)
    now_pl = datetime.datetime.now(WARSAW_TZ)
    today_pl = now_pl.date()
    date_from = (today_pl - datetime.timedelta(days=1)).isoformat()
    date_to = (today_pl + datetime.timedelta(days=10)).isoformat()

    active_session: Optional[Dict[str, Any]] = None
    next_session: Optional[Dict[str, Any]] = None
    selected_session: Optional[Dict[str, Any]] = None
    training_probe_session: Optional[Dict[str, Any]] = None
    soft_pre_session: Optional[Dict[str, Any]] = None
    window_state = "none"

    if db is not None:
        session_query: Dict[str, Any] = {"date": {"$gte": date_from, "$lte": date_to}}
        if norm_cat == "COC":
            session_query["category_code"] = "COC"
        else:
            session_query["category_code"] = {"$nin": list(_WC_EXCLUDED_CATEGORIES)}
        cursor = db["sessions"].find(
            session_query,
            _SESSION_PROJECTION,
        )
        candidates = await cursor.to_list(length=200)

        active_hits: List[Tuple[int, int, int, float, int, Dict[str, Any]]] = []
        future_hits: List[Tuple[datetime.datetime, Dict[str, Any]]] = []
        training_in_window: List[Tuple[float, Dict[str, Any]]] = []
        soft_pre_hits: List[Tuple[float, int, Dict[str, Any]]] = []
        has_soft_pre = False
        has_today_training_or_qua = False

        for doc in candidates:
            if _is_session_cancelled(doc):
                continue
            if not _matches_live_category(doc, norm_cat):
                continue
            stype = _normalize_session_type(doc)
            start_dt = parse_session_start_dt(doc)
            if start_dt is None:
                continue

            if start_dt.date() == today_pl and stype in (_TRAINING_SESSION_TYPES | {"QUA", "QUALIFICATION"}):
                has_today_training_or_qua = True

            if stype in _ACTIVE_SESSION_TYPES:
                win_start = start_dt - datetime.timedelta(minutes=60)
                win_end = start_dt + datetime.timedelta(hours=3)
                soft_hours = 10 if start_dt.date() == today_pl else 4
                soft_start = start_dt - datetime.timedelta(hours=soft_hours)

                is_finished_live = bool(doc.get("live_finished_at"))
                raw_res_status = str(doc.get("results_status") or "").strip().upper()
                has_saved_results = bool((doc.get("results_data") or {}).get("results"))
                is_done = is_finished_live or raw_res_status == "OFFICIAL" or has_saved_results

                if not is_done and win_start <= now_pl <= win_end:
                    dist_sec = abs((start_dt - now_pl).total_seconds())
                    is_generic = 1 if (
                        _is_generic_tour_place(doc.get("event_place") or "")
                        or _is_missing_event_country(doc.get("event_country"))
                    ) else 0
                    no_codex = 0 if _normalize_codex(doc.get("codex")) else 1
                    docs_list = doc.get("documents") if isinstance(doc.get("documents"), list) else []
                    no_docs = 0 if docs_list else 1
                    active_hits.append((0, is_generic, no_codex, round(dist_sec / 60.0), -len(docs_list) + no_docs, doc))
                elif not is_done and (soft_start <= now_pl < win_start or (start_dt.date() == today_pl and not str(doc.get("time") or "").strip())):
                    has_soft_pre = True
                    if _normalize_codex(doc.get("codex")):
                        is_generic = 1 if (
                            _is_generic_tour_place(doc.get("event_place") or "")
                            or _is_missing_event_country(doc.get("event_country"))
                        ) else 0
                        soft_pre_hits.append(((start_dt - now_pl).total_seconds(), is_generic, doc))
                elif not is_done and stype in {"QUA", "QUALIFICATION"} and doc.get("training_date") == today_pl.isoformat():
                    has_soft_pre = True
                    has_today_training_or_qua = True
                    if _normalize_codex(doc.get("training_codex") or doc.get("codex")):
                        soft_pre_hits.append((0.0, 0, doc))

                if start_dt > now_pl and not is_done:
                    future_hits.append((start_dt, doc))
            elif stype in _TRAINING_SESSION_TYPES:
                win_start = start_dt - datetime.timedelta(hours=4)
                win_end = start_dt + datetime.timedelta(hours=3)
                is_finished_live = bool(doc.get("live_finished_at"))
                raw_res_status = str(doc.get("results_status") or "").strip().upper()
                has_saved_results = bool((doc.get("results_data") or {}).get("results"))
                is_training_done = is_finished_live or raw_res_status == "OFFICIAL" or has_saved_results
                if not is_training_done and win_start <= now_pl <= win_end and _normalize_codex(doc.get("codex")):
                    training_in_window.append((abs((start_dt - now_pl).total_seconds()), doc))

        if active_hits:
            active_hits.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
            active_session = active_hits[0][5]
            window_state = "active"
        elif has_soft_pre:
            window_state = "soft_pre"
        elif has_today_training_or_qua:
            window_state = "training_day"

        if training_in_window:
            training_in_window.sort(key=lambda item: item[0])
            training_probe_session = training_in_window[0][1]

        if soft_pre_hits:
            soft_pre_hits.sort(key=lambda item: (item[0], item[1]))
            soft_pre_session = soft_pre_hits[0][2]

        if future_hits:
            future_hits.sort(
                key=lambda item: (
                    item[0],
                    1
                    if (
                        _is_generic_tour_place(item[1].get("event_place") or "")
                        or _is_missing_event_country(item[1].get("event_country"))
                    )
                    else 0,
                )
            )
            active_id = str(active_session.get("_id")) if active_session else None
            for _, cand in future_hits:
                if active_id is None or str(cand.get("_id")) != active_id:
                    next_session = cand
                    break

        if session_id:
            clean_sid = str(session_id).strip()
            if clean_sid:
                selected_session = await db["sessions"].find_one({"_id": clean_sid}, _SESSION_PROJECTION)
                if selected_session is None:
                    try:
                        selected_session = await db[LIVE_PRELIM_COLLECTION].find_one(
                            {"_id": clean_sid}, _SESSION_PROJECTION
                        )
                    except Exception:
                        selected_session = None

    norm_override = _normalize_codex(codex_override)
    if selected_session is None:
        selected_session = active_session

    if norm_override and selected_session is None and db is not None:
        codex_int = int(norm_override)
        codex_variants: List[Any] = [norm_override, f"{codex_int:04d}", codex_int]
        cat_filter = (
            {"category_code": "COC"}
            if norm_cat == "COC"
            else {"category_code": {"$nin": list(_WC_EXCLUDED_CATEGORIES)}}
        )
        selected_session = await db["sessions"].find_one(
            {"codex": {"$in": codex_variants}, **cat_filter},
            _SESSION_PROJECTION,
            sort=[("date", -1), ("time", -1)],
        )
        if selected_session is None:
            selected_session = await db["sessions"].find_one(
                {"codex": {"$in": codex_variants}},
                _SESSION_PROJECTION,
                sort=[("date", -1), ("time", -1)],
            )

    final_codex = norm_override or (_normalize_codex(selected_session.get("codex")) if selected_session else None)
    active_alternatives = [item[5] for item in active_hits] if "active_hits" in locals() and active_hits else []

    return {
        "category": norm_cat,
        "active_session": active_session,
        "active_alternatives": active_alternatives,
        "next_session": next_session,
        "selected_session": selected_session,
        "training_probe_session": training_probe_session,
        "soft_pre_session": soft_pre_session,
        "codex": final_codex,
        "window_state": window_state,
    }


# ==========================================
# PARSERY: PRIMARY JSON & FALLBACK XML/HTML
# ==========================================
def _extract_gate(val: Any) -> Optional[Any]:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return int(val) if float(val).is_integer() else val
    text = str(val).strip()
    if not text or text in {"-", "--"}:
        return None
    if text.isdigit():
        return int(text)
    return text[:12]


def _extract_judge_scores(obj: Dict[str, Any]) -> List[Optional[float]]:
    raw = _first_of(obj, "judge_scores", "judge_notes", "style_marks", "style_scores", "marks", "notes")
    if isinstance(raw, list):
        scores: List[Optional[float]] = []
        for item in raw[:5]:
            if isinstance(item, dict):
                scores.append(_to_float(_first_of(item, "score", "note", "mark", "points", "val")))
            else:
                scores.append(_to_float(item))
        if any(s is not None for s in scores):
            return scores
    out: List[Optional[float]] = []
    for i in range(1, 6):
        val = _to_float(_first_of(obj, f"judge{i}", f"j{i}", f"note{i}", f"mark{i}"))
        out.append(val)
    return out if any(s is not None for s in out) else []


def _normalize_jump_dict(j: Dict[str, Any], default_round: Any = 1) -> Dict[str, Any]:
    rnd = _first_of(j, "round", "runno", "run", "round_code", "series", "no")
    return {
        "round": rnd if rnd is not None else default_round,
        "distance": _to_float(_first_of(j, "distance", "dist", "length", "meters", "m")),
        "distance_points": _to_float(_first_of(j, "distance_points", "dist_pts", "dpts", "distpoints", "distance_pts")),
        "points": _to_float(_first_of(j, "points", "pts", "score", "note", "total")),
        "judge_points": _to_float(_first_of(j, "judge_points", "jud_pts", "jpts", "style_points", "style_pts")),
        "judge_scores": _extract_judge_scores(j),
        "rank": _to_int(_first_of(j, "rank", "pos", "position", "place", "rk")),
        "speed": _to_float(_first_of(j, "speed", "vspeed", "inrun_speed", "takeoff_speed")),
        "wind": _to_float(_first_of(j, "wind", "wind_avg", "wind_ms", "windspeed")),
        "wind_comp": _to_float(_first_of(j, "wind_comp", "windcomp", "wind_pts", "windpts", "wind_points")),
        "gate": _extract_gate(_first_of(j, "gate", "gate_no", "startgate", "start_gate")),
        "gate_comp": _to_float(_first_of(j, "gate_comp", "gatecomp", "gate_pts", "gatepts", "gate_points")),
    }


def _extract_jumps_from_row(row: Dict[str, Any], default_round: Any = 1) -> List[Dict[str, Any]]:
    raw_jumps = _first_of(row, "jumps", "rounds", "runs", "attempts")
    jumps: List[Dict[str, Any]] = []
    if isinstance(raw_jumps, list):
        for idx, item in enumerate(raw_jumps, start=1):
            if isinstance(item, dict):
                jumps.append(_normalize_jump_dict(item, default_round=idx))
        return jumps
    if isinstance(raw_jumps, dict):
        for k, item in raw_jumps.items():
            if isinstance(item, dict):
                jumps.append(_normalize_jump_dict(item, default_round=k))
        return jumps

    # Sprawdź pola numerowane np. dist1/pts1/speed1/wind1/gate1
    found_numbered = False
    for r_num in (1, 2, 3, 4):
        dist = _first_of(row, f"dist{r_num}", f"distance{r_num}", f"dist_{r_num}", f"distance_{r_num}")
        pts = _first_of(row, f"pts{r_num}", f"points{r_num}", f"pts_{r_num}", f"points_{r_num}")
        if dist is not None or pts is not None:
            found_numbered = True
            jumps.append({
                "round": r_num,
                "distance": _to_float(dist),
                "points": _to_float(pts),
                "rank": _to_int(_first_of(row, f"rank{r_num}", f"rank_{r_num}", f"pos{r_num}")),
                "speed": _to_float(_first_of(row, f"speed{r_num}", f"vspeed{r_num}", f"speed_{r_num}")),
                "wind": _to_float(_first_of(row, f"wind{r_num}", f"wind_{r_num}")),
                "wind_comp": _to_float(_first_of(row, f"windcomp{r_num}", f"wind_comp{r_num}", f"windpts{r_num}")),
                "gate": _extract_gate(_first_of(row, f"gate{r_num}", f"gate_{r_num}")),
                "gate_comp": _to_float(_first_of(row, f"gatecomp{r_num}", f"gate_comp{r_num}", f"gatepts{r_num}")),
            })
    if found_numbered:
        return jumps

    # Pojedynczy płaski rekord skoku
    has_flat_jump = any(
        _first_of(row, k) is not None
        for k in ("distance", "dist", "length", "speed", "vspeed", "wind", "wind_comp", "windcomp", "gate", "gate_comp", "gatecomp")
    )
    if has_flat_jump:
        jumps.append(_normalize_jump_dict(row, default_round=default_round))
    return jumps


def _normalize_jumper_ref(
    raw: Any,
    by_fis: Dict[str, Dict[str, Any]],
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]],
    startlist_by_bib: Dict[int, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not isinstance(raw, dict) or not raw:
        return None
    bib = _to_int(_first_of(raw, "bib", "bibno", "bib_no", "startno", "start_no"))
    sl_ref = startlist_by_bib.get(bib, {}) if bib is not None else {}
    fis_code = _extract_fis_code(raw) or _extract_fis_code(sl_ref)
    name = _extract_athlete_name(raw) or _extract_athlete_name(sl_ref)
    country = str(_first_of(raw, "nsa", "country", "country_code", "nation", "nat") or _first_of(sl_ref, "nsa", "country", "nation") or "").strip().upper()

    ath = _match_athlete(fis_code, name, country, by_fis, by_name_country)
    if ath:
        if not fis_code and ath.get("fis_code"):
            fis_code = ath["fis_code"]
        if ath.get("name"):
            name = ath["name"]
        if not country and ath.get("country"):
            country = ath["country"]

    if not name and bib is None and not fis_code:
        return None

    return _sanitize_for_output({
        "bib": bib,
        "fis_code": fis_code,
        "name": name,
        "country": country,
        "price": ath.get("price") if ath else None,
        "rank": _to_int(_first_of(raw, "rank", "pos", "position", "place", "rk")),
        "distance": _to_float(_first_of(raw, "distance", "dist", "length")),
        "distance_points": _to_float(_first_of(raw, "distance_points", "dist_pts", "dpts", "distpoints", "distance_pts")),
        "points": _to_float(_first_of(raw, "points", "pts", "total", "total_points")),
        "judge_points": _to_float(_first_of(raw, "judge_points", "jud_pts", "jpts", "style_points", "style_pts")),
        "judge_scores": _extract_judge_scores(raw),
        "speed": _to_float(_first_of(raw, "speed", "vspeed", "inrun_speed")),
        "wind": _to_float(_first_of(raw, "wind", "wind_avg")),
        "wind_comp": _to_float(_first_of(raw, "wind_comp", "windcomp", "windpts")),
        "gate": _extract_gate(_first_of(raw, "gate", "gate_no", "startgate")),
        "gate_comp": _to_float(_first_of(raw, "gate_comp", "gatecomp", "gatepts")),
        "status": str(_first_of(raw, "status", "remark", "note") or "").strip(),
    })


def _extract_athlete_name(row: Dict[str, Any]) -> str:
    full = _first_of(row, "name", "fullname", "full_name", "competitor", "athlete")
    if isinstance(full, str) and full.strip():
        return re.sub(r"\s+", " ", full.strip())
    first = str(_first_of(row, "firstname", "first_name", "givenname") or "").strip()
    last = str(_first_of(row, "lastname", "last_name", "familyname", "surname") or "").strip()
    return re.sub(r"\s+", " ", f"{first} {last}".strip())


def _normalize_entry_status(raw_status: Any, has_score: bool) -> str:
    text = str(raw_status or "").strip().upper()
    if not text:
        return "OK" if has_score else ""
    if text in {"DSQ", "DQ", "DISQ", "DISQUALIFIED"}:
        return "DSQ"
    if text in {"DNS", "DID NOT START"}:
        return "DNS"
    if text in {"DNF", "DID NOT FINISH"}:
        return "DNF"
    if text in {"NPS", "NS", "OK", "FINISHED"}:
        return text
    return text[:16]


def _is_tcs_ko_jump_context(session_doc: Optional[Dict[str, Any]], round_code: Optional[str]) -> bool:
    """
    Zwraca True, gdy bieżąca runda podlega kolejności skoków systemu KO (TCS: #26 vs #25 -> #50 vs #1),
    czyli indywidualny konkurs główny 1. serii lub seria próbna w trakcie Turnieju Czterech Skoczni.
    """
    if not session_doc:
        return False
    cat = str(session_doc.get("category_code") or "WC").strip().upper()
    if cat not in {"", "WC"}:
        return False
    comp_type = str(session_doc.get("type") or "").strip().upper()
    if comp_type in {"TEAM", "MIXED", "MIXED_TEAM", "SUPER_TEAM"}:
        return False
    title_low = str(session_doc.get("title") or "").strip().lower()
    if any(tok in title_low for tok in ("team", "mixed", "duet", "drużyn")):
        return False
    stype = _normalize_session_type(session_doc)
    if stype in {"QUA", "QUALIFICATION"}:
        return False
    rc_low = str(round_code or "").strip().lower()
    if rc_low in {"q", "q1", "qua", "qualification", "r2", "2", "r3", "3", "r4", "4"}:
        return False
    t_tag, _ = detect_tournament_info(
        session_doc.get("event_place"),
        session_doc.get("date"),
        cat or "WC",
        session_doc.get("season"),
    )
    if t_tag != "TCS":
        return False
    return stype in {"COMPETITION", "TRIAL", ""} or rc_low in {"r1", "1", "tr", "trial"}


def _canonical_tcs_ko_slot(bib: int) -> int:
    """Zwraca oficjalny numer startowy w kolejności skoków KO dla numeru Bib (1..50)."""
    if bib >= 26:
        return 2 * (bib - 25) - 1
    return 2 * (26 - bib)


def _is_tcs_ko_competition_context(
    session_doc: Optional[Dict[str, Any]],
    *,
    is_competition: bool,
    is_team: bool,
    round_code: Optional[str],
) -> bool:
    if not is_competition or is_team or not session_doc:
        return False
    rc_low = str(round_code or "").strip().lower()
    if rc_low in _TRAINING_ROUND_CODES or rc_low in {"q", "q1", "qua", "qualification"}:
        return False
    cat = str(session_doc.get("category_code") or "WC").strip().upper()
    if cat not in {"", "WC"}:
        return False
    stype = _normalize_session_type(session_doc)
    if stype in (_TRAINING_SESSION_TYPES | {"QUA", "QUALIFICATION"}):
        return False
    t_tag, _ = detect_tournament_info(
        session_doc.get("event_place"),
        session_doc.get("date"),
        cat or "WC",
        session_doc.get("season"),
    )
    return t_tag == "TCS"


def _is_tcs_ko_round2_cancelled(
    *,
    entries: List[Dict[str, Any]],
    round_code: Optional[str],
    status_label: Optional[str] = None,
    messages: Any = None,
    state: Optional[str] = None,
) -> bool:
    """Wykrywa odwołanie 2. serii w konkursie KO (konkurs zakończony jako jednoseryjny)."""
    texts: List[str] = []
    if status_label:
        texts.append(str(status_label).lower())
    if isinstance(messages, list):
        for m in messages:
            if isinstance(m, dict):
                texts.append(str(_first_of(m, "text", "message", "msg", "title", "body") or "").lower())
            else:
                texts.append(str(m or "").lower())
    joined = " | ".join(texts)

    if any(tok in joined for tok in ("2nd round cancel", "second round cancel", "final round cancel", "round 2 cancel", "after 1st round", "one round only")):
        return True

    max_jumps = max(
        (len([j for j in (e.get("jumps") or []) if isinstance(j, dict) and (j.get("distance") is not None or j.get("points") is not None)])
         for e in entries if isinstance(e, dict)),
        default=0,
    )
    if max_jumps >= 2:
        return False

    rc_low = str(round_code or "").strip().lower()
    st_up = str(state or "").strip().upper()
    if max_jumps == 1 and (
        rc_low in {"official", "final"}
        or "official results" in joined
        or "final results" in joined
        or "competition completed" in joined
        or "competition ended" in joined
        or (st_up == "FINISHED" and rc_low not in {"r1", "1"} and "1st round" not in joined and "first round" not in joined)
    ):
        return True
    return False


def _evaluate_tcs_ko_round1(
    entries: List[Dict[str, Any]],
    *,
    is_r2_context: bool = False,
) -> Dict[str, Any]:
    """
    Oblicza wyniki pojedynków KO 1. serii (25 zwycięzców par + 5 Lucky Losers)
    wg zasad FIS TCS (remis w parze -> obaj przechodzą, remis o 5. LL -> niższy Bib / lepsza QUA).
    Zwraca status KO na każdym wpisie oraz metadane o pewnym awansie (`ko_guaranteed`).
    """
    ko_entries = [
        e for e in entries
        if isinstance(e, dict) and isinstance(_to_int(e.get("bib")), int) and 1 <= int(e["bib"]) <= 50
    ]
    for e in entries:
        if isinstance(e, dict):
            e.pop("ko_active", None)
            e.pop("ko_pair", None)
            e.pop("ko_status", None)
            e.pop("ko_ll_rank", None)
            e.pop("ko_guaranteed", None)
            e.pop("ko_opponent_bib", None)

    if len(ko_entries) < 26:
        return {"active": False, "qualifiers_keys": set()}

    def _r1_score_for_ko(entry: Dict[str, Any]) -> Tuple[Optional[float], bool]:
        st_up = str(entry.get("status") or "").strip().upper()
        jumps = entry.get("jumps") if isinstance(entry.get("jumps"), list) else []
        r1_pts = _to_float(jumps[0].get("points")) if jumps and isinstance(jumps[0], dict) else None
        if r1_pts is None and not is_r2_context:
            r1_pts = _to_float(entry.get("total_points"))
        if st_up in _UNSCORED_FINAL_STATUSES and r1_pts is None:
            return None, True
        if not is_r2_context and st_up in _UNSCORED_FINAL_STATUSES:
            return None, True
        if r1_pts is not None:
            return round(float(r1_pts), 2), False
        return None, False

    pairs: Dict[int, List[Dict[str, Any]]] = {}
    for e in ko_entries:
        bb = int(e["bib"])
        pair_no = bb - 25 if bb >= 26 else 26 - bb
        opp_bib = 51 - bb
        e["ko_active"] = True
        e["ko_pair"] = pair_no
        e["ko_opponent_bib"] = opp_bib
        pairs.setdefault(pair_no, []).append(e)

    expected_winners = 0
    decided_losers: List[Tuple[float, int, Dict[str, Any]]] = []
    undecided_pair_scores: List[Optional[float]] = []

    for pair_no, members in pairs.items():
        if len(members) == 1:
            m0 = members[0]
            s0, dsq0 = _r1_score_for_ko(m0)
            if s0 is not None:
                m0["ko_status"] = "WON"
                m0["ko_guaranteed"] = True
                expected_winners += 1
            elif dsq0:
                m0["ko_status"] = "LOST"
                m0["ko_guaranteed"] = False
            else:
                m0["ko_status"] = "PENDING"
                m0["ko_guaranteed"] = False
                expected_winners += 1
                undecided_pair_scores.append(None)
            continue

        members.sort(key=lambda x: -int(x["bib"]))  # wyższy Bib (26..50) skacze pierwszy
        a, b = members[0], members[1]
        sa, dsq_a = _r1_score_for_ko(a)
        sb, dsq_b = _r1_score_for_ko(b)
        a_done = (sa is not None) or dsq_a
        b_done = (sb is not None) or dsq_b

        if a_done and b_done:
            if dsq_a and dsq_b:
                a["ko_status"] = "LOST"
                b["ko_status"] = "LOST"
                a["ko_guaranteed"] = False
                b["ko_guaranteed"] = False
            elif dsq_a and sb is not None:
                b["ko_status"] = "WON"
                b["ko_guaranteed"] = True
                a["ko_status"] = "LOST"
                a["ko_guaranteed"] = False
                expected_winners += 1
            elif dsq_b and sa is not None:
                a["ko_status"] = "WON"
                a["ko_guaranteed"] = True
                b["ko_status"] = "LOST"
                b["ko_guaranteed"] = False
                expected_winners += 1
            elif sa is not None and sb is not None:
                if abs(sa - sb) <= 1e-6:
                    # Remis w parze KO -> obaj skoczkowie awansują!
                    a["ko_status"] = "WON"
                    b["ko_status"] = "WON"
                    a["ko_guaranteed"] = True
                    b["ko_guaranteed"] = True
                    expected_winners += 2
                elif sa > sb:
                    a["ko_status"] = "WON"
                    a["ko_guaranteed"] = True
                    b["ko_status"] = "LOST"
                    b["ko_guaranteed"] = False
                    expected_winners += 1
                    decided_losers.append((sb, int(b["bib"]), b))
                else:
                    b["ko_status"] = "WON"
                    b["ko_guaranteed"] = True
                    a["ko_status"] = "LOST"
                    a["ko_guaranteed"] = False
                    expected_winners += 1
                    decided_losers.append((sa, int(a["bib"]), a))
        else:
            expected_winners += 1
            if sa is not None and not dsq_a:
                a["ko_status"] = "PENDING"
                a["ko_guaranteed"] = False
                undecided_pair_scores.append(sa)
            elif sb is not None and not dsq_b:
                b["ko_status"] = "PENDING"
                b["ko_guaranteed"] = False
                undecided_pair_scores.append(sb)
            else:
                if dsq_a:
                    a["ko_status"] = "LOST"
                    a["ko_guaranteed"] = False
                    # b bez straty z a nadal przejdzie, chyba że też dostanie DSQ/DNS
                elif dsq_b:
                    b["ko_status"] = "LOST"
                    b["ko_guaranteed"] = False
                else:
                    a["ko_status"] = "PENDING"
                    b["ko_status"] = "PENDING"
                    a["ko_guaranteed"] = False
                    b["ko_guaranteed"] = False
                    undecided_pair_scores.append(None)

    ll_slots = max(0, 30 - expected_winners)
    decided_losers.sort(key=lambda item: (-item[0], item[1]))  # wyższa nota, potem niższy Bib (= wyższa pozycja QUA)
    qualifiers_keys: set = set()

    for e in ko_entries:
        if e.get("ko_status") == "WON":
            qualifiers_keys.add(_entry_identity_keys(e))

    for ll_idx, (l_score, l_bib, l_entry) in enumerate(decided_losers, start=1):
        l_entry["ko_ll_rank"] = None
        l_entry["ko_guaranteed"] = False
        if ll_idx <= ll_slots:
            l_entry["ko_status"] = "LL"
            l_entry["ko_ll_rank"] = ll_idx
            qualifiers_keys.add(_entry_identity_keys(l_entry))

            # Matematycznie pewny LL: ile par nierozstrzygniętych może jeszcze dać przegranego wyższego niż l_score?
            better_decided = ll_idx - 1
            capable_undecided = 0
            for known_s in undecided_pair_scores:
                # Jeśli w niepełnej parze jedyny oddany skok jest już niższy niż l_score,
                # to przegrany z tej pary NIE pobije l_score!
                if known_s is None or known_s >= l_score - 1e-6:
                    capable_undecided += 1
            if (better_decided + capable_undecided) < ll_slots:
                l_entry["ko_guaranteed"] = True

    return {"active": True, "qualifiers_keys": qualifiers_keys}


def _build_start_order_maps(
    startlist_jumpers: List[Dict[str, Any]],
    session_doc: Optional[Dict[str, Any]],
    round_code: Optional[str],
) -> Tuple[Dict[int, int], Dict[str, int]]:
    bibs: List[int] = []
    for j in startlist_jumpers:
        b = _to_int(_first_of(j, "bib", "bibno", "bib_no", "startno", "start_no"))
        if b is not None:
            bibs.append(b)

    use_canonical_ko = False
    if (
        len(bibs) >= 26
        and max(bibs) <= 50
        and min(bibs) >= 1
        and all(bibs[i] < bibs[i + 1] for i in range(len(bibs) - 1))
        and _is_tcs_ko_jump_context(session_doc, round_code)
    ):
        use_canonical_ko = True

    bib_map: Dict[int, int] = {}
    fis_map: Dict[str, int] = {}
    for idx, j in enumerate(startlist_jumpers, start=1):
        b = _to_int(_first_of(j, "bib", "bibno", "bib_no", "startno", "start_no"))
        fc = _extract_fis_code(j)
        slot = _canonical_tcs_ko_slot(b) if (use_canonical_ko and b is not None) else idx
        if b is not None and b not in bib_map:
            bib_map[b] = slot
        if fc and fc not in fis_map:
            fis_map[fc] = slot
    return bib_map, fis_map


def _is_jumper_on_bar(current_jumper: Any) -> bool:
    """Zwraca True wyłącznie wtedy, gdy zawodnik jest aktualnie na belce / w locie (brak jeszcze odległości i noty)."""
    if not isinstance(current_jumper, dict):
        return False
    if current_jumper.get("distance") is not None or current_jumper.get("points") is not None:
        return False
    return current_jumper.get("bib") is not None or bool(current_jumper.get("name"))


def _assign_competition_ranks(scored_rows: List[Dict[str, Any]], start_offset: int = 0) -> None:
    """Przydziela miejsca wg Standard Competition Ranking (1, 1, 3) ściśle po total_points DESC."""
    scored_rows.sort(key=lambda e: (-float(e["total_points"]), e.get("bib") or 9999))
    prev_pts: Optional[float] = None
    current_rank = start_offset
    for idx, entry in enumerate(scored_rows, start=1):
        pts_val = round(float(entry["total_points"]), 2)
        if prev_pts is None or abs(pts_val - prev_pts) > 1e-6:
            current_rank = start_offset + idx
            prev_pts = pts_val
        entry["rank"] = current_rank


def _recompute_live_rankings(
    entries: List[Dict[str, Any]],
    *,
    is_competition: bool,
    is_team: bool,
    discipline: Optional[str],
    round_code: Optional[str],
    r1_cache_entries: Optional[List[Dict[str, Any]]] = None,
    session_doc: Optional[Dict[str, Any]] = None,
    status_label: Optional[str] = None,
    messages: Any = None,
    state: Optional[str] = None,
) -> Optional[str]:
    """
    Deterministycznie przelicza klasyfikację (1, 2, 2, 4) na podstawie `total_points`,
    eliminując zamrożone pozycje z momentu oddania skoku, wylicza `r1_rank` oraz `rank_change`
    (awans/spadek względem 1. serii), `competition_points`, `diff_points` oraz status par KO/LL w TCS.
    """
    if not entries:
        return None

    rc_low = str(round_code or "").strip().lower()
    is_r2_context = rc_low in {"r2", "2", "official", "final"}
    is_tcs_ko = _is_tcs_ko_competition_context(
        session_doc,
        is_competition=is_competition,
        is_team=is_team,
        round_code=round_code,
    )
    ko_r2_cancelled = False
    if is_tcs_ko:
        ko_r2_cancelled = _is_tcs_ko_round2_cancelled(
            entries=entries,
            round_code=round_code,
            status_label=status_label,
            messages=messages,
            state=state,
        )

    ko_eval = {"active": False, "qualifiers_keys": set()}
    if is_tcs_ko and not ko_r2_cancelled:
        ko_eval = _evaluate_tcs_ko_round1(entries, is_r2_context=is_r2_context)
    else:
        for e in entries:
            if isinstance(e, dict):
                e.pop("ko_active", None)
                e.pop("ko_pair", None)
                e.pop("ko_status", None)
                e.pop("ko_ll_rank", None)
                e.pop("ko_guaranteed", None)
                e.pop("ko_opponent_bib", None)

    r1_score_rows: List[Tuple[float, int, Dict[str, Any]]] = []
    r1_cache_pts_by_fis: Dict[str, float] = {}
    r1_cache_pts_by_bib: Dict[int, float] = {}
    if isinstance(r1_cache_entries, list):
        for r1_e in r1_cache_entries:
            if not isinstance(r1_e, dict):
                continue
            r1_tp = _to_float(r1_e.get("total_points"))
            if r1_tp is None:
                continue
            fc = str(r1_e.get("fis_code") or "").strip()
            bb = _to_int(r1_e.get("bib"))
            if fc:
                r1_cache_pts_by_fis[fc] = r1_tp
            if bb is not None:
                r1_cache_pts_by_bib[bb] = r1_tp

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        r1_pts: Optional[float] = None
        jumps = entry.get("jumps") if isinstance(entry.get("jumps"), list) else []
        if jumps and isinstance(jumps[0], dict):
            r1_pts = _to_float(jumps[0].get("points"))
        if r1_pts is None:
            fc = str(entry.get("fis_code") or "").strip()
            bb = _to_int(entry.get("bib"))
            if fc and fc in r1_cache_pts_by_fis:
                r1_pts = r1_cache_pts_by_fis[fc]
            elif bb is not None and bb in r1_cache_pts_by_bib:
                r1_pts = r1_cache_pts_by_bib[bb]
        if r1_pts is None and not is_r2_context and str(entry.get("status") or "").upper() not in _UNSCORED_FINAL_STATUSES:
            r1_pts = _to_float(entry.get("total_points"))
        if r1_pts is not None:
            r1_score_rows.append((round(float(r1_pts), 2), _to_int(entry.get("bib")) or 9999, entry))

    if r1_score_rows:
        if ko_eval["active"]:
            # W systemie KO najpierw awansujący (WON + LL + PENDING), potem pozostali przegrani
            ko_q_rows = [row for row in r1_score_rows if row[2].get("ko_status") in {"WON", "LL", "PENDING"}]
            ko_l_rows = [row for row in r1_score_rows if row[2].get("ko_status") not in {"WON", "LL", "PENDING"}]
            ko_q_rows.sort(key=lambda item: (-item[0], item[1]))
            ko_l_rows.sort(key=lambda item: (-item[0], item[1]))
            ordered_r1 = ko_q_rows + ko_l_rows
        else:
            r1_score_rows.sort(key=lambda item: (-item[0], item[1]))
            ordered_r1 = r1_score_rows
        prev_r1: Optional[float] = None
        cur_r1_rk = 0
        prev_group_flag: Optional[bool] = None
        for idx, (pts_v, _, entry) in enumerate(ordered_r1, start=1):
            cur_group_flag = (entry.get("ko_status") in {"WON", "LL", "PENDING"}) if ko_eval["active"] else None
            if prev_r1 is None or abs(pts_v - prev_r1) > 1e-6 or cur_group_flag != prev_group_flag:
                cur_r1_rk = idx
                prev_r1 = pts_v
                prev_group_flag = cur_group_flag
            entry["r1_rank"] = cur_r1_rk
    else:
        for entry in entries:
            if isinstance(entry, dict):
                entry["r1_rank"] = None

    if (
        is_r2_context
        and not ko_r2_cancelled
        and not is_team
        and len(entries) > 35
        and not any(bool(e.get("eliminated")) for e in entries if isinstance(e, dict))
        and any(isinstance(e.get("jumps"), list) and len(e["jumps"]) >= 2 for e in entries if isinstance(e, dict))
    ):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            j_cnt = len(entry.get("jumps") or [])
            if ko_eval["active"]:
                if j_cnt < 2 and entry.get("ko_status") not in {"WON", "LL"}:
                    entry["eliminated"] = True
            else:
                r1_rk = entry.get("r1_rank")
                if j_cnt < 2 and isinstance(r1_rk, int) and r1_rk > 30:
                    entry["eliminated"] = True

    scored_active: List[Dict[str, Any]] = []
    scored_ko_lost: List[Dict[str, Any]] = []
    scored_elim: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        tp = _to_float(entry.get("total_points"))
        status_up = str(entry.get("status") or "").strip().upper()
        if tp is not None and status_up not in {"DSQ", "DNS", "DNF"}:
            entry["total_points"] = tp
            if entry.get("eliminated"):
                scored_elim.append(entry)
            elif ko_eval["active"] and not is_r2_context and entry.get("ko_status") == "LOST":
                scored_ko_lost.append(entry)
            else:
                scored_active.append(entry)
        else:
            entry["rank"] = None
            entry["competition_points"] = None
            entry["rank_change"] = None
            entry["diff_points"] = None

    if scored_active:
        _assign_competition_ranks(scored_active, start_offset=0)
    if scored_ko_lost:
        _assign_competition_ranks(scored_ko_lost, start_offset=len(scored_active))
    if scored_elim:
        _assign_competition_ranks(scored_elim, start_offset=len(scored_active) + len(scored_ko_lost))

    for entry in (scored_active + scored_ko_lost):
        entry["competition_points"] = _compute_competition_points(
            entry.get("rank"), is_competition, is_team, discipline
        )
        jumps = entry.get("jumps") if isinstance(entry.get("jumps"), list) else []
        if is_r2_context and len(jumps) >= 2 and entry.get("rank") is not None and entry.get("r1_rank") is not None:
            entry["rank_change"] = int(entry["r1_rank"]) - int(entry["rank"])
        else:
            entry["rank_change"] = None

    for entry in scored_elim:
        entry["competition_points"] = None
        entry["rank_change"] = None

    leader_pts: Optional[float] = None
    for entry in (scored_active or scored_ko_lost or scored_elim):
        tp = entry.get("total_points")
        if isinstance(tp, (int, float)):
            if leader_pts is None or float(tp) > leader_pts:
                leader_pts = float(tp)

    if leader_pts is not None:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            tp = entry.get("total_points")
            if isinstance(tp, (int, float)) and str(entry.get("status") or "").upper() not in {"DSQ", "DNS", "DNF"}:
                entry["diff_points"] = round(float(tp) - leader_pts, 2)
            else:
                entry["diff_points"] = None

    if is_tcs_ko and ko_r2_cancelled:
        return "CANCELLED_R2_BY_NOTES"
    if ko_eval["active"]:
        return "ACTIVE"
    return None


def _sort_entries(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def _key(e: Dict[str, Any]) -> Tuple[int, int, float, int]:
        rank = e.get("rank")
        status_up = str(e.get("status") or "").upper()
        order_key = e.get("start_order") or e.get("bib") or 9999
        is_elim = bool(e.get("eliminated"))
        if is_elim:
            if isinstance(rank, int) and rank > 0:
                return (4, rank, -(e.get("total_points") or 0.0), order_key)
            return (5, 9999, -(e.get("total_points") or 0.0), order_key)
        if status_up in {"DSQ", "DNS", "DNF"}:
            return (3, 9999, 0.0, order_key)
        if isinstance(rank, int) and rank > 0:
            return (0, rank, -(e.get("total_points") or 0.0), order_key)
        if e.get("total_points") is not None:
            return (1, 9999, -(e.get("total_points") or 0.0), order_key)
        return (2, 9999, 0.0, order_key)

    return sorted(entries, key=_key)


def _derive_state(
    round_code: Optional[str],
    status_label: Optional[str],
    entries: List[Dict[str, Any]],
    current_jumper: Optional[Dict[str, Any]],
    messages: List[Any],
    startlist_count: int,
    has_active_session_window: bool,
) -> str:
    lbl_low = str(status_label or "").strip().lower()
    rc_low = str(round_code or "").strip().lower()

    if any(tok in lbl_low for tok in _FINISHED_STATUS_TOKENS) or rc_low in {"official", "final"}:
        return "FINISHED"

    has_data = bool(entries or current_jumper or messages)
    if _is_jumper_on_bar(current_jumper):
        return "LIVE"
    if current_jumper is not None:
        return "LIVE"
    if rc_low in _ACTIVE_ROUND_CODES and has_data:
        return "LIVE"
    if any(tok in lbl_low for tok in _LIVE_STATUS_TOKENS) and has_data:
        return "LIVE"
    if "unofficial" in lbl_low:
        return "LIVE" if has_data else "FINISHED"

    if has_active_session_window or startlist_count > 0 or any(tok in lbl_low for tok in _STARTING_STATUS_TOKENS):
        return "STARTING_SOON"
    return "IDLE"


def _normalize_start_light(data: Dict[str, Any], raw_status: Any) -> Optional[str]:
    candidates: List[Any] = [
        data.get("startlight"),
        data.get("start_light"),
        data.get("light"),
    ]
    if isinstance(raw_status, dict):
        candidates.extend([
            raw_status.get("light"),
            raw_status.get("startlight"),
            raw_status.get("start_light"),
        ])
    for cand in candidates:
        if isinstance(cand, dict):
            cand = _first_of(cand, "color", "state", "status", "value")
        if isinstance(cand, str):
            low = cand.strip().lower()
            if "green" in low or low == "g":
                return "green"
            if "yellow" in low or "amber" in low or low == "y":
                return "yellow"
            if "red" in low or low == "r":
                return "red"
    return None


def _empty_snapshot(
    *,
    enabled: bool,
    session_doc: Optional[Dict[str, Any]] = None,
    codex: Optional[str] = None,
    state: str = "IDLE",
    source_used: str = "none",
) -> Dict[str, Any]:
    return {
        "enabled": enabled,
        "state": state,
        "session_id": str(session_doc.get("_id")) if session_doc else None,
        "codex": _normalize_codex(codex) or (_normalize_codex(session_doc.get("codex")) if session_doc else None),
        "event_place": session_doc.get("event_place") if session_doc else None,
        "date": str(session_doc.get("date") or "")[:10] if session_doc and session_doc.get("date") else None,
        "time": str(session_doc.get("time") or "") if session_doc and session_doc.get("time") else None,
        "round_code": None,
        "status_label": None,
        "available_states": [],
        "messages": [],
        "current_jumper": None,
        "next_jumper": None,
        "start_light": None,
        "startlist_count": 0,
        "raceinfo": {
            "discipline": None,
            "mvalue": None,
            "gender": session_doc.get("gender") if session_doc else None,
            "team": bool(session_doc and str(session_doc.get("type") or "").upper() == "TEAM"),
            "judges": [],
        },
        "entries": [],
        "updated_at": datetime.datetime.now(WARSAW_TZ).isoformat(),
        "source_used": source_used,
    }


def _parse_primary_json(
    payload: Dict[str, Any],
    codex: str,
    by_fis: Dict[str, Dict[str, Any]],
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]],
    session_doc: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return None
    event = payload.get("event") if isinstance(payload.get("event"), dict) else {}
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    if not isinstance(data, dict):
        return None

    startlist_raw = data.get("startlist")
    runno = None
    startlist_jumpers: List[Dict[str, Any]] = []
    if isinstance(startlist_raw, dict):
        runno = startlist_raw.get("runno")
        jumpers = startlist_raw.get("jumpers")
        if isinstance(jumpers, list):
            startlist_jumpers = [j for j in jumpers if isinstance(j, dict)]
    elif isinstance(startlist_raw, list):
        startlist_jumpers = [j for j in startlist_raw if isinstance(j, dict)]

    startlist_by_bib: Dict[int, Dict[str, Any]] = {}
    startlist_by_fis: Dict[str, Dict[str, Any]] = {}
    for j in startlist_jumpers:
        b = _to_int(_first_of(j, "bib", "bibno", "bib_no", "startno"))
        if b is not None:
            startlist_by_bib[b] = j
        fc = _extract_fis_code(j)
        if fc:
            startlist_by_fis[fc] = j

    raw_status = data.get("status")
    round_code = _normalize_round_code(raw_status, runno=runno)
    status_label = _extract_status_label(raw_status, event)

    raw_available = data.get("available_states")
    available_states = _sanitize_for_output(raw_available) if isinstance(raw_available, list) else []

    raw_messages = data.get("messages")
    messages = _sanitize_for_output(raw_messages) if isinstance(raw_messages, list) else []

    raceinfo_raw = data.get("raceinfo") if isinstance(data.get("raceinfo"), dict) else {}
    judges_raw = raceinfo_raw.get("judges")
    is_team = bool(
        raceinfo_raw.get("team") is True
        or str(raceinfo_raw.get("team") or "").lower() in {"true", "1", "yes"}
        or (session_doc and str(session_doc.get("type") or "").upper() == "TEAM")
    )
    raceinfo = {
        "discipline": _first_of(raceinfo_raw, "discipline", "category", "event_type") or (session_doc.get("title") if session_doc else None),
        "mvalue": _to_float(_first_of(raceinfo_raw, "mvalue", "metervalue", "meter_value")),
        "gender": _first_of(raceinfo_raw, "gender", "sex") or (session_doc.get("gender") if session_doc else None),
        "team": is_team,
        "judges": _sanitize_for_output(judges_raw) if isinstance(judges_raw, list) else [],
    }

    current_jumper = _normalize_jumper_ref(data.get("current"), by_fis, by_name_country, startlist_by_bib)
    next_jumper = _normalize_jumper_ref(data.get("next"), by_fis, by_name_country, startlist_by_bib)

    raw_results = data.get("results")
    result_rows: List[Dict[str, Any]] = []
    if isinstance(raw_results, list):
        result_rows = [r for r in raw_results if isinstance(r, dict)]
    elif isinstance(raw_results, dict):
        nested = _first_of(raw_results, "rows", "items", "athletes", "results", "list")
        if isinstance(nested, list):
            result_rows = [r for r in nested if isinstance(r, dict)]
        else:
            result_rows = [v for v in raw_results.values() if isinstance(v, dict)]

    is_competition = _is_competition_context(session_doc, round_code, raceinfo)
    default_round = _to_int(runno) or round_code or 1
    bib_start_order, fis_start_order = _build_start_order_maps(startlist_jumpers, session_doc, round_code)

    entries: List[Dict[str, Any]] = []
    for row_idx, row in enumerate(result_rows, start=1):
        bib = _to_int(_first_of(row, "bib", "bibno", "bib_no", "startno", "start_no"))
        fis_code = _extract_fis_code(row)
        sl_ref = (
            startlist_by_fis.get(fis_code) if fis_code else None
        ) or (
            startlist_by_bib.get(bib) if bib is not None else None
        ) or {}
        if not fis_code:
            fis_code = _extract_fis_code(sl_ref)
        if bib is None:
            bib = _to_int(_first_of(sl_ref, "bib", "bibno", "bib_no", "startno"))

        name = _extract_athlete_name(row) or _extract_athlete_name(sl_ref)
        country = str(_first_of(row, "nsa", "country", "country_code", "nation", "nat") or _first_of(sl_ref, "nsa", "country", "nation") or "").strip().upper()

        ath = _match_athlete(fis_code, name, country, by_fis, by_name_country)
        if ath:
            if not fis_code and ath.get("fis_code"):
                fis_code = ath["fis_code"]
            if ath.get("name"):
                name = ath["name"]
            if not country and ath.get("country"):
                country = ath["country"]

        jumps = _extract_jumps_from_row(row, default_round=default_round)
        total_points = _to_float(_first_of(row, "total_points", "total", "points", "pts", "score", "note"))
        if total_points is None and jumps:
            pts_vals = [j["points"] for j in jumps if isinstance(j.get("points"), (int, float))]
            if pts_vals:
                total_points = round(sum(pts_vals), 2)

        rank = _to_int(_first_of(row, "rank", "pos", "position", "place", "rk"))
        status_val = _normalize_entry_status(
            _first_of(row, "status", "remark", "note_status", "disq"),
            has_score=(total_points is not None or bool(jumps)),
        )
        comp_pts = _compute_competition_points(rank, is_competition, is_team, raceinfo.get("discipline"))
        start_order = (
            (fis_start_order.get(str(fis_code)) if fis_code else None)
            or (bib_start_order.get(bib) if bib is not None else None)
            or row_idx
        )

        entries.append({
            "rank": rank,
            "bib": bib,
            "start_order": start_order,
            "fis_code": fis_code,
            "name": name,
            "country": country,
            "price": ath.get("price") if ath else None,
            "jumps": jumps,
            "total_points": total_points,
            "competition_points": comp_pts,
            "status": status_val,
        })

    # Dołącz brakujących zawodników z listy startowej (Ci którzy jeszcze nie skoczyli -> na dole bez pozycji)
    seen_entry_fis = {str(e["fis_code"]) for e in entries if e.get("fis_code")}
    seen_entry_bib = {e["bib"] for e in entries if isinstance(e.get("bib"), int)}
    for sl_idx, sj in enumerate(startlist_jumpers, start=1):
        s_bib = _to_int(_first_of(sj, "bib", "bibno", "bib_no", "startno", "start_no"))
        s_fis = _extract_fis_code(sj)
        if (s_fis and str(s_fis) in seen_entry_fis) or (s_bib is not None and s_bib in seen_entry_bib):
            continue
        s_name = _extract_athlete_name(sj)
        s_country = str(_first_of(sj, "nsa", "country", "country_code", "nation", "nat") or "").strip().upper()
        ath = _match_athlete(s_fis, s_name, s_country, by_fis, by_name_country)
        if ath:
            if not s_fis and ath.get("fis_code"):
                s_fis = ath["fis_code"]
            if ath.get("name"):
                s_name = ath["name"]
            if not s_country and ath.get("country"):
                s_country = ath["country"]
        if not s_name and s_bib is None and not s_fis:
            continue
        if s_fis:
            seen_entry_fis.add(str(s_fis))
        if s_bib is not None:
            seen_entry_bib.add(s_bib)
        s_order = (
            (fis_start_order.get(str(s_fis)) if s_fis else None)
            or (bib_start_order.get(s_bib) if s_bib is not None else None)
            or sl_idx
        )
        entries.append({
            "rank": None,
            "bib": s_bib,
            "start_order": s_order,
            "fis_code": s_fis,
            "name": s_name,
            "country": s_country,
            "price": ath.get("price") if ath else None,
            "jumps": [],
            "total_points": None,
            "competition_points": None,
            "status": "",
        })

    entries = _sort_entries(entries)
    ko_mode_val = _recompute_live_rankings(
        entries,
        is_competition=is_competition,
        is_team=is_team,
        discipline=raceinfo.get("discipline"),
        round_code=round_code,
        session_doc=session_doc,
        status_label=status_label,
        messages=messages,
    )
    entries = _sort_entries(entries)

    # Sprawdź, czy w bieżącej sesji ktokolwiek oddał już skok!
    # Zapobiega wyświetlaniu starego skoku (np. z Treningu 2) przed rozpoczęciem Kwalifikacji / Konkursu.
    has_session_jumps = any(
        entry.get("total_points") is not None
        or any(
            isinstance(j, dict) and (j.get("distance") is not None or j.get("points") is not None)
            for j in (entry.get("jumps") or [])
        )
        for entry in entries
    )

    if not has_session_jumps and current_jumper is not None:
        has_stale_jump = (
            current_jumper.get("distance") is not None
            or current_jumper.get("points") is not None
        )
        if has_stale_jump:
            current_jumper = None

    if not has_session_jumps and entries:
        first_scheduled = entries[0]
        if next_jumper is None or (
            _is_tcs_ko_jump_context(session_doc, round_code)
            and next_jumper.get("bib") == 1
            and first_scheduled.get("bib") not in {None, 1}
        ):
            next_jumper = _sanitize_for_output({
                "bib": first_scheduled.get("bib"),
                "fis_code": first_scheduled.get("fis_code"),
                "name": first_scheduled.get("name"),
                "country": first_scheduled.get("country"),
                "price": first_scheduled.get("price"),
            })
    elif has_session_jumps and entries:
        next_jumper = _resolve_pending_next_jumper(
            entries=entries,
            current_next=next_jumper,
            current_jumper=current_jumper,
        )

    raw_to_beat = _first_of(data, "to_beat", "tobeat", "toBeat")
    to_beat = _to_float(raw_to_beat.get("distance") if isinstance(raw_to_beat, dict) else raw_to_beat)
    if to_beat is None and isinstance(raw_to_beat, dict):
        to_beat = _to_float(_first_of(raw_to_beat, "dist", "m", "meters"))

    # Uznaj odpowiedź primary za pustą (trigger fallback) jeśli brak wyników, startlisty, aktualnego skoczka i komunikatów
    has_meaningful_payload = bool(entries or startlist_jumpers or current_jumper or next_jumper or messages or round_code)
    if not has_meaningful_payload:
        return None

    state = _derive_state(
        round_code=round_code,
        status_label=status_label,
        entries=entries,
        current_jumper=current_jumper,
        messages=messages,
        startlist_count=len(startlist_jumpers),
        has_active_session_window=session_doc is not None,
    )
    if not has_session_jumps and state == "LIVE":
        state = "STARTING_SOON"

    if (
        state == "LIVE"
        and has_session_jumps
        and next_jumper is None
        and not _is_jumper_on_bar(current_jumper)
        and _are_all_active_entries_done(
            entries=entries,
            startlist_count=len(startlist_jumpers),
            is_competition=is_competition,
            round_code=round_code,
        )
    ):
        state = "FINISHED"
        current_jumper = None

    if state == "FINISHED" and next_jumper is None and not _is_jumper_on_bar(current_jumper):
        for entry in entries:
            if (
                not entry.get("eliminated")
                and entry.get("total_points") is None
                and not entry.get("jumps")
                and not str(entry.get("status") or "").strip()
            ):
                entry["status"] = "DNS"

    event_place = _first_of(event, "place", "venue", "location", "city") or (session_doc.get("event_place") if session_doc else None)
    ev_date = _first_of(event, "date", "event_date") or (str(session_doc.get("date") or "")[:10] if session_doc and session_doc.get("date") else None)
    ev_time = _first_of(event, "time", "start_time") or (str(session_doc.get("time") or "") if session_doc and session_doc.get("time") else None)

    start_light = _normalize_start_light(data, raw_status)

    return {
        "enabled": True,
        "state": state,
        "session_id": str(session_doc.get("_id")) if session_doc else None,
        "codex": _normalize_codex(codex),
        "event_place": str(event_place).strip() if event_place else None,
        "date": str(ev_date)[:10] if ev_date else None,
        "time": str(ev_time).strip() if ev_time else None,
        "round_code": round_code,
        "status_label": status_label,
        "available_states": available_states,
        "messages": messages,
        "current_jumper": current_jumper,
        "next_jumper": next_jumper,
        "start_light": start_light,
        "has_session_jumps": has_session_jumps,
        "ko_mode": ko_mode_val,
        "to_beat": to_beat,
        "startlist_count": len(startlist_jumpers),
        "raceinfo": raceinfo,
        "entries": entries,
        "updated_at": datetime.datetime.now(WARSAW_TZ).isoformat(),
        "source_used": "primary",
    }


def _parse_fallback_status_xml(xml_text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "round_code": None,
        "status_label": None,
        "messages": [],
        "event_place": None,
        "date": None,
        "time": None,
    }
    raw = str(xml_text or "").strip()
    if not raw or "<!ENTITY" in raw.upper():
        return out

    # Format FIS live.xml: <lt>a:3:{s:5:"runno";a:1:{i:0;i:1;}...s:5:"round";a:1:{i:0;s:2:"T2";}}</lt>
    m_php_round = re.search(
        r'"round"\s*;\s*a:\d+:\{[^}]*?"([^"]+)"',
        raw,
        re.IGNORECASE,
    )
    if m_php_round and not out["round_code"]:
        out["round_code"] = _normalize_round_code(m_php_round.group(1))

    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return out

    def _collect(elem: ET.Element) -> None:
        tag = elem.tag.split("}")[-1].lower()
        text = (elem.text or "").strip()
        for k, v in elem.attrib.items():
            kl = k.lower()
            val = str(v).strip()
            if not val or val.startswith(("http://", "https://")):
                continue
            if kl in {"status", "state", "phase"} and not out["status_label"]:
                out["status_label"] = val
            if kl in {"round", "runno", "round_code"} and not out["round_code"]:
                out["round_code"] = _normalize_round_code(val)
            if kl in {"place", "venue", "location"} and not out["event_place"]:
                out["event_place"] = val
            if kl == "date" and not out["date"]:
                out["date"] = val[:10]
            if kl == "time" and not out["time"]:
                out["time"] = val
        if text and not text.startswith(("http://", "https://")):
            if tag in {"status", "state", "phase"} and not out["status_label"]:
                out["status_label"] = text
            elif tag in {"round", "runno", "round_code"} and not out["round_code"]:
                out["round_code"] = _normalize_round_code(text)
            elif tag in {"message", "msg", "info", "comment"}:
                out["messages"].append(text)
            elif tag in {"place", "venue", "location"} and not out["event_place"]:
                out["event_place"] = text
            elif tag == "date" and not out["date"]:
                out["date"] = text[:10]
            elif tag == "time" and not out["time"]:
                out["time"] = text
        for child in elem:
            _collect(child)

    _collect(root)
    if not out["round_code"] and out["status_label"]:
        out["round_code"] = _normalize_round_code(out["status_label"])
    return out


def _extract_round_code_from_html(html_text: str) -> Optional[str]:
    raw = str(html_text or "").strip()
    if not raw:
        return None
    soup = BeautifulSoup(raw, "html.parser")
    for sel in ("h1", "h2", "h3", ".event-title", ".race-title", ".round", ".status", "title"):
        for el in soup.select(sel):
            txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if not txt:
                continue
            low = txt.lower()
            if "trial" in low:
                return "tr"
            if "qualif" in low:
                return "q"
            m_tr = re.search(r"training\s*(\d)", low)
            if m_tr:
                return f"t{m_tr.group(1)}"
            if "final" in low or "2nd round" in low or "second round" in low or "round 2" in low:
                return "r2"
            if "1st round" in low or "first round" in low or "round 1" in low:
                return "r1"
    return None


def _extract_status_label_from_html(html_text: str) -> Optional[str]:
    raw = str(html_text or "").strip()
    if not raw:
        return None
    soup = BeautifulSoup(raw, "html.parser")
    for sel in (".status", "#status", ".competition-status", ".race-status", "h1", "h2", "h3", "div", "span", "p"):
        for el in soup.select(sel):
            txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if not txt or len(txt) > 100:
                continue
            low = txt.lower()
            if any(
                tok in low
                for tok in (
                    "competition completed",
                    "training completed",
                    "qualification completed",
                    "trial round completed",
                    "official results",
                    "final results",
                    "cancelled",
                )
            ) or (
                "completed" in low
                and any(ctx in low for ctx in ("training", "trial", "qualification", "competition", "jump", "round"))
            ):
                return txt
    return None


def _detect_pda_li_columns(header_li: Any) -> Optional[List[str]]:
    """Mapuje kolumny FIS PDA z <li class="tableheader"> na ustandaryzowane role."""
    divs = [d for d in header_li.find_all("div", recursive=False)]
    if not divs:
        return None
    roles: List[str] = []
    for div in divs:
        classes = set(div.get("class") or [])
        txt = re.sub(r"\s+", " ", div.get_text(" ", strip=True)).strip().lower()
        if "col_rank" in classes or txt in {"rk", "rk.", "rank"}:
            roles.append("rank")
        elif "col_previous_rank" in classes or txt == "pr":
            roles.append("prev_rank")
        elif "col_quali" in classes:
            roles.append("quali")
        elif "col_bib" in classes or txt == "bib":
            roles.append("bib")
        elif "col_name" in classes or txt in {"name", "athlete"}:
            roles.append("name")
        elif "col_nsa" in classes or txt in {"nsa", "nat", "country"}:
            roles.append("nsa")
        elif "round1" in classes or "round 1" in txt:
            roles.append("round1")
        elif "distance_points" in classes or txt in {"d.pts", "dist pts", "dpts"}:
            roles.append("distance_points")
        elif "col_rounddistance" in classes or txt in {"dist", "dist.", "distance"}:
            roles.append("dist")
        elif "col_roundpoints" in classes or txt in {"rd pts", "rd. pts", "round pts"}:
            roles.append("rd_points")
        elif "col_pointsdiff" in classes or txt == "diff":
            roles.append("diff")
        elif "col_points" in classes or "total" in txt:
            roles.append("total_points")
        elif "speed" in txt:
            roles.append("speed")
        elif "wind" in txt and "comp" in txt:
            roles.append("wind_comp")
        elif txt == "wind":
            roles.append("wind")
        elif "gate" in txt and "comp" in txt:
            roles.append("gate_comp")
        elif txt == "gate":
            roles.append("gate")
        elif txt in {"j.pts", "jud pts", "jpts"}:
            roles.append("judge_points")
        else:
            roles.append("")
    return roles if any(r in {"dist", "speed", "wind", "distance_points", "total_points"} for r in roles) else None


def _parse_fis_judgetotal_html(html_text: str) -> List[Dict[str, Any]]:
    """Parsuje fragment results-pda-judgetotal.htm (5 not sędziów i suma na serię)."""
    if not html_text or "<li" not in html_text.lower():
        return []
    soup = BeautifulSoup(html_text, "html.parser")
    parsed: List[Dict[str, Any]] = []
    for li in soup.select("ul.jp > li, li"):
        classes = set(li.get("class") or [])
        if "tableheader" in classes:
            continue
        name_el = li.select_one("div.col_name")
        bib_el = li.select_one("div.line1 div.col_bib, div.col_bib")
        nsa_el = li.select_one("div.line1 div.col_nsa, div.col_nsa")
        if not name_el:
            continue
        name = re.sub(r"\s+", " ", name_el.get_text(" ", strip=True))
        if not name or name.lower() in {"name", "athlete", "competitor"}:
            continue
        fis_code = li.get("data-fiscode") or name_el.get("data-fiscode") or li.get("data-id") or name_el.get("data-id")
        fis_code = str(fis_code).strip() if fis_code else None
        bib = _to_int(bib_el.get_text(" ", strip=True) if bib_el else None)
        country_raw = nsa_el.get_text(" ", strip=True).upper() if nsa_el else ""
        m_nsa = re.search(r"\b([A-Z]{3})\b", country_raw)
        country = m_nsa.group(1) if m_nsa else country_raw[:3]

        rounds_data: Dict[int, Dict[str, Any]] = {}
        line_divs = li.select("div.col_multiplelines.judges > div")
        for idx, ldiv in enumerate(line_divs):
            l_classes = set(ldiv.get("class") or [])
            if "line1" in l_classes:
                continue
            rd_el = ldiv.select_one("div.col_bib.judges")
            rd_num = _to_int(rd_el.get_text(" ", strip=True) if rd_el else None) or idx
            mark_els = ldiv.select("div.col_judgepoints")
            marks = [_to_float(m.get_text(" ", strip=True)) for m in mark_els[:5]]
            jpts_el = ldiv.select_one("div.col_points.judges")
            jpts = _to_float(jpts_el.get_text(" ", strip=True) if jpts_el else None)
            if any(m is not None for m in marks) or jpts is not None:
                rounds_data[rd_num] = {
                    "judge_scores": marks if any(m is not None for m in marks) else [],
                    "judge_points": jpts,
                }
        if rounds_data:
            parsed.append({
                "fis_code": fis_code,
                "bib": bib,
                "name": name,
                "country": country,
                "rounds": rounds_data,
            })
    return parsed


def _merge_fis_judgetotal(
    entries: List[Dict[str, Any]],
    judges_html: str,
    by_fis: Dict[str, Dict[str, Any]],
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]],
) -> None:
    """Dopisuje oceny sędziów (judge_scores / judge_points) z results-pda-judgetotal.htm do skoków."""
    judge_rows = _parse_fis_judgetotal_html(judges_html)
    if not judge_rows or not entries:
        return

    entry_by_fis: Dict[str, Dict[str, Any]] = {}
    entry_by_bib: Dict[int, Dict[str, Any]] = {}
    entry_by_name: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        fc, bb, nm = _entry_identity_keys(e)
        if fc:
            entry_by_fis[fc] = e
        if bb is not None:
            entry_by_bib[bb] = e
        if nm:
            entry_by_name[nm] = e

    for jr in judge_rows:
        fc = jr.get("fis_code")
        bb = jr.get("bib")
        nm = re.sub(r"\s+", " ", str(jr.get("name") or "").strip().lower())
        if not fc and (nm or jr.get("country")):
            ath = _match_athlete(None, jr.get("name") or "", jr.get("country") or "", by_fis, by_name_country)
            if ath and ath.get("fis_code"):
                fc = str(ath["fis_code"]).strip()
        target = (
            (entry_by_fis.get(fc) if fc else None)
            or (entry_by_bib.get(bb) if bb is not None else None)
            or (entry_by_name.get(nm) if nm else None)
        )
        if not target:
            continue
        jumps = target.get("jumps")
        if not isinstance(jumps, list) or not jumps:
            continue
        for rd_num, rdata in (jr.get("rounds") or {}).items():
            j_idx = rd_num - 1
            target_jump = None
            if 0 <= j_idx < len(jumps):
                target_jump = jumps[j_idx]
            elif len(jumps) == 1 and rd_num == 1:
                target_jump = jumps[0]
            if isinstance(target_jump, dict):
                if rdata.get("judge_scores") and not target_jump.get("judge_scores"):
                    target_jump["judge_scores"] = rdata["judge_scores"]
                if rdata.get("judge_points") is not None and target_jump.get("judge_points") is None:
                    target_jump["judge_points"] = rdata["judge_points"]


def _parse_fallback_html_results(
    html_text: str,
    by_fis: Dict[str, Dict[str, Any]],
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]],
    is_competition: bool,
    is_team: bool,
    round_code: Optional[str],
) -> List[Dict[str, Any]]:
    if not html_text:
        return []
    soup = BeautifulSoup(html_text, "html.parser")
    rows = soup.select("ul.jp > li, li")
    entries: List[Dict[str, Any]] = []
    default_round = round_code or 1
    li_col_roles: Optional[List[str]] = None

    for row_idx, li in enumerate(rows, start=1):
        li_classes = set(li.get("class") or [])
        if "tableheader" in li_classes:
            detected_roles = _detect_pda_li_columns(li)
            if detected_roles:
                li_col_roles = detected_roles
            continue

        direct_divs = [d for d in li.find_all("div", recursive=False)]
        role_divs: Dict[str, Any] = {}
        if li_col_roles and len(direct_divs) >= 5:
            for c_idx, role_name in enumerate(li_col_roles):
                if role_name and c_idx < len(direct_divs) and role_name not in role_divs:
                    role_divs[role_name] = direct_divs[c_idx]

        rank_el = role_divs.get("rank") or li.select_one("div.col_rank")
        bib_el = role_divs.get("bib") or li.select_one("div.col_bib")
        name_el = role_divs.get("name") or li.select_one("div.col_name")
        nsa_el = role_divs.get("nsa") or li.select_one("div.col_nsa")
        if not name_el and not rank_el:
            continue

        rank = _to_int(rank_el.get_text(" ", strip=True) if rank_el else None)
        bib = _to_int(bib_el.get_text(" ", strip=True) if bib_el else None)
        name = re.sub(r"\s+", " ", name_el.get_text(" ", strip=True)) if name_el else ""
        country_raw = nsa_el.get_text(" ", strip=True).upper() if nsa_el else ""
        m_nsa = re.search(r"\b([A-Z]{3})\b", country_raw)
        country = m_nsa.group(1) if m_nsa else country_raw[:3]
        if not name or name.lower() in {"name", "athlete", "competitor"}:
            continue

        # Wyciągnij fis_code wyłącznie z atrybutów data-* (bez zapisywania żadnych href/URL)
        fis_code = li.get("data-fiscode") or li.get("data-id")
        if not fis_code and name_el:
            fis_code = name_el.get("data-fiscode") or name_el.get("data-id")
        if fis_code:
            fis_code = str(fis_code).strip()

        ath = _match_athlete(fis_code, name, country, by_fis, by_name_country)
        if ath:
            if not fis_code and ath.get("fis_code"):
                fis_code = ath["fis_code"]
            if ath.get("name"):
                name = ath["name"]
            if not country and ath.get("country"):
                country = ath["country"]

        dist_el = role_divs.get("dist") or li.select_one("div.col_rounddistance, div.col_dist, div.col_distance")
        dpts_el = role_divs.get("distance_points") or li.select_one("div.distance_points, div.col_dpts, div.col_dist_pts")
        rd_pts_el = role_divs.get("rd_points") or li.select_one("div.col_roundpoints")
        pts_el = role_divs.get("total_points") or li.select_one("div.col_total, div.col_points, div.col_pts")
        speed_el = role_divs.get("speed") or li.select_one("div.col_speed")
        wind_el = role_divs.get("wind") or li.select_one("div.col_wind")
        wcomp_el = role_divs.get("wind_comp") or li.select_one("div.col_wcomp, div.col_wind_comp")
        gate_el = role_divs.get("gate") or li.select_one("div.col_gate")
        gcomp_el = role_divs.get("gate_comp") or li.select_one("div.col_gcomp, div.col_gate_comp")
        jpts_el = role_divs.get("judge_points") or li.select_one("div.col_jpts, div.col_judgepoints")
        status_el = li.select_one("div.col_status")
        round1_el = role_divs.get("round1") or li.select_one("div.round1")

        pts_raw_txt = pts_el.get_text(" ", strip=True) if pts_el else ""
        rank_raw_txt = rank_el.get_text(" ", strip=True) if rank_el else ""
        dist_raw_txt = dist_el.get_text(" ", strip=True) if dist_el else ""
        status_raw_txt = status_el.get_text(" ", strip=True) if status_el else ""

        detected_text_status = ""
        for cand_txt in (status_raw_txt, pts_raw_txt, rank_raw_txt, dist_raw_txt):
            cand_norm = _normalize_entry_status(cand_txt, has_score=False)
            if cand_norm in _UNSCORED_FINAL_STATUSES:
                detected_text_status = cand_norm
                break

        dist_val = _to_float(dist_raw_txt) if not detected_text_status else None
        dpts_val = _to_float(dpts_el.get_text(" ", strip=True) if dpts_el else None)
        rd_pts_val = _to_float(rd_pts_el.get_text(" ", strip=True) if rd_pts_el else None)
        pts_val = _to_float(pts_raw_txt) if not detected_text_status else None
        speed_val = _to_float(speed_el.get_text(" ", strip=True) if speed_el else None)
        wind_val = _to_float(wind_el.get_text(" ", strip=True) if wind_el else None)
        wcomp_val = _to_float(wcomp_el.get_text(" ", strip=True) if wcomp_el else None)
        gate_val = _extract_gate(gate_el.get_text(" ", strip=True) if gate_el else None)
        gcomp_val = _to_float(gcomp_el.get_text(" ", strip=True) if gcomp_el else None)
        jpts_val = _to_float(jpts_el.get_text(" ", strip=True) if jpts_el else None)

        jumps: List[Dict[str, Any]] = []
        has_r1_column = round1_el is not None
        if not detected_text_status and round1_el is not None:
            r1_subs = round1_el.select("div.col_subpoints")
            r1_rk_el = round1_el.select_one("div.col_rank_rd")
            r1_dist = _to_float(r1_subs[0].get_text(" ", strip=True)) if len(r1_subs) >= 1 else None
            r1_pts = _to_float(r1_subs[1].get_text(" ", strip=True)) if len(r1_subs) >= 2 else None
            r1_rk = _to_int(r1_rk_el.get_text(" ", strip=True) if r1_rk_el else None)
            if any(v is not None for v in (r1_dist, r1_pts)):
                jumps.append({
                    "round": 1,
                    "distance": r1_dist,
                    "distance_points": None,
                    "points": r1_pts,
                    "judge_points": None,
                    "judge_scores": [],
                    "rank": r1_rk,
                    "speed": None,
                    "wind": None,
                    "wind_comp": None,
                    "gate": None,
                    "gate_comp": None,
                })

        current_jump_round = 2 if has_r1_column else default_round
        current_jump_pts = rd_pts_val if has_r1_column else (rd_pts_val if rd_pts_val is not None else pts_val)
        has_current_jump_data = (
            any(v is not None for v in (dist_val, dpts_val, rd_pts_val, speed_val, wind_val, wcomp_val, gate_val, gcomp_val, jpts_val))
            or (not has_r1_column and pts_val is not None)
        )
        if not detected_text_status and has_current_jump_data:
            jumps.append({
                "round": current_jump_round,
                "distance": dist_val,
                "distance_points": dpts_val,
                "points": current_jump_pts,
                "judge_points": jpts_val,
                "judge_scores": [],
                "rank": rank if not has_r1_column else None,
                "speed": speed_val,
                "wind": wind_val,
                "wind_comp": wcomp_val,
                "gate": gate_val,
                "gate_comp": gcomp_val,
            })

        status_val = detected_text_status or _normalize_entry_status(
            status_raw_txt,
            has_score=(pts_val is not None or dist_val is not None or bool(jumps)),
        )
        comp_pts = _compute_competition_points(rank, is_competition, is_team, None)

        entries.append({
            "rank": rank,
            "bib": bib,
            "start_order": row_idx,
            "fis_code": fis_code,
            "name": name,
            "country": country,
            "price": ath.get("price") if ath else None,
            "jumps": jumps,
            "total_points": pts_val,
            "competition_points": comp_pts,
            "status": status_val,
        })

    if not entries:
        # Obsługa tabeli HTML (np. results-pda.htm z dynamicznym mapowaniem nagłówków lub kolumnami Rk|Bib|Name|NSA|Pts)
        header_map: Dict[str, int] = {}
        for tr_idx, tr in enumerate(soup.select("table tr"), start=1):
            ths = tr.find_all("th")
            if ths and not tr.find_all("td"):
                for h_idx, th in enumerate(ths):
                    h_low = re.sub(r"\s+", " ", th.get_text(" ", strip=True)).lower()
                    if not h_low:
                        continue
                    if h_low in {"rk", "rank", "pos", "rk."}:
                        header_map["rank"] = h_idx
                    elif "bib" in h_low:
                        header_map["bib"] = h_idx
                    elif "name" in h_low or "athlete" in h_low:
                        header_map["name"] = h_idx
                    elif "nsa" in h_low or "nat" in h_low or "country" in h_low:
                        header_map["nsa"] = h_idx
                    elif "speed" in h_low or "km/h" in h_low:
                        header_map["speed"] = h_idx
                    elif "dist" in h_low and "pts" not in h_low:
                        header_map["dist"] = h_idx
                    elif "total" in h_low or h_low in {"pts", "points"}:
                        header_map["pts"] = h_idx
                continue

            tds = tr.find_all("td")
            if len(tds) < 3:
                continue
            texts = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tds]
            rk_idx = header_map.get("rank", 0)
            bib_idx = header_map.get("bib", 1)
            name_idx = header_map.get("name", 2)
            nsa_idx = header_map.get("nsa", 3)
            pts_idx = header_map.get("pts", len(texts) - 2 if len(texts) >= 6 else 4)
            dist_idx = header_map.get("dist")
            speed_idx = header_map.get("speed")

            rk_raw = texts[rk_idx] if rk_idx < len(texts) else ""
            rk_val = _to_int(rk_raw)
            bib_val = _to_int(texts[bib_idx]) if bib_idx < len(texts) else None
            name_val = texts[name_idx] if name_idx < len(texts) else ""
            if not name_val or name_val.lower() in {"name", "athlete", "competitor", "bib"}:
                continue
            nsa_text = texts[nsa_idx].upper() if nsa_idx < len(texts) else ""
            m_nsa = re.search(r"\b([A-Z]{3})\b", nsa_text)
            country_val = m_nsa.group(1) if m_nsa else nsa_text[:3]

            pts_raw = texts[pts_idx] if pts_idx < len(texts) else ""
            dist_raw = texts[dist_idx] if (dist_idx is not None and dist_idx < len(texts)) else ""
            row_final_status = ""
            for cand_txt in (pts_raw, rk_raw, dist_raw):
                cand_norm = _normalize_entry_status(cand_txt, has_score=False)
                if cand_norm in _UNSCORED_FINAL_STATUSES:
                    row_final_status = cand_norm
                    break

            pts_val = _to_float(pts_raw) if not row_final_status else None
            dist_val = _to_float(dist_raw) if (not row_final_status and dist_raw) else None
            speed_val = _to_float(texts[speed_idx]) if (speed_idx is not None and speed_idx < len(texts)) else None

            ath = _match_athlete(None, name_val, country_val, by_fis, by_name_country)
            fis_code = ath.get("fis_code") if ath else None
            if ath and ath.get("name"):
                name_val = ath["name"]
            if ath and not country_val and ath.get("country"):
                country_val = ath["country"]

            default_rnd = _to_int(round_code) or round_code or 1
            jumps_list: List[Dict[str, Any]] = []
            if not row_final_status and any(v is not None for v in (dist_val, pts_val, speed_val)):
                jumps_list.append({
                    "round": default_rnd,
                    "distance": dist_val,
                    "points": pts_val,
                    "rank": rk_val,
                    "speed": speed_val,
                    "wind": None,
                    "wind_comp": None,
                    "gate": None,
                    "gate_comp": None,
                })

            entries.append({
                "rank": rk_val if not row_final_status else None,
                "bib": bib_val,
                "start_order": tr_idx,
                "fis_code": fis_code,
                "name": name_val,
                "country": country_val,
                "price": ath.get("price") if ath else None,
                "jumps": jumps_list,
                "total_points": pts_val,
                "competition_points": _compute_competition_points(rk_val, is_competition, is_team, None) if not row_final_status else None,
                "status": row_final_status or ("OK" if (pts_val is not None or dist_val is not None) else ""),
            })

    _recompute_live_rankings(
        entries,
        is_competition=is_competition,
        is_team=is_team,
        discipline=None,
        round_code=round_code,
    )

    return _sort_entries(entries)


async def _fetch_primary_snapshot(
    client: httpx.AsyncClient,
    codex: str,
    by_fis: Dict[str, Dict[str, Any]],
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]],
    session_doc: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    url = _build_url(settings.LIVE_PRIMARY_URL_TEMPLATE, codex, sector_lower="jp")
    if not url:
        return None
    try:
        resp = await client.get(url, timeout=_PRIMARY_TIMEOUT)
        if resp.status_code != 200:
            logger.warning("LIVE primary HTTP %s (codex=%s)", resp.status_code, codex)
            return None
        payload = resp.json()
    except Exception as exc:
        logger.warning("LIVE primary error %s (codex=%s)", type(exc).__name__, codex)
        return None

    return _parse_primary_json(payload, codex, by_fis, by_name_country, session_doc)


def _extract_hosts_from_server_list(payload: Any) -> List[str]:
    hosts: List[str] = []

    def _add_host(raw_val: str) -> None:
        val = raw_val.strip().rstrip("/")
        if not val or any(ch.isspace() for ch in val):
            return
        if not val.startswith(("https://", "http://")):
            if "." in val and re.fullmatch(r"[A-Za-z0-9.-]+(?::\d+)?", val):
                val = f"https://{val}"
            else:
                return
        if val not in hosts:
            hosts.append(val)

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            _add_host(node)
        elif isinstance(node, dict):
            for key in ("url", "host", "server", "baseUrl", "base_url", "src"):
                v = node.get(key)
                if isinstance(v, str):
                    _walk(v)
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    return hosts[:3]


async def _resolve_fis_live_mobile_bases(
    client: httpx.AsyncClient,
    codex: str,
    sector_lower: str = "jp",
) -> List[str]:
    norm_codex = _normalize_codex(codex)
    if not norm_codex:
        return []
    codex_pad4 = f"{int(norm_codex):04d}"

    hosts = _FIS_LIVE_SERVERS_CACHE.get("hosts")
    if hosts is None:
        hosts = []
        try:
            resp = await client.get(
                "https://live.fis-ski.com/general/serverList.json",
                timeout=_FALLBACK_TIMEOUT,
            )
            if resp.status_code == 200:
                hosts = _extract_hosts_from_server_list(resp.json())
        except Exception as exc:
            logger.debug("FIS serverList.json fetch error: %s", type(exc).__name__)
        _FIS_LIVE_SERVERS_CACHE["hosts"] = hosts

    return [f"{h}/{ 'mobile' }/{sector_lower.lower()}-{codex_pad4}" for h in hosts if h]


async def _fetch_fis_pda_direct_fragments(
    client: httpx.AsyncClient,
    codex: str,
    sector_lower: str = "jp",
) -> Tuple[Dict[str, Any], str]:
    """
    Pobiera bezpośrednie fragmenty z aktywnego serwera danych FIS (live.xml, round-header.htm,
    msg-pda.htm, results-pda-99.htm / startlist-pda.htm), których używa results-pda.htm w przeglądarce.
    """
    bases = await _resolve_fis_live_mobile_bases(client, codex, sector_lower=sector_lower)
    status_info: Dict[str, Any] = {
        "round_code": None,
        "status_label": None,
        "messages": [],
        "event_place": None,
        "date": None,
        "time": None,
    }
    if not bases:
        return status_info, ""

    ts = int(time.time())
    for base in bases:
        async def _safe_text(rel: str) -> str:
            try:
                r = await client.get(f"{base}/{rel}?t={ts}", timeout=_FALLBACK_TIMEOUT)
                return r.text if r.status_code == 200 else ""
            except Exception:
                return ""

        live_xml, round_hdr, msg_htm, results_htm, judges_htm = await asyncio.gather(
            _safe_text("live.xml"),
            _safe_text("round-header.htm"),
            _safe_text("msg-pda.htm"),
            _safe_text("results-pda-99.htm"),
            _safe_text("results-pda-judgetotal.htm"),
        )
        if not results_htm or ("<tr" not in results_htm.lower() and "<li" not in results_htm.lower()):
            startlist_htm = await _safe_text("startlist-pda.htm")
            if startlist_htm and ("<tr" in startlist_htm.lower() or "<li" in startlist_htm.lower()):
                results_htm = startlist_htm

        if live_xml:
            status_info = _parse_fallback_status_xml(live_xml)
        if round_hdr and not status_info.get("round_code"):
            status_info["round_code"] = _extract_round_code_from_html(round_hdr)
        if msg_htm:
            msg_soup = BeautifulSoup(msg_htm, "html.parser")
            msg_clean = re.sub(r"\s+", " ", msg_soup.get_text(" ", strip=True)).strip()
            if msg_clean:
                if not status_info.get("status_label"):
                    status_info["status_label"] = _extract_status_label_from_html(msg_htm) or msg_clean[:100]
                if msg_clean not in status_info["messages"]:
                    status_info["messages"].append(msg_clean)
        if judges_htm and "<li" in judges_htm.lower():
            status_info["_judges_html"] = judges_htm

        if results_htm or status_info.get("round_code") or status_info.get("status_label"):
            return status_info, results_htm

    return status_info, ""


async def _fetch_fallback_snapshot(
    client: httpx.AsyncClient,
    codex: str,
    by_fis: Dict[str, Dict[str, Any]],
    by_name_country: Dict[Tuple[str, str], Dict[str, Any]],
    session_doc: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    status_url = _build_url(settings.LIVE_FALLBACK_STATUS_URL_TEMPLATE, codex, sector_lower="jp")
    html_url = _build_url(settings.LIVE_FALLBACK_URL_TEMPLATE, codex, sector_lower="jp")

    status_info: Dict[str, Any] = {
        "round_code": None,
        "status_label": None,
        "messages": [],
        "event_place": None,
        "date": None,
        "time": None,
    }
    html_text = ""

    # Jeśli fallback HTML wskazuje bezpośrednio na results-pda.htm (szkielet JS), od razu pobierz czyste dane PDA z FIS serverList
    is_js_shell_url = bool(html_url and "results-pda.htm" in html_url.lower())
    if status_url or (html_url and not is_js_shell_url):
        async def _get_status() -> None:
            nonlocal status_info
            if not status_url:
                return
            try:
                resp = await client.get(status_url, timeout=_FALLBACK_TIMEOUT)
                if resp.status_code == 200:
                    status_info = _parse_fallback_status_xml(resp.text)
                else:
                    logger.warning("LIVE fallback status HTTP %s (codex=%s)", resp.status_code, codex)
            except Exception as exc:
                logger.warning("LIVE fallback status error %s (codex=%s)", type(exc).__name__, codex)

        async def _get_html() -> None:
            nonlocal html_text
            if not html_url or is_js_shell_url:
                return
            try:
                resp = await client.get(html_url, timeout=_FALLBACK_TIMEOUT)
                if resp.status_code == 200:
                    html_text = resp.text
                else:
                    logger.warning("LIVE fallback HTML HTTP %s (codex=%s)", resp.status_code, codex)
            except Exception as exc:
                logger.warning("LIVE fallback HTML error %s (codex=%s)", type(exc).__name__, codex)

        await asyncio.gather(_get_status(), _get_html())

    # Jeśli fallback HTML nie miał jawnego status_label ani round_code (np. zwrócił samą tabelę bez komunikatu zakończenia),
    # dociągnij lekkie fragmenty FIS PDA (live.xml, msg-pda.htm, judgetotal), żeby nie zgubić 'completed' i not sędziów.
    needs_fis_html = not html_text or ("<tr" not in html_text.lower() and "<li" not in html_text.lower())
    needs_fis_status = not status_info.get("status_label") or not status_info.get("round_code")
    if settings.LIVE_ENABLED and (needs_fis_html or needs_fis_status):
        fis_status, fis_html = await _fetch_fis_pda_direct_fragments(client, codex, sector_lower="jp")
        if fis_html or fis_status.get("round_code") or fis_status.get("status_label") or fis_status.get("_judges_html"):
            if not status_info.get("round_code") and fis_status.get("round_code"):
                status_info["round_code"] = fis_status["round_code"]
            if fis_status.get("status_label"):
                status_info["status_label"] = fis_status["status_label"]
            for m in fis_status.get("messages") or []:
                if m not in status_info["messages"]:
                    status_info["messages"].append(m)
            if fis_status.get("_judges_html") and not status_info.get("_judges_html"):
                status_info["_judges_html"] = fis_status["_judges_html"]
            if fis_html and (needs_fis_html or "col_subpoints" in fis_html.lower()):
                html_text = fis_html

    if not html_text and not status_info.get("round_code") and not status_info.get("status_label") and not status_info.get("messages"):
        return None

    is_team = bool(session_doc and str(session_doc.get("type") or "").upper() == "TEAM")
    raceinfo = {
        "discipline": session_doc.get("title") if session_doc else None,
        "mvalue": None,
        "gender": session_doc.get("gender") if session_doc else None,
        "team": is_team,
        "judges": [],
    }
    round_code = status_info.get("round_code") or _extract_round_code_from_html(html_text)
    status_label = status_info.get("status_label") or _extract_status_label_from_html(html_text)
    is_competition = _is_competition_context(session_doc, round_code, raceinfo)

    judges_html = str(status_info.pop("_judges_html", "") or "")

    entries = _parse_fallback_html_results(
        html_text=html_text,
        by_fis=by_fis,
        by_name_country=by_name_country,
        is_competition=is_competition,
        is_team=is_team,
        round_code=round_code,
    )
    if judges_html and entries:
        _merge_fis_judgetotal(entries, judges_html, by_fis, by_name_country)
    if not entries and not status_info.get("round_code") and not status_info.get("status_label") and not status_info.get("messages"):
        return None

    has_session_jumps = any(
        entry.get("total_points") is not None
        or any(
            isinstance(j, dict) and (j.get("distance") is not None or j.get("points") is not None)
            for j in (entry.get("jumps") or [])
        )
        for entry in entries
    )

    state = _derive_state(
        round_code=round_code,
        status_label=status_label,
        entries=entries,
        current_jumper=None,
        messages=status_info.get("messages") or [],
        startlist_count=len(entries),
        has_active_session_window=session_doc is not None,
    )
    if not has_session_jumps and state == "LIVE":
        state = "STARTING_SOON"

    if (
        state == "LIVE"
        and has_session_jumps
        and len(entries) >= 5
        and _are_all_active_entries_done(
            entries=entries,
            startlist_count=len(entries),
            is_competition=is_competition,
            round_code=round_code,
        )
    ):
        state = "FINISHED"

    if state == "FINISHED":
        for entry in entries:
            if (
                not entry.get("eliminated")
                and entry.get("total_points") is None
                and not entry.get("jumps")
                and not str(entry.get("status") or "").strip()
            ):
                entry["status"] = "DNS"

    next_jumper = None
    if not has_session_jumps and entries:
        first_scheduled = entries[0]
        next_jumper = _sanitize_for_output({
            "bib": first_scheduled.get("bib"),
            "fis_code": first_scheduled.get("fis_code"),
            "name": first_scheduled.get("name"),
            "country": first_scheduled.get("country"),
            "price": first_scheduled.get("price"),
        })

    return {
        "enabled": True,
        "state": state,
        "session_id": str(session_doc.get("_id")) if session_doc else None,
        "codex": _normalize_codex(codex),
        "event_place": status_info.get("event_place") or (session_doc.get("event_place") if session_doc else None),
        "date": status_info.get("date") or (str(session_doc.get("date") or "")[:10] if session_doc and session_doc.get("date") else None),
        "time": status_info.get("time") or (str(session_doc.get("time") or "") if session_doc and session_doc.get("time") else None),
        "round_code": round_code,
        "status_label": status_label,
        "available_states": [],
        "messages": status_info.get("messages") or [],
        "current_jumper": None,
        "next_jumper": next_jumper,
        "has_session_jumps": has_session_jumps,
        "startlist_count": len(entries),
        "raceinfo": raceinfo,
        "entries": entries,
        "updated_at": datetime.datetime.now(WARSAW_TZ).isoformat(),
        "source_used": "fallback",
    }


def _attach_session_context(snapshot: Dict[str, Any], session_doc: Optional[Dict[str, Any]], codex: str) -> Dict[str, Any]:
    out = copy.deepcopy(snapshot)
    out["codex"] = _normalize_codex(codex)
    if session_doc:
        out["session_id"] = str(session_doc.get("_id"))
        if not out.get("event_place"):
            out["event_place"] = session_doc.get("event_place")
        if not out.get("date") and session_doc.get("date"):
            out["date"] = str(session_doc.get("date"))[:10]
        if not out.get("time") and session_doc.get("time"):
            out["time"] = str(session_doc.get("time"))
        raceinfo = out.get("raceinfo") or {}
        is_comp = _is_competition_context(session_doc, out.get("round_code"), raceinfo)
        is_team = bool(raceinfo.get("team") or str(session_doc.get("type") or "").upper() == "TEAM")
        disc = raceinfo.get("discipline")
        ko_mode_val = _recompute_live_rankings(
            out.get("entries") or [],
            is_competition=is_comp,
            is_team=is_team,
            discipline=disc,
            round_code=out.get("round_code"),
            r1_cache_entries=_R1_ENTRIES_CACHE.get(out["codex"]) if out.get("codex") else None,
            session_doc=session_doc,
            status_label=out.get("status_label"),
            messages=out.get("messages"),
            state=out.get("state"),
        )
        out["ko_mode"] = ko_mode_val
        out["entries"] = _sort_entries(out.get("entries") or [])
    return out


def _entry_identity_keys(entry: Dict[str, Any]) -> Tuple[Optional[str], Optional[int], str]:
    fc = str(entry.get("fis_code")).strip() if entry.get("fis_code") is not None and str(entry.get("fis_code")).strip() else None
    bib = _to_int(entry.get("bib"))
    name = re.sub(r"\s+", " ", str(entry.get("name") or "").strip().lower())
    return (fc, bib, name)


def _merge_r1_and_r2_entries(
    codex: str,
    snapshot: Dict[str, Any],
    session_doc: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Zachowuje w pamięci 50 skoczków z 1. serii i w trakcie 2. serii (gdy źródło wysyła tylko Top 30)
    dopisuje brakujących (odpadłych po 1. serii) z oznaczeniem `eliminated=True`, aby cały konkurs
    był widoczny spójnie w jednym oknie.
    """
    entries = snapshot.get("entries")
    if not isinstance(entries, list) or not entries:
        return snapshot

    rc_low = str(snapshot.get("round_code") or "").strip().lower()
    if rc_low in _TRAINING_ROUND_CODES or rc_low in {"q", "q1", "qua", "qualification"}:
        return snapshot
    if session_doc and _normalize_session_type(session_doc) in (_TRAINING_SESSION_TYPES | {"QUA", "QUALIFICATION"}):
        return snapshot

    has_jumps = bool(snapshot.get("has_session_jumps")) or any(
        e.get("total_points") is not None or bool(e.get("jumps")) for e in entries if isinstance(e, dict)
    )

    if (rc_low in {"r1", "1"} or (rc_low == "" and len(entries) > 35)) and has_jumps:
        snapshot_entries = [copy.deepcopy(e) for e in entries if isinstance(e, dict)]
        for e in snapshot_entries:
            e["eliminated"] = False
        _R1_ENTRIES_CACHE[codex] = snapshot_entries
        snapshot["entries"] = snapshot_entries
        return snapshot

    if rc_low in {"r2", "2", "official", "final"} and len(entries) <= 35:
        r1_entries = _R1_ENTRIES_CACHE.get(codex)
        if not r1_entries:
            return snapshot

        r1_by_fis: Dict[str, Dict[str, Any]] = {}
        r1_by_bib: Dict[int, Dict[str, Any]] = {}
        r1_by_name: Dict[str, Dict[str, Any]] = {}
        for r1_e in r1_entries:
            fc, bib, nm = _entry_identity_keys(r1_e)
            if fc:
                r1_by_fis[fc] = r1_e
            if bib is not None:
                r1_by_bib[bib] = r1_e
            if nm:
                r1_by_name[nm] = r1_e

        seen_fis = set()
        seen_bib = set()
        seen_name = set()
        merged_active: List[Dict[str, Any]] = []

        leader_pts: Optional[float] = None
        for cur in entries:
            if not isinstance(cur, dict):
                continue
            cur_copy = copy.deepcopy(cur)
            cur_copy["eliminated"] = False
            fc, bib, nm = _entry_identity_keys(cur_copy)
            if fc:
                seen_fis.add(fc)
            if bib is not None:
                seen_bib.add(bib)
            if nm:
                seen_name.add(nm)

            # Jeśli wpis z R2 ma tylko 1 skok (np. fallback HTML), doklej 1. skok z cache R1
            r1_match = (r1_by_fis.get(fc) if fc else None) or (r1_by_bib.get(bib) if bib is not None else None) or (r1_by_name.get(nm) if nm else None)
            cur_jumps = cur_copy.get("jumps") if isinstance(cur_copy.get("jumps"), list) else []
            if r1_match and len(cur_jumps) == 1:
                j0 = cur_jumps[0]
                if str(j0.get("round") or "") in {"2", "r2"} and r1_match.get("jumps"):
                    r1_j0 = copy.deepcopy(r1_match["jumps"][0])
                    r1_j0.setdefault("round", 1)
                    cur_copy["jumps"] = [r1_j0, j0]

            tp = cur_copy.get("total_points")
            if isinstance(tp, (int, float)):
                if leader_pts is None or float(tp) > leader_pts:
                    leader_pts = float(tp)
            merged_active.append(cur_copy)

        eliminated_rows: List[Dict[str, Any]] = []
        for r1_e in r1_entries:
            fc, bib, nm = _entry_identity_keys(r1_e)
            if (fc and fc in seen_fis) or (bib is not None and bib in seen_bib) or (nm and nm in seen_name):
                continue
            elim = copy.deepcopy(r1_e)
            elim["eliminated"] = True
            elim["competition_points"] = None
            tp = elim.get("total_points")
            if leader_pts is not None and isinstance(tp, (int, float)):
                elim["diff_points"] = round(float(tp) - leader_pts, 2)
            eliminated_rows.append(elim)

        eliminated_rows.sort(
            key=lambda e: (
                0 if isinstance(e.get("rank"), int) and e["rank"] > 0 else 1,
                e.get("rank") or 9999,
                -(e.get("total_points") or 0.0),
                e.get("bib") or 9999,
            )
        )
        snapshot["entries"] = merged_active + eliminated_rows
        raceinfo = snapshot.get("raceinfo") or {}
        is_comp = _is_competition_context(session_doc, snapshot.get("round_code"), raceinfo)
        is_team = bool(raceinfo.get("team") or (session_doc and str(session_doc.get("type") or "").upper() == "TEAM"))
        ko_mode_val = _recompute_live_rankings(
            snapshot["entries"],
            is_competition=is_comp,
            is_team=is_team,
            discipline=raceinfo.get("discipline"),
            round_code=snapshot.get("round_code"),
            r1_cache_entries=r1_entries,
            session_doc=session_doc,
            status_label=snapshot.get("status_label"),
            messages=snapshot.get("messages"),
            state=snapshot.get("state"),
        )
        snapshot["ko_mode"] = ko_mode_val
        snapshot["entries"] = _sort_entries(snapshot["entries"])
        snapshot["startlist_count"] = max(int(snapshot.get("startlist_count") or 0), len(snapshot["entries"]))
    return snapshot


def _confront_primary_and_fallback(
    primary: Optional[Dict[str, Any]],
    fallback: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if primary is None:
        return fallback
    if fallback is None:
        return primary
    p_entries = primary.get("entries") or []
    f_entries = fallback.get("entries") or []
    p_has_jumps = bool(primary.get("has_session_jumps"))
    f_has_jumps = bool(fallback.get("has_session_jumps"))

    if (f_has_jumps and not p_has_jumps) or (
        fallback.get("state") == "LIVE" and primary.get("state") != "LIVE" and f_entries
    ):
        chosen = copy.deepcopy(fallback)
        if not chosen.get("messages") and primary.get("messages"):
            chosen["messages"] = copy.deepcopy(primary["messages"])
        if not chosen.get("next_jumper") and primary.get("next_jumper"):
            chosen["next_jumper"] = copy.deepcopy(primary["next_jumper"])
        if not chosen.get("round_code") and primary.get("round_code"):
            chosen["round_code"] = primary["round_code"]
        return chosen

    if not p_entries and f_entries:
        merged = copy.deepcopy(primary)
        merged["entries"] = copy.deepcopy(f_entries)
        merged["startlist_count"] = max(int(primary.get("startlist_count") or 0), len(f_entries))
        if not merged.get("next_jumper") and fallback.get("next_jumper"):
            merged["next_jumper"] = copy.deepcopy(fallback["next_jumper"])
        if not merged.get("has_session_jumps") and fallback.get("has_session_jumps"):
            merged["has_session_jumps"] = fallback["has_session_jumps"]
        if not merged.get("round_code") and fallback.get("round_code"):
            merged["round_code"] = fallback["round_code"]
        if not merged.get("status_label") and fallback.get("status_label"):
            merged["status_label"] = fallback["status_label"]
        return _enrich_snapshot_from_fallback(merged, fallback)

    if fallback.get("state") == "FINISHED" and primary.get("state") != "FINISHED":
        p_rc = str(primary.get("round_code") or "").strip().lower()
        f_rc = str(fallback.get("round_code") or "").strip().lower()
        if f_rc and p_rc and f_rc != p_rc and f_has_jumps:
            return copy.deepcopy(fallback)
        merged = copy.deepcopy(primary)
        merged["state"] = "FINISHED"
        merged["current_jumper"] = None
        merged["next_jumper"] = None
        if fallback.get("round_code") and not merged.get("round_code"):
            merged["round_code"] = fallback["round_code"]
        if fallback.get("status_label"):
            merged["status_label"] = fallback["status_label"]
        for entry in merged.get("entries") or []:
            if (
                isinstance(entry, dict)
                and not entry.get("eliminated")
                and entry.get("total_points") is None
                and not entry.get("jumps")
                and not str(entry.get("status") or "").strip()
            ):
                entry["status"] = "DNS"
        return _enrich_snapshot_from_fallback(merged, fallback)

    return _enrich_snapshot_from_fallback(primary, fallback)


def _enrich_snapshot_from_fallback(
    primary: Dict[str, Any],
    fallback: Dict[str, Any],
) -> Dict[str, Any]:
    """Uzupełnia brakującą telemetrię / dystanse / noty w primary danymi z fallbacku dla tej samej rundy."""
    p_entries = primary.get("entries") or []
    f_entries = fallback.get("entries") or []
    if not p_entries or not f_entries:
        return primary

    p_rc = str(primary.get("round_code") or "").strip().lower()
    f_rc = str(fallback.get("round_code") or "").strip().lower()
    if p_rc and f_rc and p_rc != f_rc:
        return primary

    f_by_fis: Dict[str, Dict[str, Any]] = {}
    f_by_bib: Dict[int, Dict[str, Any]] = {}
    f_by_name: Dict[str, Dict[str, Any]] = {}
    for fe in f_entries:
        if not isinstance(fe, dict):
            continue
        fc, bb, nm = _entry_identity_keys(fe)
        if fc:
            f_by_fis[fc] = fe
        if bb is not None:
            f_by_bib[bb] = fe
        if nm:
            f_by_name[nm] = fe

    out = copy.deepcopy(primary)
    jump_fields = (
        "distance",
        "distance_points",
        "points",
        "judge_points",
        "speed",
        "wind",
        "wind_comp",
        "gate",
        "gate_comp",
        "rank",
    )
    for pe in out.get("entries") or []:
        if not isinstance(pe, dict):
            continue
        fc, bb, nm = _entry_identity_keys(pe)
        fe = (
            (f_by_fis.get(fc) if fc else None)
            or (f_by_bib.get(bb) if bb is not None else None)
            or (f_by_name.get(nm) if nm else None)
        )
        if not fe:
            continue
        f_jumps = fe.get("jumps") if isinstance(fe.get("jumps"), list) else []
        if not f_jumps:
            continue
        p_jumps = pe.get("jumps") if isinstance(pe.get("jumps"), list) else []
        if not p_jumps:
            pe["jumps"] = copy.deepcopy(f_jumps)
            continue
        for idx, fj in enumerate(f_jumps):
            if not isinstance(fj, dict):
                continue
            if idx < len(p_jumps) and isinstance(p_jumps[idx], dict):
                pj = p_jumps[idx]
                for key in jump_fields:
                    if pj.get(key) is None and fj.get(key) is not None:
                        pj[key] = fj[key]
                if not pj.get("judge_scores") and fj.get("judge_scores"):
                    pj["judge_scores"] = copy.deepcopy(fj["judge_scores"])
            elif idx >= len(p_jumps):
                p_jumps.append(copy.deepcopy(fj))

    if any(
        isinstance(e, dict)
        and (
            e.get("total_points") is not None
            or any(
                isinstance(j, dict) and (j.get("distance") is not None or j.get("points") is not None)
                for j in (e.get("jumps") or [])
            )
        )
        for e in (out.get("entries") or [])
    ):
        out["has_session_jumps"] = True

    if out.get("has_session_jumps") and out.get("entries"):
        out["next_jumper"] = _resolve_pending_next_jumper(
            entries=out["entries"],
            current_next=out.get("next_jumper"),
            current_jumper=out.get("current_jumper"),
        )
        if fallback.get("state") == "FINISHED":
            out["state"] = "FINISHED"
            out["current_jumper"] = None
            out["next_jumper"] = None
            if fallback.get("status_label") and not out.get("status_label"):
                out["status_label"] = fallback["status_label"]

    return out


async def _fetch_live_snapshot_uncached(db, codex: str, session_doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    by_fis, by_name_country = await _get_athletes_lookup(db)
    async with httpx.AsyncClient(headers=DEFAULT_HEADERS, follow_redirects=True) as client:
        primary, fallback = await asyncio.gather(
            _fetch_primary_snapshot(client, codex, by_fis, by_name_country, session_doc),
            _fetch_fallback_snapshot(client, codex, by_fis, by_name_country, session_doc),
        )
        chosen = _confront_primary_and_fallback(primary, fallback)
        if chosen is not None:
            return _merge_r1_and_r2_entries(codex, chosen, session_doc)

    return _empty_snapshot(
        enabled=True,
        session_doc=session_doc,
        codex=codex,
        state="STARTING_SOON" if session_doc else "IDLE",
        source_used="none",
    )


# ==========================================
# PUBLICZNE API SERWISU
# ==========================================
async def _fetch_event_sessions_for_live(
    db,
    selected_session: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Zwraca listę wszystkich nieodwołanych sesji z tego samego eventu / weekendu (osobno każda sesja)."""
    if db is None or not selected_session:
        return []
    event_id = str(selected_session.get("event_id") or "").strip()
    event_place = str(selected_session.get("event_place") or "").strip()
    sel_date_str = str(selected_session.get("date") or "")[:10]
    query: Dict[str, Any] = {"is_cancelled": {"$ne": True}}
    if event_id:
        query["event_id"] = event_id
    elif event_place and sel_date_str:
        try:
            d0 = datetime.date.fromisoformat(sel_date_str)
            query["event_place"] = event_place
            query["date"] = {
                "$gte": (d0 - datetime.timedelta(days=2)).isoformat(),
                "$lte": (d0 + datetime.timedelta(days=2)).isoformat(),
            }
        except ValueError:
            return []
    else:
        return []

    docs = await db["sessions"].find(
        query,
        {
            "_id": 1,
            "event_place": 1,
            "title": 1,
            "session_type": 1,
            "date": 1,
            "time": 1,
            "codex": 1,
            "results_status": 1,
            "results_data.results": 1,
        },
    ).sort([("date", 1), ("time", 1), ("_id", 1)]).to_list(length=30)

    out: List[Dict[str, Any]] = []
    for d in docs:
        res_list = (d.get("results_data") or {}).get("results") or []
        out.append({
            "id": str(d["_id"]),
            "event_place": d.get("event_place"),
            "title": d.get("title"),
            "session_type": _normalize_session_type(d),
            "date": str(d.get("date") or "")[:10] or None,
            "time": str(d.get("time") or "").strip() or None,
            "codex": _normalize_codex(d.get("codex")),
            "has_results": isinstance(res_list, list) and len(res_list) > 0,
            "results_status": d.get("results_status"),
        })
    return out


def evaluate_live_finish_eligibility(
    snapshot: Optional[Dict[str, Any]],
    session_doc: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Rygorystyczna walidacja przed zakończeniem sesji LIVE:
    - musi istnieć lista startowa zawodników (`entries`),
    - sesja musi się już rozpocząć (nie przed godziną startu i musi mieć oddane skoki),
    - wszyscy zawodnicy z listy aktywnej w bieżącej fazie muszą mieć ukończone skoki.
    """
    if not isinstance(snapshot, dict) or snapshot.get("enabled") is False:
        return False, "Moduł LIVE jest wyłączony lub brak aktywnego podglądu."

    entries = snapshot.get("entries")
    if not isinstance(entries, list) or len(entries) == 0:
        return False, "Nie można zakończyć sesji, która nie ma listy zawodników."

    has_jumps = bool(snapshot.get("has_session_jumps")) or any(
        (isinstance(e, dict) and (
            e.get("total_points") is not None
            or any(
                isinstance(j, dict) and (j.get("distance") is not None or j.get("points") is not None)
                for j in (e.get("jumps") or [])
            )
        ))
        for e in entries
    )

    if not has_jumps:
        start_dt = parse_session_start_dt(session_doc) if session_doc else None
        now_pl = datetime.datetime.now(WARSAW_TZ)
        if start_dt and now_pl < start_dt:
            return False, "Nie można zakończyć sesji przed jej rozpoczęciem."
        return False, "Nie można zakończyć sesji przed rozpoczęciem skoków."

    state = str(snapshot.get("state") or "").strip().upper()
    round_code = str(snapshot.get("round_code") or "").strip().lower()
    status_label_low = str(snapshot.get("status_label") or "").strip().lower()

    is_explicit_finish = (
        state == "FINISHED"
        or round_code in {"official", "final"}
        or any(tok in status_label_low for tok in _COMPLETED_ONLY_TOKENS)
    )

    if is_explicit_finish and not _is_jumper_on_bar(snapshot.get("current_jumper")):
        return True, None

    if _is_jumper_on_bar(snapshot.get("current_jumper")):
        return False, "Nie można zakończyć sesji w trakcie skoku zawodnika."

    active_entries = [e for e in entries if isinstance(e, dict) and not e.get("eliminated")]
    if not active_entries:
        active_entries = [e for e in entries if isinstance(e, dict)]

    # Dla zawodów dwuseryjnych (COMPETITION), dopóki nie są oficjalnie zakończone:
    stype = _normalize_session_type(session_doc) if session_doc else ""
    is_two_round_comp = (
        stype == "COMPETITION"
        and _is_competition_context(session_doc, round_code, snapshot.get("raceinfo") or {})
    )
    if is_two_round_comp:
        if round_code in {"r1", "1"}:
            return False, "Nie można zakończyć konkursu przed zakończeniem 2. serii."
        if round_code in {"r2", "2"}:
            if len(active_entries) <= 35:
                for entry in active_entries:
                    status_up = str(entry.get("status") or "").strip().upper()
                    jumps = entry.get("jumps") if isinstance(entry.get("jumps"), list) else []
                    if status_up not in _UNSCORED_FINAL_STATUSES and len(jumps) < 2:
                        return False, "Nie można zakończyć sesji przed zakończeniem wszystkich skoków zawodników z listy."
            else:
                finalists = [
                    e for e in active_entries
                    if (
                        (isinstance(e.get("jumps"), list) and len(e["jumps"]) >= 2)
                        or (isinstance(e.get("rank"), int) and e["rank"] <= 30)
                    )
                ]
                if not finalists or (len(finalists) < min(30, len(active_entries)) and snapshot.get("next_jumper") is not None):
                    return False, "Nie można zakończyć sesji przed zakończeniem wszystkich skoków zawodników z listy."
                for entry in finalists:
                    status_up = str(entry.get("status") or "").strip().upper()
                    jumps = entry.get("jumps") if isinstance(entry.get("jumps"), list) else []
                    if status_up not in _UNSCORED_FINAL_STATUSES and len(jumps) < 2:
                        return False, "Nie można zakończyć sesji przed zakończeniem wszystkich skoków zawodników z listy."
            if snapshot.get("next_jumper") is not None:
                return False, "Nie można zakończyć sesji przed zakończeniem wszystkich skoków zawodników z listy."
            return True, None

    for entry in active_entries:
        if not _is_entry_completed(entry):
            return False, "Nie można zakończyć sesji przed zakończeniem wszystkich skoków zawodników z listy."

    return True, None


async def _maybe_auto_finalize_completed_live_session(
    db,
    session_doc: Optional[Dict[str, Any]],
    snapshot: Optional[Dict[str, Any]],
    codex_override: Optional[str] = None,
) -> Optional[str]:
    """
    Automatycznie zamyka i zapisuje sesję LIVE jako PROVISIONAL, gdy FIS oznaczył zawody jako
    zakończone (np. `Competition completed` / `Official`), dzięki czemu w zakładce Sesje od razu
    pojawiają się wstępne wyniki do czasu ich oficjalnej aktualizacji.
    Zwraca zapisane `session_id` (lub None, gdy nie wykonano zapisu).
    """
    if db is None or not session_doc or codex_override or not isinstance(snapshot, dict):
        return None
    state_up = str(snapshot.get("state") or "").strip().upper()
    rc_low = str(snapshot.get("round_code") or "").strip().lower()
    lbl_low = str(snapshot.get("status_label") or "").strip().lower()
    explicit_done = (
        state_up == "FINISHED"
        or rc_low in {"official", "final"}
        or any(tok in lbl_low for tok in _COMPLETED_ONLY_TOKENS)
        or _has_explicit_completion_message(snapshot.get("messages"))
    )
    if not explicit_done or not is_live_session_complete(snapshot):
        return None

    sid = str(session_doc.get("_id") or "").strip()
    if not sid or sid in _AUTO_FINALIZE_IN_FLIGHT:
        return None

    _AUTO_FINALIZE_IN_FLIGHT.add(sid)
    try:
        res = await persist_live_session_provisional(db, session_doc, snapshot)
        if res.get("saved") or res.get("status") in {"skipped_official", "skipped_non_live_provisional", "unchanged"}:
            codex_val = _normalize_codex(snapshot.get("codex") or session_doc.get("codex"))
            if codex_val:
                _R1_ENTRIES_CACHE.pop(codex_val, None)
            _get_live_cache().clear()
            _LIVE_STATUS_CACHE.clear()
            return str(res.get("session_id") or sid)
    except Exception as exc:
        logger.warning("Auto-finalize LIVE sesji %s nie powiódł się: %s", sid, type(exc).__name__)
    finally:
        _AUTO_FINALIZE_IN_FLIGHT.discard(sid)
    return None


def _is_probe_worthy_snapshot(snapshot: Optional[Dict[str, Any]]) -> bool:
    """Sprawdza, czy snapshot z miękkiego okna (np. Seria próbna / Trening przed konkursem) ma już aktywne dane LIVE."""
    if not isinstance(snapshot, dict):
        return False
    if snapshot.get("source_used") == "none":
        return False
    if _is_source_finished(snapshot):
        return False
    if str(snapshot.get("state") or "").strip().upper() == "LIVE":
        return True
    if snapshot.get("has_session_jumps"):
        return True
    if snapshot.get("entries"):
        return True
    rc = str(snapshot.get("round_code") or "").strip().lower()
    return rc in _ACTIVE_ROUND_CODES and bool(snapshot.get("current_jumper") or snapshot.get("messages"))


async def _get_or_fetch_cached_snapshot(
    db,
    codex: str,
    session_doc: Optional[Dict[str, Any]],
    category: str = "WC",
) -> Dict[str, Any]:
    cache = _get_live_cache()
    cache_key = _snapshot_cache_key(category, codex)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    lock = _get_codex_lock(cache_key)
    async with lock:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        snap = await _fetch_live_snapshot_uncached(db, codex, session_doc)
        cache[cache_key] = snap
        return snap


def _get_session_exact_start_dt(
    session_doc: Optional[Dict[str, Any]],
    summary: Optional[Dict[str, Any]] = None,
) -> Optional[datetime.datetime]:
    """
    Wyznacza dokładną godzinę startu sesji (godzina 0 w strefie Europe/Warsaw).
    Gdy godzina nie jest jeszcze podana w bazie/harmonogramie, zwraca początek dnia wyłącznie
    dla dat ściśle przyszłych (nie przyjmuje sztucznie 12:00 w dniu zawodów).
    """
    if not session_doc and not summary:
        return None
    date_str = str((session_doc or {}).get("date") or (summary or {}).get("date") or "").strip()[:10]
    time_str = str((session_doc or {}).get("time") or (summary or {}).get("time") or "").strip()
    if not date_str:
        return None
    if not re.match(r"^\d{1,2}:\d{2}", time_str):
        try:
            s_date = datetime.date.fromisoformat(date_str)
        except ValueError:
            return None
        today_pl = datetime.datetime.now(WARSAW_TZ).date()
        if s_date > today_pl:
            return datetime.datetime.combine(s_date, datetime.time(0, 0), tzinfo=WARSAW_TZ)
        return None
    return parse_session_start_dt({"date": date_str, "time": time_str})


def _extract_latest_message_text(messages: Any) -> str:
    if not isinstance(messages, list) or not messages:
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict):
            txt = str(_first_of(msg, "text", "message", "msg", "title", "body") or "").strip()
        else:
            txt = str(msg or "").strip()
        if txt:
            return txt
    return ""


def _snapshot_matches_session_type(
    session_doc: Optional[Dict[str, Any]],
    snapshot: Optional[Dict[str, Any]],
) -> bool:
    """
    Weryfikuje, czy runda aktualnie nadawana pod wspólnym `codex` FIS odpowiada typowi
    otwartej konkretnej sesji (np. blokuje wyświetlanie zakończonego lub opóźnionego Treningu 2
    na podstronie Kwalifikacji oraz Serii próbnej na podstronie Konkursu).
    """
    if not session_doc or not isinstance(snapshot, dict):
        return True
    stype = _normalize_session_type(session_doc)
    if not stype:
        return True

    rc_low = str(snapshot.get("round_code") or "").strip().lower()
    lbl_low = str(snapshot.get("status_label") or "").strip().lower()
    msg_low = _extract_latest_message_text(snapshot.get("messages")).lower() if (not rc_low and not lbl_low) else ""
    text_signal = lbl_low or msg_low

    is_feed_training = (
        rc_low in {"t1", "t2", "t3", "t4"}
        or rc_low.startswith("train")
        or (
            "training" in text_signal
            and "qualif" not in text_signal
            and "competition" not in text_signal
            and "trial" not in text_signal
        )
    )
    is_feed_trial = (
        rc_low in {"tr", "trial"}
        or (
            "trial" in text_signal
            and "qualif" not in text_signal
            and "competition" not in text_signal
        )
    )
    is_feed_qua = (
        rc_low in {"q", "q1", "qua", "qualification"}
        or (
            "qualif" in text_signal
            and "training" not in text_signal
            and "trial" not in text_signal
        )
    )
    is_feed_comp = (
        rc_low in {"r1", "r2", "r3", "r4", "1", "2", "3", "4"}
        or (
            "competition" in text_signal
            and "qualif" not in text_signal
            and "training" not in text_signal
            and "trial" not in text_signal
        )
    )

    if stype in {"QUA", "QUALIFICATION"}:
        return not (is_feed_training or is_feed_trial or is_feed_comp)
    if stype == "COMPETITION":
        return not (is_feed_training or is_feed_trial or is_feed_qua)
    if stype == "TRIAL":
        return not (is_feed_training or is_feed_qua or is_feed_comp)
    if stype == "TRAINING":
        return not (is_feed_trial or is_feed_qua or is_feed_comp)
    return True


def _build_embedded_waiting_snapshot(
    *,
    selected_session: Dict[str, Any],
    codex: Optional[str],
    norm_cat: str,
    available_sessions: List[Dict[str, Any]],
    summary: Optional[Dict[str, Any]],
    state: str = "STARTING_SOON",
    reason: str = "Nie można zakończyć sesji przed jej rozpoczęciem.",
) -> Dict[str, Any]:
    waiting = _empty_snapshot(
        enabled=True,
        session_doc=selected_session,
        codex=codex,
        state=state,
        source_used="none",
    )
    waiting["category"] = norm_cat
    waiting["available_sessions"] = available_sessions
    waiting["session_summary"] = summary
    waiting["has_session_jumps"] = False
    waiting["can_finish"] = False
    waiting["finish_block_reason"] = reason
    return waiting


async def _finalize_snapshot_response(
    db,
    raw_snapshot: Dict[str, Any],
    *,
    selected_session: Optional[Dict[str, Any]],
    codex: str,
    norm_cat: str,
    available_sessions: List[Dict[str, Any]],
    codex_override: Optional[str],
    enforce_gate: bool,
) -> Dict[str, Any]:
    out = _attach_session_context(raw_snapshot, selected_session, codex)
    out["category"] = norm_cat
    out["available_sessions"] = available_sessions

    if enforce_gate and selected_session is not None and not _snapshot_matches_session_type(selected_session, out):
        summary = await _resolve_session_display_summary(db, selected_session, round_code=None)
        summary = await _enrich_summary_with_fis_schedule(summary, selected_session, db=db)
        return _build_embedded_waiting_snapshot(
            selected_session=selected_session,
            codex=codex,
            norm_cat=norm_cat,
            available_sessions=available_sessions,
            summary=summary,
            state="STARTING_SOON",
            reason="Oczekiwanie na rozpoczęcie właściwej sesji na feedzie LIVE.",
        )

    summary = await _resolve_session_display_summary(
        db, selected_session, round_code=out.get("round_code")
    )
    summary = await _enrich_summary_with_fis_schedule(summary, selected_session, db=db)
    out["session_summary"] = summary

    if not codex_override and selected_session is not None:
        saved_sid = await _maybe_auto_finalize_completed_live_session(
            db, selected_session, out, codex_override=codex_override
        )
        if (
            saved_sid
            and saved_sid == str(selected_session.get("_id") or "")
            and isinstance(out.get("session_summary"), dict)
        ):
            out["session_summary"]["has_results"] = True
            if str(out["session_summary"].get("results_status") or "").strip().upper() != "OFFICIAL":
                out["session_summary"]["results_status"] = "PROVISIONAL"

    can_fin, block_msg = evaluate_live_finish_eligibility(out, selected_session)
    out["can_finish"] = can_fin
    out["finish_block_reason"] = block_msg
    return out


async def get_live_results_snapshot(
    db,
    session_id: Optional[str] = None,
    codex_override: Optional[str] = None,
    category: str = "WC",
    enforce_session_gate: bool = True,
) -> Dict[str, Any]:
    """
    Zwraca znormalizowany snapshot wyników LIVE z prywatnego proxy (primary JSON -> fallback XML/HTML).
    Nigdy nie zwraca źródłowych URL-i. Chroni źródło przez TTLCache + single-flight asyncio.Lock per kategoria + codex.
    Dla wywołań z konkretnym `session_id` (panel konkretnej sesji w /sessions/:id) egzekwuje:
    - godzinę 0 (start sesji w Europe/Warsaw — wcześniej zwraca wyłącznie stan oczekiwania/odliczania),
    - zgodność typu rundy z FIS z typem tej sesji (blokuje przeciekanie np. Treningu do Kwalifikacji).
    """
    norm_cat = _normalize_live_category(category)
    if not settings.LIVE_ENABLED:
        empty_disabled = _empty_snapshot(enabled=False, state="IDLE", source_used="none")
        empty_disabled["category"] = norm_cat
        empty_disabled["can_finish"] = False
        empty_disabled["finish_block_reason"] = "Moduł LIVE jest wyłączony."
        return empty_disabled

    selection = await find_active_or_next_live_session(
        db=db,
        session_id=session_id,
        codex_override=codex_override,
        category=norm_cat,
    )
    selected_session = selection.get("selected_session")
    codex = selection.get("codex")

    if not codex and not session_id and not codex_override:
        probe_candidate = selection.get("training_probe_session") or selection.get("soft_pre_session")
        probe_codex = (
            _normalize_codex(probe_candidate.get("training_codex") or probe_candidate.get("codex"))
            if probe_candidate
            else None
        )
        if probe_candidate and probe_codex:
            probe_snap = await _get_or_fetch_cached_snapshot(db, probe_codex, probe_candidate, category=norm_cat)
            probe_rc_low = str(probe_snap.get("round_code") or "").strip().lower()
            probe_is_finished_prelim = _is_source_finished(probe_snap) and probe_rc_low in _TRAINING_ROUND_CODES
            if probe_is_finished_prelim:
                await _maybe_auto_finalize_completed_live_session(db, probe_candidate, probe_snap)
            if _is_probe_worthy_snapshot(probe_snap):
                selected_session = probe_candidate
                codex = probe_codex
            elif not probe_is_finished_prelim:
                sched_info = await _get_fis_event_schedule_info(
                    probe_candidate.get("raceUrl"),
                    event_id=probe_candidate.get("event_id"),
                    season=probe_candidate.get("season"),
                    session_type=_normalize_session_type(probe_candidate),
                    fallback_date=str(probe_candidate.get("date") or "")[:10] or None,
                )
                prelim_time = sched_info.get("training_time") or sched_info.get("trial_time") or sched_info.get("main_time")
                prelim_date = sched_info.get("training_date") or sched_info.get("trial_date") or sched_info.get("main_date") or probe_candidate.get("date")
                if prelim_time:
                    prelim_doc = {
                        **probe_candidate,
                        "date": prelim_date,
                        "time": prelim_time,
                    }
                    prelim_dt = parse_session_start_dt(prelim_doc)
                    now_pl = datetime.datetime.now(WARSAW_TZ)
                    if prelim_dt and (prelim_dt - datetime.timedelta(minutes=45)) <= now_pl <= (prelim_dt + datetime.timedelta(minutes=240)):
                        selected_session = prelim_doc
                        codex = _normalize_codex(sched_info.get("training_codex")) or probe_codex

    available_sessions = await _fetch_event_sessions_for_live(db, selected_session)

    enforce_gate = bool(
        enforce_session_gate
        and session_id
        and not codex_override
        and selected_session is not None
    )

    if enforce_gate and selected_session is not None:
        has_saved_results = bool((selected_session.get("results_data") or {}).get("results"))
        if has_saved_results:
            summary = await _resolve_session_display_summary(db, selected_session)
            if isinstance(summary, dict):
                summary["has_results"] = True
            return _build_embedded_waiting_snapshot(
                selected_session=selected_session,
                codex=codex,
                norm_cat=norm_cat,
                available_sessions=available_sessions,
                summary=summary,
                state="IDLE",
                reason="Sesja posiada już zapisane wyniki.",
            )

        summary = await _resolve_session_display_summary(db, selected_session)
        if not str((selected_session.get("time") or "")).strip():
            summary = await _enrich_summary_with_fis_schedule(summary, selected_session, db=db)
        start_dt = _get_session_exact_start_dt(selected_session, summary)
        if start_dt is not None and datetime.datetime.now(WARSAW_TZ) < start_dt:
            return _build_embedded_waiting_snapshot(
                selected_session=selected_session,
                codex=codex,
                norm_cat=norm_cat,
                available_sessions=available_sessions,
                summary=summary,
                state="STARTING_SOON",
                reason="Nie można zakończyć sesji przed jej rozpoczęciem.",
            )

    if not codex:
        ref_doc = selection.get("soft_pre_session") or selection.get("next_session") or selected_session
        empty = _empty_snapshot(
            enabled=True,
            session_doc=selected_session,
            codex=None,
            state="IDLE",
            source_used="none",
        )
        empty["category"] = norm_cat
        empty["available_sessions"] = available_sessions
        summary = await _resolve_session_display_summary(db, ref_doc)
        summary = await _enrich_summary_with_fis_schedule(summary, ref_doc, db=db)
        empty["session_summary"] = summary
        can_fin, block_msg = evaluate_live_finish_eligibility(empty, selected_session)
        empty["can_finish"] = can_fin
        empty["finish_block_reason"] = block_msg
        return empty

    cache = _get_live_cache()
    snap_cache_key = _snapshot_cache_key(norm_cat, codex)
    cached = cache.get(snap_cache_key)
    if cached is not None:
        return await _finalize_snapshot_response(
            db,
            cached,
            selected_session=selected_session,
            codex=codex,
            norm_cat=norm_cat,
            available_sessions=available_sessions,
            codex_override=codex_override,
            enforce_gate=enforce_gate,
        )

    lock = _get_codex_lock(snap_cache_key)
    async with lock:
        cached = cache.get(snap_cache_key)
        if cached is not None:
            return await _finalize_snapshot_response(
                db,
                cached,
                selected_session=selected_session,
                codex=codex,
                norm_cat=norm_cat,
                available_sessions=available_sessions,
                codex_override=codex_override,
                enforce_gate=enforce_gate,
            )
        snapshot = await _fetch_live_snapshot_uncached(db, codex, selected_session)
        cache[snap_cache_key] = snapshot

        # Jeśli domyślnie wybrany dokument (np. duplikat z innym codexem) nie zwrócił listy startowej,
        # sprawdź alternatywne aktywne sesje z tego samego okna czasowego.
        if not session_id and not codex_override and not (snapshot.get("entries") or []):
            for alt_doc in (selection.get("active_alternatives") or [])[:3]:
                alt_codex = _normalize_codex(alt_doc.get("codex"))
                if not alt_codex or alt_codex == codex:
                    continue
                alt_cache_key = _snapshot_cache_key(norm_cat, alt_codex)
                alt_cached = cache.get(alt_cache_key)
                if alt_cached is None:
                    alt_cached = await _fetch_live_snapshot_uncached(db, alt_codex, alt_doc)
                    cache[alt_cache_key] = alt_cached
                if (alt_cached.get("entries") or []) or (
                    snapshot.get("source_used") == "none" and alt_cached.get("source_used") != "none"
                ):
                    selected_session = alt_doc
                    codex = alt_codex
                    snapshot = alt_cached
                    available_sessions = await _fetch_event_sessions_for_live(db, alt_doc)
                    break

        return await _finalize_snapshot_response(
            db,
            snapshot,
            selected_session=selected_session,
            codex=codex,
            norm_cat=norm_cat,
            available_sessions=available_sessions,
            codex_override=codex_override,
            enforce_gate=enforce_gate,
        )


def _is_source_finished(snapshot: Optional[Dict[str, Any]]) -> bool:
    if not snapshot or snapshot.get("source_used") == "none":
        return False
    if str(snapshot.get("state") or "").strip().upper() == "FINISHED":
        return True
    lbl_low = str(snapshot.get("status_label") or "").strip().lower()
    rc_low = str(snapshot.get("round_code") or "").strip().lower()
    return rc_low in {"official", "final"} or any(tok in lbl_low for tok in _FINISHED_STATUS_TOKENS)


def _is_source_confirmed_active(snapshot: Dict[str, Any]) -> bool:
    if not snapshot or snapshot.get("source_used") == "none":
        return False
    if _is_source_finished(snapshot):
        return False
    return str(snapshot.get("state") or "").strip().upper() == "LIVE"


_LATEST_RESULTS_TYPE_LABELS = {
    "TRAINING": "Trening",
    "TRIAL": "Seria próbna",
    "QUA": "Kwalifikacje",
    "QUALIFICATION": "Kwalifikacje",
    "COMPETITION": "Konkurs",
}


async def _get_latest_results_meta(db) -> Dict[str, Optional[str]]:
    """Zwraca lekki znacznik ostatnio opublikowanych wyników (1 zapytanie po indeksie date DESC)."""
    empty: Dict[str, Optional[str]] = {
        "latest_results_at": None,
        "latest_results_session_id": None,
        "latest_results_label": None,
    }
    if db is None:
        return empty
    try:
        cursor = (
            db["sessions"]
            .find(
                {
                    "session_type": {"$in": ["TRAINING", "TRIAL", "QUA", "QUALIFICATION", "COMPETITION"]},
                    "results_data.results.0": {"$exists": True},
                },
                {
                    "_id": 1,
                    "event_place": 1,
                    "title": 1,
                    "session_type": 1,
                    "date": 1,
                    "results_first_seen_at": 1,
                    "last_checked": 1,
                },
            )
            .sort([("date", -1)])
            .limit(15)
        )
        docs = await cursor.to_list(length=15)
        try:
            prelim_docs = await (
                db[LIVE_PRELIM_COLLECTION]
                .find(
                    {
                        "session_type": {"$in": ["TRAINING", "TRIAL"]},
                        "results_data.results.0": {"$exists": True},
                    },
                    {
                        "_id": 1,
                        "raceId": 1,
                        "event_place": 1,
                        "title": 1,
                        "session_type": 1,
                        "date": 1,
                        "results_first_seen_at": 1,
                        "last_checked": 1,
                    },
                )
                .sort([("date", -1)])
                .limit(5)
                .to_list(length=5)
            )
        except Exception:
            prelim_docs = []
        if prelim_docs:
            official_ids = {str(d.get("_id") or "") for d in docs}
            official_place_dates = {
                (str(d.get("event_place") or "").strip().lower(), str(d.get("date") or "")[:10], _normalize_session_type(d))
                for d in docs
                if _normalize_session_type(d) in {"TRAINING", "TRIAL"}
            }
            for pd in prelim_docs:
                pid = str(pd.get("_id") or "")
                p_key = (
                    str(pd.get("event_place") or "").strip().lower(),
                    str(pd.get("date") or "")[:10],
                    _normalize_session_type(pd),
                )
                if pid in official_ids or p_key in official_place_dates:
                    continue
                docs.append(pd)
    except Exception as exc:
        logger.warning("Nie udało się pobrać latest_results_meta: %s", type(exc).__name__)
        return empty

    if not docs:
        return empty

    best_doc: Optional[Dict[str, Any]] = None
    best_dt: Optional[datetime.datetime] = None

    for doc in docs:
        raw_ts = doc.get("results_first_seen_at") or doc.get("last_checked")
        dt = parse_utc_datetime(raw_ts)
        if dt is None:
            continue
        if best_dt is None or dt > best_dt:
            best_dt = dt
            best_doc = doc

    if best_doc is None or best_dt is None:
        return empty

    place = str(best_doc.get("event_place") or "").strip()
    stype = _normalize_session_type(best_doc)
    stype_label = _LATEST_RESULTS_TYPE_LABELS.get(stype) or str(best_doc.get("title") or "").strip()
    if place and stype_label:
        label: Optional[str] = f"{place} — {stype_label}"
    else:
        label = place or stype_label or None

    iso_ts = best_dt.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    return {
        "latest_results_at": iso_ts,
        "latest_results_session_id": str(best_doc.get("_id") or "") or None,
        "latest_results_label": label,
    }


async def _compute_data_version(db, latest_results_meta: Dict[str, Optional[str]]) -> str:
    """Deterministyczny znacznik wersji danych (wyniki + synchronizacja cen ESM)."""
    esm_last_synced = ""
    esm_last_checked = ""
    if db is not None:
        try:
            esm_state = await db["system_events"].find_one(
                {"_id": "esm_price_sync_state"},
                {"last_synced_at": 1, "last_checked_at": 1},
            )
            if esm_state:
                synced_dt = parse_utc_datetime(esm_state.get("last_synced_at"))
                checked_dt = parse_utc_datetime(esm_state.get("last_checked_at"))
                if synced_dt is not None:
                    esm_last_synced = synced_dt.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
                if checked_dt is not None:
                    esm_last_checked = checked_dt.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        except Exception as exc:
            logger.warning("Nie udało się pobrać esm_price_sync_state dla data_version: %s", type(exc).__name__)

    raw_sig = "|".join([
        str(latest_results_meta.get("latest_results_at") or ""),
        str(latest_results_meta.get("latest_results_session_id") or ""),
        esm_last_synced,
        esm_last_checked,
    ])
    return hashlib.sha1(raw_sig.encode("utf-8")).hexdigest()[:16]


async def _compute_single_category_live_status(db, norm_cat: str) -> Dict[str, Any]:
    """Oblicza i cache'uje status LIVE dla pojedynczego cyklu ('WC' albo 'COC')."""
    ch_cache_key = f"ch:{norm_cat}"
    cached_ch = _LIVE_STATUS_CACHE.get(ch_cache_key)
    if cached_ch is not None:
        return copy.deepcopy(cached_ch)

    selection = await find_active_or_next_live_session(db=db, category=norm_cat)
    active_session = selection.get("active_session")
    next_session = selection.get("next_session")
    training_probe_session = selection.get("training_probe_session")
    soft_pre_session = selection.get("soft_pre_session")
    window_state = selection.get("window_state") or "none"

    if not settings.LIVE_ENABLED:
        next_summary = await _resolve_session_display_summary(db, next_session)
        ch_payload = {
            "enabled": False,
            "state": "IDLE",
            "pulse_level": "none",
            "active_session": None,
            "next_session": next_summary,
            "label": (next_summary or {}).get("event_place") or None,
        }
        _LIVE_STATUS_CACHE[ch_cache_key] = ch_payload
        return copy.deepcopy(ch_payload)

    round_code: Optional[str] = None
    confirmed_active = False
    probe_snapshot: Optional[Dict[str, Any]] = None
    probe_session = active_session or training_probe_session or soft_pre_session

    if probe_session and _normalize_codex(probe_session.get("codex")):
        probe_codex = _normalize_codex(probe_session.get("codex"))
        if settings.LIVE_PRIMARY_URL_TEMPLATE or settings.LIVE_FALLBACK_STATUS_URL_TEMPLATE or settings.LIVE_FALLBACK_URL_TEMPLATE:
            probe_sid = str(probe_session.get("_id")) if probe_session.get("_id") else None
            probe_snapshot = await get_live_results_snapshot(
                db,
                session_id=probe_sid,
                codex_override=probe_codex,
                category=norm_cat,
                enforce_session_gate=False,
            )
            round_code = probe_snapshot.get("round_code")
            confirmed_active = _is_source_confirmed_active(probe_snapshot)

    is_finished_training = (
        _is_source_finished(probe_snapshot)
        and str(round_code or "").strip().lower() in _TRAINING_ROUND_CODES
    )
    if _is_source_finished(probe_snapshot) and probe_session is not None and probe_snapshot is not None:
        await _maybe_auto_finalize_completed_live_session(db, probe_session, probe_snapshot)

    if confirmed_active:
        pulse_level = "strong"
        state = "LIVE"
        if active_session is None and probe_session is not None:
            active_session = probe_session
    elif window_state == "active":
        # W oknie [start-60min, start+3h] dla QUA/COMP
        active_is_official = str((active_session or {}).get("results_status") or "").strip().upper() == "OFFICIAL"
        snap_finished = _is_source_finished(probe_snapshot)
        if active_is_official or (snap_finished and not is_finished_training):
            state = "IDLE"
            pulse_level = "none"
        else:
            state = "STARTING_SOON"
            pulse_level = "strong"
    elif window_state == "soft_pre":
        pulse_level = "soft"
        state = "STARTING_SOON"
    elif window_state == "training_day" or is_finished_training:
        pulse_level = "soft"
        state = "STARTING_SOON" if next_session else "IDLE"
    else:
        pulse_level = "none"
        state = "IDLE"

    active_summary, next_summary = await asyncio.gather(
        _resolve_session_display_summary(db, active_session, round_code=round_code),
        _resolve_session_display_summary(db, next_session),
    )

    next_summary = await _enrich_summary_with_fis_schedule(next_summary, next_session, db=db)
    active_summary = await _enrich_summary_with_fis_schedule(active_summary, active_session, db=db)

    if next_summary is None and active_summary is None and db is not None:
        try:
            from app.services.prediction.calendar_service import get_next_upcoming_competition

            fallback_comp = await get_next_upcoming_competition(
                db, target_category=norm_cat, gender="M", force_refresh=False
            )
            if fallback_comp and fallback_comp.get("found"):
                next_summary = {
                    "id": "",
                    "event_id": str(fallback_comp.get("event_id") or ""),
                    "event_place": fallback_comp.get("place") or "",
                    "event_country": str(fallback_comp.get("country_code") or fallback_comp.get("country") or "").upper(),
                    "category_code": str(fallback_comp.get("competition_type") or norm_cat).upper(),
                    "title": fallback_comp.get("session_title") or "",
                    "session_type": str(fallback_comp.get("session_type") or "COMPETITION").upper(),
                    "type": str(fallback_comp.get("type") or "IND").upper(),
                    "hill_size": fallback_comp.get("hill_size"),
                    "hill_type": fallback_comp.get("hill_type") or "",
                    "season": str(fallback_comp.get("season") or ""),
                    "date": str(fallback_comp.get("date") or "")[:10],
                    "time": str(fallback_comp.get("time") or ""),
                    "codex": None,
                    "round_code": None,
                    "tournament_tag": fallback_comp.get("tournament_tag"),
                    "tournament_season": fallback_comp.get("tournament_season"),
                }
        except Exception:
            pass

    channel_label = (active_summary or {}).get("event_place") or (next_summary or {}).get("event_place") or None
    ch_payload = {
        "enabled": True,
        "state": state,
        "pulse_level": pulse_level,
        "active_session": active_summary,
        "next_session": next_summary,
        "label": channel_label,
    }
    _LIVE_STATUS_CACHE[ch_cache_key] = ch_payload
    return copy.deepcopy(ch_payload)


async def get_live_status(db, category: Optional[str] = None) -> Dict[str, Any]:
    """
    Lekki check dla menu nawigacji (cache 15 s per kategoria) z dwustopniową logiką pulsowania:
    - "strong": źródło LIVE potwierdza aktywną, niezakończoną rundę (state == "LIVE" i NIE FINISHED)
                LUB sesja QUA/COMPETITION w oknie [start-60min, start+3h] (bez oficjalnych wyników)
    - "soft": wyłącznie zakończony trening (t1/t2 finished/official), 60–180 min przed startem lub dzień treningowy
    - "none": poza oknem lub sesja ma już oficjalne wyniki
    Zwraca też lekkie pole `channels: { WC, COC }` oraz zbiorczy status dla nawigacji (gdy category is None).
    """
    explicit_cat = _normalize_live_category(category) if category is not None and str(category).strip() != "" else None
    target_cat = explicit_cat or "WC"
    cache_key = f"status:{explicit_cat or 'ALL'}"
    cached = _LIVE_STATUS_CACHE.get(cache_key)
    if cached is not None:
        return copy.deepcopy(cached)

    (wc_ch, coc_ch), latest_results_meta = await asyncio.gather(
        asyncio.gather(
            _compute_single_category_live_status(db, "WC"),
            _compute_single_category_live_status(db, "COC"),
        ),
        _get_latest_results_meta(db),
    )
    data_version = await _compute_data_version(db, latest_results_meta)

    channels = {
        "WC": {
            "state": wc_ch["state"],
            "pulse_level": wc_ch["pulse_level"],
            "label": wc_ch["label"],
        },
        "COC": {
            "state": coc_ch["state"],
            "pulse_level": coc_ch["pulse_level"],
            "label": coc_ch["label"],
        },
    }

    selected_ch = coc_ch if target_cat == "COC" else wc_ch
    nav_state = max(
        (wc_ch["state"], coc_ch["state"]),
        key=lambda s: _LIVE_STATE_PRIORITY.get(s, 0),
    )
    nav_pulse_level = max(
        (wc_ch["pulse_level"], coc_ch["pulse_level"]),
        key=lambda p: _LIVE_PULSE_PRIORITY.get(p, 0),
    )

    if not settings.LIVE_ENABLED:
        payload = {
            "enabled": False,
            "category": target_cat,
            "state": "IDLE",
            "pulse_level": "none",
            "active_session": None,
            "next_session": selected_ch["next_session"],
            "channels": channels,
            "data_version": data_version,
            **latest_results_meta,
        }
        _LIVE_STATUS_CACHE[cache_key] = payload
        return copy.deepcopy(payload)

    top_state = nav_state if explicit_cat is None else selected_ch["state"]
    top_pulse = nav_pulse_level if explicit_cat is None else selected_ch["pulse_level"]

    payload = {
        "enabled": True,
        "category": target_cat,
        "state": top_state,
        "pulse_level": top_pulse,
        "active_session": selected_ch["active_session"],
        "next_session": selected_ch["next_session"],
        "channels": channels,
        "data_version": data_version,
        **latest_results_meta,
    }
    _LIVE_STATUS_CACHE[cache_key] = payload
    return copy.deepcopy(payload)


# ==========================================
# ETAP 2: WYKRYWANIE KOŃCA SESJI LIVE I ZAPIS PROVISIONAL
# ==========================================
def _is_entry_completed(entry: Dict[str, Any]) -> bool:
    if not isinstance(entry, dict):
        return False
    status_up = str(entry.get("status") or "").strip().upper()
    if status_up in _UNSCORED_FINAL_STATUSES:
        return True
    has_total = entry.get("total_points") is not None
    has_jumps = isinstance(entry.get("jumps"), list) and len(entry.get("jumps") or []) > 0
    has_rank = entry.get("rank") is not None
    if has_total and (has_rank or has_jumps):
        return True
    return False


def _resolve_pending_next_jumper(
    entries: List[Dict[str, Any]],
    current_next: Optional[Dict[str, Any]],
    current_jumper: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Zwraca faktycznie oczekującego zawodnika z listy. Jeśli `next_jumper` ze źródła
    jest nieaktualny (bo ten skoczek już oddał skok albo ma DNS/DSQ/DNF), wybiera
    kolejnego nieukończonego zawodnika z listy lub zwraca `None`, gdy wszyscy skończyli.
    """
    active = [e for e in entries if isinstance(e, dict) and not e.get("eliminated")]
    incomplete = [e for e in active if not _is_entry_completed(e)]
    if not incomplete:
        return None

    cur_on_bar = current_jumper if _is_jumper_on_bar(current_jumper) else None
    cur_keys = _entry_identity_keys(cur_on_bar) if cur_on_bar else (None, None, "")

    if isinstance(current_next, dict) and current_next:
        nfc, nbb, nnm = _entry_identity_keys(current_next)
        matched_entry: Optional[Dict[str, Any]] = None
        for e in active:
            efc, ebb, enm = _entry_identity_keys(e)
            if (nfc and efc == nfc) or (nbb is not None and ebb == nbb) or (nnm and enm == nnm):
                matched_entry = e
                break
        if matched_entry is None or not _is_entry_completed(matched_entry):
            return current_next

    for cand in incomplete:
        cfc, cbb, cnm = _entry_identity_keys(cand)
        if cur_on_bar and (
            (cfc and cur_keys[0] and cfc == cur_keys[0])
            or (cbb is not None and cur_keys[1] is not None and cbb == cur_keys[1])
            or (cnm and cur_keys[2] and cnm == cur_keys[2])
        ):
            continue
        return _sanitize_for_output({
            "bib": cand.get("bib"),
            "fis_code": cand.get("fis_code"),
            "name": cand.get("name"),
            "country": cand.get("country"),
            "price": cand.get("price"),
        })
    return None


def _are_all_active_entries_done(
    entries: List[Dict[str, Any]],
    startlist_count: int,
    is_competition: bool,
    round_code: Optional[str],
) -> bool:
    rc_low = str(round_code or "").strip().lower()
    if is_competition and rc_low in {"r1", "1"}:
        return False
    active = [e for e in entries if isinstance(e, dict) and not e.get("eliminated")]
    if not active or len(entries) < max(1, startlist_count):
        return False
    if not all(_is_entry_completed(e) for e in active):
        return False
    if is_competition and rc_low in {"r2", "2"}:
        for e in active:
            st = str(e.get("status") or "").strip().upper()
            if st not in _UNSCORED_FINAL_STATUSES and len(e.get("jumps") or []) < 2:
                return False
    return True


def _has_explicit_completion_message(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if isinstance(msg, dict):
            text = str(_first_of(msg, "text", "message", "msg", "title", "body") or "")
        else:
            text = str(msg or "")
        low = text.strip().lower()
        if not low:
            continue
        if any(tok in low for tok in _INTERMEDIATE_MESSAGE_TOKENS):
            continue
        if any(tok in low for tok in ("finished", "ended", "completed", "complete", "official results", "final results", "competition ended")):
            return True
    return False


def _extract_completed_round_count(entries: List[Dict[str, Any]], round_num: int) -> int:
    count = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        status_up = str(entry.get("status") or "").strip().upper()
        if status_up in _UNSCORED_FINAL_STATUSES:
            count += 1
            continue
        jumps = entry.get("jumps")
        if not isinstance(jumps, list):
            continue
        if len(jumps) >= round_num:
            count += 1
            continue
        for j in jumps:
            if not isinstance(j, dict):
                continue
            r_raw = str(j.get("round") or "").strip().lower()
            if r_raw in {str(round_num), f"r{round_num}"}:
                count += 1
                break
    return count


def is_live_session_complete(snapshot: dict) -> bool:
    """
    Konserwatywna detekcja zakończenia transmisji LIVE.
    Nigdy nie uznaje stanu środkowego (np. 12 z 60 skoczków lub przerwy po R1) za ukończony wynik.
    """
    if not isinstance(snapshot, dict):
        return False
    if snapshot.get("enabled") is False:
        return False
    if snapshot.get("source_used") == "none":
        return False

    entries = snapshot.get("entries")
    if not isinstance(entries, list) or len(entries) == 0:
        return False

    status_label_low = str(snapshot.get("status_label") or "").strip().lower()
    if any(tok in status_label_low for tok in _CANCELLED_STATUS_TOKENS):
        return False

    # Jeśli ktokolwiek nadal jest na belce / w trakcie skoku (brak odległości i noty) -> sesja trwa
    if _is_jumper_on_bar(snapshot.get("current_jumper")):
        return False

    completed_count = sum(1 for e in entries if isinstance(e, dict) and (_is_entry_completed(e) or e.get("eliminated")))
    if completed_count == 0:
        return False

    startlist_count = _to_int(snapshot.get("startlist_count")) or len(entries)
    min_required = int(math.ceil(startlist_count * 0.9)) if startlist_count > 0 else 5

    state = str(snapshot.get("state") or "").strip().upper()
    round_code = str(snapshot.get("round_code") or "").strip().lower()

    has_explicit_finish = (
        state == "FINISHED"
        or round_code in {"official", "final"}
        or any(tok in status_label_low for tok in _COMPLETED_ONLY_TOKENS)
        or _has_explicit_completion_message(snapshot.get("messages"))
    )

    if has_explicit_finish:
        if state == "FINISHED":
            return completed_count >= 1
        return completed_count >= min_required

    # Brak jawnego statusu zakończenia — odrzuć aktywne/przerwowe statusy
    if any(tok in status_label_low for tok in _LIVE_STATUS_TOKENS) or "pause" in status_label_low:
        return False

    # W konkursie po 1. serii (bez jawnego finished/official) nie zapisuj przedwcześnie w przerwie przed 2. serią
    if round_code in {"r1", "1"}:
        return False

    # Wymagamy >= 90% startlisty z wynikiem (i co najmniej 1 pozycji, gdy znamy startlist_count)
    if startlist_count <= 0:
        return False
    if completed_count < min_required:
        return False

    # Dla 2. serii (r2/2) przy większej liczbie wpisów (np. 50 z R1 i startlist_count=30 na R2)
    # lub gdy część zawodników ma już 2 skoki, sprawdź ukończenie samej 2. serii.
    if round_code in {"r2", "2"}:
        has_any_second_jump = any(
            isinstance(e.get("jumps"), list) and len(e.get("jumps") or []) >= 2
            for e in entries
            if isinstance(e, dict)
        )
        if has_any_second_jump or len(entries) > startlist_count:
            expected_r2 = startlist_count if startlist_count <= 35 else 30
            r2_min = int(math.ceil(expected_r2 * 0.9))
            r2_completed = _extract_completed_round_count(entries, 2)
            return r2_completed >= r2_min

    return True


def _convert_live_entries_to_session_results(
    entries: List[Dict[str, Any]],
    session_doc: Dict[str, Any],
    snapshot: Dict[str, Any],
) -> List[Dict[str, Any]]:
    raceinfo = snapshot.get("raceinfo") if isinstance(snapshot.get("raceinfo"), dict) else {}
    round_code = snapshot.get("round_code")
    is_comp = _is_competition_context(session_doc, round_code, raceinfo)
    is_team = bool(raceinfo.get("team") or str(session_doc.get("type") or "").upper() == "TEAM")
    disc = raceinfo.get("discipline") or session_doc.get("title")

    results: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_jumps = entry.get("jumps") if isinstance(entry.get("jumps"), list) else []
        jumps_out: List[Dict[str, Any]] = []
        for idx, j in enumerate(raw_jumps, start=1):
            if not isinstance(j, dict):
                continue
            jump_obj: Dict[str, Any] = {
                "round": j.get("round") if j.get("round") is not None else idx,
                "distance": _to_float(j.get("distance")),
                "points": _to_float(j.get("points")),
                "rank": _to_int(j.get("rank")),
            }
            for t_key in _LIVE_TELEMETRY_KEYS:
                t_val = j.get(t_key)
                if t_val is not None:
                    jump_obj[t_key] = _extract_gate(t_val) if t_key == "gate" else _to_float(t_val)
            jumps_out.append(jump_obj)

        rank_val = _to_int(entry.get("rank"))
        total_pts = _to_float(entry.get("total_points"))
        status_val = _normalize_entry_status(
            entry.get("status"),
            has_score=(total_pts is not None or bool(jumps_out)),
        )
        comp_pts = _compute_competition_points(rank_val, is_comp, is_team, disc) if is_comp else None

        row: Dict[str, Any] = {
            "fis_code": str(entry.get("fis_code")).strip() if entry.get("fis_code") is not None and str(entry.get("fis_code")).strip() else None,
            "name": str(entry.get("name") or "").strip(),
            "country": str(entry.get("country") or "").strip().upper(),
            "bib": _to_int(entry.get("bib")),
            "rank": rank_val,
            "status": status_val,
            "total_points": total_pts,
            "competition_points": comp_pts,
            "jumps": jumps_out,
        }
        results.append(row)
    return results


def _normalize_prelim_round_label(raw_round: Any, session_type: str, fallback_index: int = 1) -> str:
    st_up = str(session_type or "").strip().upper()
    if st_up == "TRIAL":
        return "Trial"
    text = str(raw_round if raw_round is not None else "").strip().lower()
    m = re.match(r"^(?:t|training\s*|r|round\s*)?([1-9])$", text)
    if m:
        return f"T{m.group(1)}"
    return f"T{fallback_index}"


def _prelim_round_sort_key(label: str) -> Tuple[int, str]:
    low = str(label or "").strip().lower()
    if low in {"trial", "tr"}:
        return (0, low)
    m = re.match(r"^t(\d+)$", low)
    if m:
        return (int(m.group(1)), low)
    return (99, low)


def _prelim_row_key(row: Dict[str, Any]) -> Tuple[str, ...]:
    fc = str(row.get("fis_code") or "").strip()
    if fc:
        return ("fis", str(int(fc)) if fc.isdigit() else fc.upper())
    nm = _normalize_name_key(row.get("name") or "")
    ct = str(row.get("country") or "").strip().upper()
    if nm:
        return ("nc", nm, ct)
    bib = _to_int(row.get("bib"))
    return ("bib", str(bib if bib is not None else ""))


def _merge_prelim_round_results(
    existing_results: List[Dict[str, Any]],
    new_results: List[Dict[str, Any]],
    *,
    session_type: str,
    round_code: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Scala wyniki kolejnych serii treningowych (np. T1 + T2) w jeden wspólny dokument
    w kolekcji `live_prelim_sessions`, zachowując strukturę zgodną z parserem PDF:
    - per-seria: `jumps` posortowane [T1, T2, ...] z wyliczonym `rank` w każdej serii,
    - łącznie: `total_points` (suma not z serii) oraz ogólny `rank`.
    """
    current_label = _normalize_prelim_round_label(round_code, session_type, fallback_index=1)

    merged_by_key: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    order_keys: List[Tuple[str, ...]] = []

    for row in existing_results or []:
        if not isinstance(row, dict):
            continue
        k = _prelim_row_key(row)
        row_copy = copy.deepcopy(row)
        jumps_map: Dict[str, Dict[str, Any]] = {}
        for j_idx, j in enumerate(row_copy.get("jumps") or [], start=1):
            if not isinstance(j, dict):
                continue
            rlbl = _normalize_prelim_round_label(j.get("round"), session_type, fallback_index=j_idx)
            j_copy = copy.deepcopy(j)
            j_copy["round"] = rlbl
            jumps_map[rlbl] = j_copy
        row_copy["_jumps_map"] = jumps_map
        merged_by_key[k] = row_copy
        order_keys.append(k)

    for row in new_results or []:
        if not isinstance(row, dict):
            continue
        k = _prelim_row_key(row)
        target = merged_by_key.get(k)
        if target is None:
            target = {
                "fis_code": row.get("fis_code"),
                "name": str(row.get("name") or "").strip(),
                "country": str(row.get("country") or "").strip().upper(),
                "bib": _to_int(row.get("bib")),
                "rank": None,
                "status": str(row.get("status") or "").strip(),
                "total_points": None,
                "competition_points": 0,
                "jumps": [],
                "_jumps_map": {},
            }
            merged_by_key[k] = target
            order_keys.append(k)
        else:
            if not target.get("fis_code") and row.get("fis_code"):
                target["fis_code"] = row.get("fis_code")
            if not target.get("name") and row.get("name"):
                target["name"] = str(row.get("name") or "").strip()
            if not target.get("country") and row.get("country"):
                target["country"] = str(row.get("country") or "").strip().upper()
            if target.get("bib") is None and row.get("bib") is not None:
                target["bib"] = _to_int(row.get("bib"))

        jumps_map = target["_jumps_map"]
        raw_jumps = row.get("jumps") if isinstance(row.get("jumps"), list) else []
        row_status_up = str(row.get("status") or "").strip().upper()
        if raw_jumps:
            for j_idx, j in enumerate(raw_jumps, start=1):
                if not isinstance(j, dict):
                    continue
                rlbl = (
                    current_label
                    if len(raw_jumps) == 1
                    else _normalize_prelim_round_label(j.get("round"), session_type, fallback_index=j_idx)
                )
                j_copy = copy.deepcopy(j)
                j_copy["round"] = rlbl
                if j_copy.get("points") is None and len(raw_jumps) == 1 and row.get("total_points") is not None:
                    j_copy["points"] = _to_float(row.get("total_points"))
                jumps_map[rlbl] = j_copy
        elif row_status_up in _UNSCORED_FINAL_STATUSES:
            jumps_map[current_label] = {
                "round": current_label,
                "distance": None,
                "points": None,
                "rank": None,
                "status": row_status_up,
            }

    all_round_labels = sorted(
        {lbl for item in merged_by_key.values() for lbl in item["_jumps_map"].keys()},
        key=_prelim_round_sort_key,
    )
    if not all_round_labels:
        all_round_labels = [current_label]

    rows_out: List[Dict[str, Any]] = []
    for k in order_keys:
        item = merged_by_key[k]
        jmap = item.pop("_jumps_map")
        ordered_jumps: List[Dict[str, Any]] = []
        for rlbl in all_round_labels:
            if rlbl in jmap:
                ordered_jumps.append(jmap[rlbl])
            else:
                ordered_jumps.append({
                    "round": rlbl,
                    "distance": None,
                    "points": None,
                    "rank": None,
                    "status": "DNS",
                })
        item["jumps"] = ordered_jumps
        rows_out.append(item)

    # 1. Ranking w ramach każdej pojedynczej serii
    for r_idx in range(len(all_round_labels)):
        contenders: List[Tuple[int, float, float]] = []
        for idx, ath in enumerate(rows_out):
            j = ath["jumps"][r_idx]
            dist = _to_float(j.get("distance"))
            pts = _to_float(j.get("points"))
            if dist is not None and dist > 0:
                contenders.append((idx, float(pts) if pts is not None else -9999.0, float(dist)))
        contenders.sort(key=lambda x: (x[1], x[2]), reverse=True)
        prev_key = None
        curr_rk = 0
        for pos, (ath_idx, s_pts, s_dist) in enumerate(contenders, start=1):
            skey = (round(s_pts, 2), round(s_dist, 2))
            if skey != prev_key:
                curr_rk = pos
                prev_key = skey
            rows_out[ath_idx]["jumps"][r_idx]["rank"] = curr_rk

    # 2. Sumaryczna nota i ranking ogólny sesji treningowej/próbnej
    classified: List[Tuple[Dict[str, Any], float, float]] = []
    unclassified: List[Dict[str, Any]] = []
    for ath in rows_out:
        jumps = ath["jumps"]
        valid_pts = [float(j["points"]) for j in jumps if isinstance(j.get("points"), (int, float))]
        valid_dists = [float(j["distance"]) for j in jumps if isinstance(j.get("distance"), (int, float)) and float(j["distance"]) > 0]
        total_pts = round(sum(valid_pts), 1) if valid_pts else None
        max_dist = max(valid_dists) if valid_dists else None

        ath["total_points"] = total_pts
        ath["competition_points"] = 0

        if valid_dists:
            ath["status"] = "Classified"
            classified.append((ath, total_pts if total_pts is not None else -9999.0, max_dist or 0.0))
        else:
            st = next((j.get("status") for j in jumps if j.get("status")), None) or ath.get("status") or "DNS"
            ath["status"] = str(st).strip().upper() or "DNS"
            ath["rank"] = None
            unclassified.append(ath)

    classified.sort(key=lambda x: (x[1], x[2]), reverse=True)
    prev_tot = None
    curr_rk = 0
    sorted_classified: List[Dict[str, Any]] = []
    for pos, (ath, t_pts, m_dist) in enumerate(classified, start=1):
        skey = (round(t_pts, 2), round(m_dist, 2))
        if skey != prev_tot:
            curr_rk = pos
            prev_tot = skey
        ath["rank"] = curr_rk
        sorted_classified.append(ath)

    return sorted_classified + unclassified


async def _has_official_prelim_in_db(
    db,
    base_session_doc: Dict[str, Any],
    target_type: str,
    target_id: str,
) -> bool:
    """
    Sprawdza, czy dla danej sesji treningowej/próbnej istnieją już oficjalne wyniki PDF
    (albo załącznik PDF z wynikami na sesji nadrzędnej, albo zapisany dokument w `sessions`
    niepochodzący z LIVE). Chroni przed tworzeniem duplikatów po publikacji PDF.
    """
    if _has_session_prelim_results_pdf(base_session_doc, target_type):
        return True
    if db is None:
        return False

    race_id = str(base_session_doc.get("raceId") or "").strip()
    place = str(base_session_doc.get("event_place") or "").strip()
    date_iso = str(base_session_doc.get("date") or "")[:10]
    cat = str(base_session_doc.get("category_code") or "").strip().upper()

    or_clauses: List[Dict[str, Any]] = [{"_id": target_id}]
    if race_id:
        or_clauses.append({"raceId": race_id, "session_type": target_type})
    if place and date_iso:
        pl_clause: Dict[str, Any] = {
            "event_place": {"$regex": f"^{re.escape(place)}$", "$options": "i"},
            "date": date_iso,
            "session_type": target_type,
        }
        if cat:
            pl_clause["category_code"] = cat
        or_clauses.append(pl_clause)

    try:
        official = await db["sessions"].find_one(
            {
                "$or": or_clauses,
                "results_source": {"$ne": "LIVE"},
                "results_data.results.0": {"$exists": True},
            },
            {"_id": 1},
        )
        return official is not None
    except Exception:
        return False


async def _cleanup_superseded_prelim_docs(
    db,
    base_session_doc: Dict[str, Any],
    target_type: str,
    target_id: str,
) -> None:
    """Usuwa zbędne tymczasowe rekordy LIVE z `live_prelim_sessions` oraz ewentualne stare duplikaty LIVE w `sessions`."""
    if db is None:
        return
    race_id = str(base_session_doc.get("raceId") or "").strip()
    raw_codex = str(base_session_doc.get("codex") or "").strip()
    codex = raw_codex or _normalize_codex(base_session_doc.get("codex")) or ""
    prelim_or: List[Dict[str, Any]] = [{"_id": target_id}]
    if race_id:
        prelim_or.append({"raceId": race_id, "session_type": target_type})
    try:
        await db[LIVE_PRELIM_COLLECTION].delete_many({"$or": prelim_or})
    except Exception:
        pass

    legacy_ids: List[str] = [target_id]
    if race_id and codex:
        for r_idx in range(1, 5):
            legacy_ids.append(f"{race_id}_{codex}_{target_type}_{r_idx}")
    try:
        await db["sessions"].delete_many({
            "_id": {"$in": list(dict.fromkeys(legacy_ids))},
            "results_source": "LIVE",
        })
    except Exception:
        pass


async def _resolve_live_save_target_doc(
    db,
    base_session_doc: Dict[str, Any],
    round_code: Optional[str],
) -> Tuple[Dict[str, Any], bool, str]:
    """
    Rozwiązuje właściwy dokument docelowy i kolekcję zapisu wyników LIVE (Opcja B):
    - `QUA` / `COMPETITION`: zapisywane w `sessions` (na istniejącym dokumencie z kalendarza FIS).
    - `TRAINING` (`t1`..`t4`) / `TRIAL` (`tr`/`trial`): zapisywane wyłącznie w osobnej kolekcji
      `live_prelim_sessions` pod jednym kanonicznym `_id` (`{raceId}_{codex}_TRAINING` lub `_TRIAL`),
      gdzie kolejne serie treningowe (T1, T2...) są scalane w jeden dokument bez tworzenia duplikatów.
    """
    rc_low = str(round_code or "").strip().lower()
    base_type = _normalize_session_type(base_session_doc)

    target_type: Optional[str] = None
    title_prefix = ""

    if rc_low in {"tr", "trial"} or base_type == "TRIAL":
        target_type = "TRIAL"
        title_prefix = "Trial Round"
    elif rc_low in {"t1", "t2", "t3", "t4"} or base_type == "TRAINING":
        target_type = "TRAINING"
        title_prefix = "Official Training"

    if not target_type:
        return base_session_doc, False, "sessions"

    is_redirected = base_type != target_type
    race_id = str(base_session_doc.get("raceId") or "").strip()
    raw_codex = str(base_session_doc.get("codex") or "").strip()
    codex = raw_codex or _normalize_codex(base_session_doc.get("codex")) or ""
    if race_id and codex:
        target_id = f"{race_id}_{codex}_{target_type}"
    else:
        base_id_str = str(base_session_doc.get("_id") or "")
        target_id = base_id_str if base_id_str.upper().endswith(f"_{target_type}") else f"{base_id_str}_{target_type}"

    if db is not None:
        try:
            existing_prelim = await db[LIVE_PRELIM_COLLECTION].find_one({"_id": target_id})
            if existing_prelim:
                return existing_prelim, is_redirected, LIVE_PRELIM_COLLECTION
        except Exception:
            pass

    place = str(base_session_doc.get("event_place") or "").strip()
    derived_date = (
        (base_session_doc.get("training_date") if target_type == "TRAINING" else base_session_doc.get("trial_date"))
        or base_session_doc.get("date")
    )
    derived_time = (
        (base_session_doc.get("training_time") if target_type == "TRAINING" else base_session_doc.get("trial_time"))
        or None
    )
    now_pl = datetime.datetime.now(WARSAW_TZ)
    if not derived_time:
        base_time_str = str(base_session_doc.get("time") or "").strip()
        m_hhmm = re.match(r"^(\d{1,2}):(\d{2})$", base_time_str)
        if m_hhmm:
            base_mins = int(m_hhmm.group(1)) * 60 + int(m_hhmm.group(2))
            offset_mins = 60 if target_type == "TRIAL" else 120
            adj_mins = max(8 * 60, base_mins - offset_mins)
            if str(derived_date or "")[:10] == now_pl.strftime("%Y-%m-%d"):
                now_mins = now_pl.hour * 60 + now_pl.minute
                adj_mins = min(adj_mins, max(8 * 60, now_mins - 15))
            derived_time = f"{adj_mins // 60:02d}:{adj_mins % 60:02d}"
        else:
            derived_time = now_pl.strftime("%H:%M") if str(derived_date or "")[:10] == now_pl.strftime("%Y-%m-%d") else (
                "11:00" if target_type == "TRAINING" else "14:00"
            )

    target_doc: Dict[str, Any] = {
        "_id": target_id,
        "event_id": base_session_doc.get("event_id"),
        "codex": base_session_doc.get("codex"),
        "raceId": base_session_doc.get("raceId"),
        "title": f"{title_prefix} - {place}".strip(" -"),
        "event_place": base_session_doc.get("event_place"),
        "event_country": base_session_doc.get("event_country"),
        "season": base_session_doc.get("season"),
        "category_code": base_session_doc.get("category_code"),
        "session_type": target_type,
        "type": base_session_doc.get("type") or "IND",
        "gender": base_session_doc.get("gender"),
        "date": derived_date,
        "time": derived_time,
        "hillSize": base_session_doc.get("hillSize"),
        "hill_size_unit": base_session_doc.get("hill_size_unit"),
        "hillType": base_session_doc.get("hillType"),
        "results_data": {"results": []},
    }
    return target_doc, is_redirected, LIVE_PRELIM_COLLECTION


async def persist_live_session_provisional(
    db,
    session_doc: Dict[str, Any],
    snapshot: Dict[str, Any],
    force_finish: bool = False,
) -> Dict[str, Any]:
    """
    Zapisuje ukończony snapshot LIVE jako PROVISIONAL (results_source='LIVE'):
    - Dla `QUA` / `COMPETITION`: zapisuje na istniejącym dokumencie w `sessions` po przejściu Validation Gate.
    - Dla `TRAINING` / `TRIAL`: zapisuje wyłącznie w osobnej kolekcji `live_prelim_sessions`
      (scalając T1/T2 w jeden dokument) i pomija zapis, jeśli oficjalny PDF już istnieje w `sessions`.
    """
    if db is None or not isinstance(session_doc, dict) or not session_doc.get("_id"):
        return {"status": "skipped_invalid_args", "saved": False, "quarantined": False}

    if not force_finish and not is_live_session_complete(snapshot):
        return {"status": "skipped_incomplete", "saved": False, "quarantined": False}

    from app.infrastructure.cache import clear_cache
    from app.services.draft_service import notify_season_started_for_session
    from app.services.prediction.retrain_state import mark_model_needs_retrain
    from app.services.scrapers.data_validation import validate_session_payload
    from app.services.scrapers.results_job_manager import generate_full_checksum

    resolved_target, is_redirected, target_collection = await _resolve_live_save_target_doc(
        db, session_doc, snapshot.get("round_code")
    )
    target_id = resolved_target["_id"]
    is_prelim = target_collection == LIVE_PRELIM_COLLECTION

    if is_prelim:
        prelim_type = _normalize_session_type(resolved_target) or "TRAINING"
        if await _has_official_prelim_in_db(db, session_doc, prelim_type, str(target_id)):
            await _cleanup_superseded_prelim_docs(db, session_doc, prelim_type, str(target_id))
            return {"status": "skipped_official", "saved": False, "quarantined": False, "session_id": str(target_id)}
        existing_doc = resolved_target
    else:
        existing_doc = await db["sessions"].find_one({"_id": target_id}) or resolved_target

    existing_results = (existing_doc.get("results_data") or {}).get("results")
    has_existing_results = isinstance(existing_results, list) and len(existing_results) > 0
    existing_status = str(existing_doc.get("results_status") or "").strip().upper()
    existing_source = str(existing_doc.get("results_source") or "").strip().upper()

    if not is_prelim:
        # Nigdy nie nadpisuj sesji OFFICIAL (ani historycznych dokumentów z wynikami bez results_status)
        if existing_status == "OFFICIAL" or (not existing_status and has_existing_results):
            return {"status": "skipped_official", "saved": False, "quarantined": False, "session_id": str(target_id)}

        # Nie nadpisuj sesji PROVISIONAL, która nie pochodzi z LIVE
        if existing_status == "PROVISIONAL" and existing_source != "LIVE":
            return {"status": "skipped_non_live_provisional", "saved": False, "quarantined": False, "session_id": str(target_id)}

    converted_results = _convert_live_entries_to_session_results(
        snapshot.get("entries") or [],
        existing_doc,
        snapshot,
    )
    if not converted_results:
        return {"status": "skipped_empty", "saved": False, "quarantined": False}

    if is_prelim:
        converted_results = _merge_prelim_round_results(
            existing_results if has_existing_results else [],
            converted_results,
            session_type=_normalize_session_type(existing_doc) or "TRAINING",
            round_code=snapshot.get("round_code"),
        )

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    candidate_doc = copy.deepcopy(existing_doc)
    existing_results_data = candidate_doc.get("results_data")
    results_data = dict(existing_results_data) if isinstance(existing_results_data, dict) else {}
    results_data["results"] = converted_results
    results_data["is_cancelled"] = False
    candidate_doc["results_data"] = results_data
    candidate_doc["is_cancelled"] = False
    candidate_doc["results_status"] = "PROVISIONAL"
    candidate_doc["results_source"] = "LIVE"
    candidate_doc["live_finished_at"] = now_utc
    candidate_doc["results_first_seen_at"] = existing_doc.get("results_first_seen_at") or now_utc
    candidate_doc["auto_refresh_exhausted"] = False
    candidate_doc["last_checked"] = now_utc
    candidate_doc["scrape_status"] = "OK"
    candidate_doc.pop("review_reason", None)
    candidate_doc.pop("anomaly_flags", None)
    candidate_doc.pop("original_checksum", None)
    candidate_doc.pop("live_diff_summary", None)

    new_checksum = generate_full_checksum(candidate_doc)
    candidate_doc["checksum"] = new_checksum

    # Jeśli identyczna sesja PROVISIONAL z LIVE już jest zapisana, zaktualizuj tylko last_checked
    existing_checksum = existing_doc.get("checksum") or (
        generate_full_checksum(existing_doc) if has_existing_results else None
    )
    if existing_status == "PROVISIONAL" and existing_source == "LIVE" and existing_checksum == new_checksum:
        await db[target_collection].update_one(
            {"_id": target_id},
            {"$set": {"last_checked": now_utc}},
        )
        return {"status": "unchanged", "saved": False, "quarantined": False, "session_id": str(target_id)}

    is_valid, anomaly_flags = validate_session_payload(candidate_doc, existing_doc)
    if not is_valid and not force_finish:
        if is_prelim:
            logger.warning(
                "[Validation Gate][LIVE prelim] Pominięto zapis tymczasowy %s z powodu anomalii: %s",
                target_id,
                anomaly_flags,
            )
            return {
                "status": "quarantined",
                "saved": False,
                "quarantined": True,
                "anomaly_flags": anomaly_flags,
                "session_id": str(target_id),
            }
        review_doc = dict(candidate_doc)
        review_doc["review_reason"] = "ANOMALY"
        review_doc["anomaly_flags"] = anomaly_flags
        review_doc["original_checksum"] = existing_checksum or new_checksum
        review_doc["previous_checksum"] = existing_checksum or new_checksum
        await db["sessions_review"].replace_one({"_id": target_id}, review_doc, upsert=True)
        await db["sessions"].update_one(
            {"_id": target_id},
            {"$set": {"last_checked": now_utc}},
        )
        logger.warning(
            "[Validation Gate][LIVE] Anomalia przy zapisie PROVISIONAL sesji %s: %s",
            target_id,
            anomaly_flags,
        )
        return {
            "status": "quarantined",
            "saved": False,
            "quarantined": True,
            "anomaly_flags": anomaly_flags,
            "session_id": str(target_id),
        }

    is_first_save = not has_existing_results
    await db[target_collection].replace_one({"_id": target_id}, candidate_doc, upsert=True)
    if not is_prelim:
        await db["sessions_review"].delete_one({"_id": target_id})

    is_competition = (not is_prelim) and (_normalize_session_type(candidate_doc) == "COMPETITION")
    if is_first_save and is_competition:
        await notify_season_started_for_session(db, candidate_doc)
        label = f"{candidate_doc.get('event_place') or ''} ({candidate_doc.get('date') or ''})".strip()
        await mark_model_needs_retrain(db, session_label=label)
    clear_cache("short")
    clear_cache("medium")

    logger.info(
        "[LIVE] Zapisano ukończoną sesję %s w kolekcji `%s` jako PROVISIONAL (entries=%d, first_save=%s).",
        target_id,
        target_collection,
        len(converted_results),
        is_first_save,
    )
    return {
        "status": "saved_provisional",
        "saved": True,
        "quarantined": False,
        "is_first_save": is_first_save,
        "session_id": str(target_id),
        "collection": target_collection,
        "checksum": new_checksum,
    }


async def finish_live_session_manually(
    db,
    session_id: Optional[str] = None,
    codex_override: Optional[str] = None,
    category: str = "WC",
) -> Dict[str, Any]:
    """
    Ręczne zakończenie bieżącej sesji LIVE przez administratora:
    - Dla `TRAINING`/`TRIAL`: zapisuje wyniki wyłącznie do osobnej kolekcji `live_prelim_sessions`
      (o ile nie ma już oficjalnego PDF w `sessions`), bez ingerencji w `sessions`.
    - Dla `QUA`/`COMPETITION`: zapisuje wyniki na istniejącym dokumencie w `sessions`, jeśli ich jeszcze nie ma.
    - Nie nadpisuje istniejących wyników i czyści cache LIVE.
    """
    norm_cat = _normalize_live_category(category)
    selection = await find_active_or_next_live_session(
        db=db,
        session_id=session_id,
        codex_override=codex_override,
        category=norm_cat,
    )
    selected_session = selection.get("selected_session")
    if not selected_session or not selected_session.get("_id"):
        return {"status": "no_active_session", "saved": False}

    base_id = selected_session["_id"]
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    base_doc = await db["sessions"].find_one({"_id": base_id}) or selected_session

    snapshot = await get_live_results_snapshot(
        db=db,
        session_id=str(base_id),
        codex_override=codex_override,
        category=norm_cat,
        enforce_session_gate=False,
    )
    resolved_target, is_redirected, target_collection = await _resolve_live_save_target_doc(
        db, base_doc, snapshot.get("round_code")
    )
    target_id = resolved_target["_id"]
    is_prelim = target_collection == LIVE_PRELIM_COLLECTION
    existing_doc = resolved_target

    if is_prelim:
        prelim_type = _normalize_session_type(resolved_target) or "TRAINING"
        if await _has_official_prelim_in_db(db, base_doc, prelim_type, str(target_id)):
            await _cleanup_superseded_prelim_docs(db, base_doc, prelim_type, str(target_id))
            _get_live_cache().clear()
            _clear_live_status_cache_hook()
            return {"status": "skipped_already_exists", "saved": False, "session_id": str(target_id)}

    existing_results = (existing_doc.get("results_data") or {}).get("results")
    has_existing_results = isinstance(existing_results, list) and len(existing_results) > 0

    if not is_prelim and has_existing_results:
        # Nie nadpisuj istniejących wyników — wyłącznie zakończ śledzenie LIVE tej sesji
        if not is_redirected:
            await db["sessions"].update_one(
                {"_id": target_id},
                {"$set": {"live_finished_at": now_utc, "last_checked": now_utc}},
            )
            codex_val = _normalize_codex(snapshot.get("codex") or base_doc.get("codex"))
            if codex_val:
                _R1_ENTRIES_CACHE.pop(codex_val, None)
        _get_live_cache().clear()
        _clear_live_status_cache_hook()
        return {"status": "skipped_already_exists", "saved": False, "session_id": str(target_id)}

    eligible, block_reason = evaluate_live_finish_eligibility(snapshot, existing_doc)
    if not eligible:
        raise ValueError(block_reason or "Nie można teraz zakończyć tej sesji LIVE.")

    converted_results = _convert_live_entries_to_session_results(
        snapshot.get("entries") or [],
        existing_doc,
        snapshot,
    )

    from app.infrastructure.cache import clear_cache
    from app.services.draft_service import notify_season_started_for_session
    from app.services.prediction.retrain_state import mark_model_needs_retrain
    from app.services.scrapers.results_job_manager import generate_full_checksum

    if converted_results:
        if is_prelim:
            converted_results = _merge_prelim_round_results(
                existing_results if has_existing_results else [],
                converted_results,
                session_type=_normalize_session_type(existing_doc) or "TRAINING",
                round_code=snapshot.get("round_code"),
            )
        candidate_doc = copy.deepcopy(existing_doc)
        existing_results_data = candidate_doc.get("results_data")
        results_data = dict(existing_results_data) if isinstance(existing_results_data, dict) else {}
        results_data["results"] = converted_results
        results_data["is_cancelled"] = False
        candidate_doc["results_data"] = results_data
        candidate_doc["is_cancelled"] = False
        if is_prelim:
            candidate_doc["results_status"] = "PROVISIONAL"
        else:
            # Usuwamy PROVISIONAL — czyste wyniki wstępnie zapisane z LIVE; oficjalny scrapper zaktualizuje później jeśli przyjdą nowe
            candidate_doc.pop("results_status", None)
        candidate_doc["results_source"] = "LIVE"
        candidate_doc["live_finished_at"] = now_utc
        candidate_doc["results_first_seen_at"] = existing_doc.get("results_first_seen_at") or now_utc
        candidate_doc["auto_refresh_exhausted"] = False
        candidate_doc["last_checked"] = now_utc
        candidate_doc["scrape_status"] = "OK"
        candidate_doc["checksum"] = generate_full_checksum(candidate_doc)

        await db[target_collection].replace_one({"_id": target_id}, candidate_doc, upsert=True)
        if not is_prelim:
            await db["sessions_review"].delete_one({"_id": target_id})

        if (not is_prelim) and _normalize_session_type(candidate_doc) == "COMPETITION":
            await notify_season_started_for_session(db, candidate_doc)
            label = f"{candidate_doc.get('event_place') or ''} ({candidate_doc.get('date') or ''})".strip()
            await mark_model_needs_retrain(db, session_label=label)
        saved = True
        status_str = "saved_live"
    else:
        if not is_redirected and not is_prelim:
            await db["sessions"].update_one(
                {"_id": target_id},
                {"$set": {"live_finished_at": now_utc, "last_checked": now_utc}},
            )
        saved = False
        status_str = "finished_no_results"

    if not is_redirected and not is_prelim:
        codex_val = _normalize_codex(snapshot.get("codex") or base_doc.get("codex"))
        if codex_val:
            _R1_ENTRIES_CACHE.pop(codex_val, None)
    clear_cache("short")
    clear_cache("medium")
    _get_live_cache().clear()
    _clear_live_status_cache_hook()
    return {
        "status": status_str,
        "saved": saved,
        "session_id": str(target_id),
        "redirected": is_redirected,
        "collection": target_collection,
    }
