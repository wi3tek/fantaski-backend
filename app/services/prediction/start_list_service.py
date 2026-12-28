import datetime
import gc
import io
import re
from typing import Any, Dict, List, Tuple

import pymupdf

from app.infrastructure.cache import get_cached_value, set_cached_value
from app.services.scrapers.http_client import safe_get
from app.services.scrapers.sync_coordinator import run_in_scraper_executor


def _extract_and_match_start_list_sync(pdf_bytes: bytes, active_athletes: List[Dict[str, Any]]) -> List[int]:
    """Synchroniczna ekstrakcja tekstu z PDF listy startowej i dopasowanie kodów FIS (w SCRAPER_EXECUTOR)."""
    pdf_doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    try:
        pdf_text = "\n".join(page.get_text("text") for page in pdf_doc)
    finally:
        try:
            pdf_doc.close()
        except Exception:
            pass
        gc.collect()

    if not pdf_text.strip():
        return []

    positions: List[Tuple[int, int]] = []
    seen_codes = set()
    pdf_upper = pdf_text.upper()

    for ath in active_athletes:
        raw_fc = ath.get("fis_code")
        if raw_fc is None:
            continue
        try:
            fc_int = int(raw_fc)
        except (ValueError, TypeError):
            continue
        if fc_int in seen_codes:
            continue

        m = re.search(rf"(?<!\d){fc_int}(?!\d)", pdf_text)
        if m:
            seen_codes.add(fc_int)
            positions.append((m.start(), fc_int))
            continue

        full_name = str(ath.get("full_name") or "").strip().upper()
        if len(full_name) >= 5:
            idx = pdf_upper.find(full_name)
            if idx != -1:
                seen_codes.add(fc_int)
                positions.append((idx, fc_int))

    if len(positions) < 10:
        return []

    positions.sort(key=lambda pair: pair[0])
    return [fc for _, fc in positions]


async def detect_start_list_fis_codes_for_event(
    db,
    hill_place: str,
    target_date_str: str,
    competition_type: str = "WC",
) -> Tuple[List[int], str]:
    """
    Sprawdza czy w bazie dla danego weekendu/konkursu opublikowano oficjalną listę startową PDF
    ('Start List'). Jeśli tak, zwraca uporządkowaną listę fis_code potwierdzonych zawodników.
    """
    if db is None or not hill_place or not target_date_str:
        return [], ""

    clean_place = hill_place.strip()
    cache_key = f"start_list_{clean_place.lower()}_{target_date_str}_{competition_type.upper()}"
    cached = get_cached_value("medium", cache_key)
    if cached is not None:
        return cached

    try:
        t_dt = datetime.date.fromisoformat(target_date_str[:10])
    except ValueError:
        return [], ""

    target_cat = (competition_type or "WC").upper().strip()
    min_date = (t_dt - datetime.timedelta(days=3)).isoformat()
    sess_query: Dict[str, Any] = {
        "event_place": {"$regex": f"^{re.escape(clean_place)}$", "$options": "i"},
        "date": {"$gte": min_date, "$lte": target_date_str[:10]},
        "documents.0": {"$exists": True},
    }
    if target_cat == "COC":
        sess_query["category_code"] = "COC"

    sessions = await db["sessions"].find(
        sess_query,
        {"date": 1, "time": 1, "session_type": 1, "category_code": 1, "documents": 1},
    ).sort([("date", -1), ("time", -1)]).to_list(length=20)

    candidates: List[Tuple[int, Dict[str, Any]]] = []
    for s in sessions:
        s_date = str(s.get("date") or "")[:10]
        s_type = str(s.get("session_type") or "").upper()
        s_cat = str(s.get("category_code") or "").upper().strip()

        # Nie mieszaj list startowych między kategoriami (np. COC nie może trafić do WC ani odwrotnie)
        if target_cat == "COC" and s_cat != "COC":
            continue
        if target_cat and s_cat and s_cat != target_cat:
            continue

        for doc in s.get("documents") or []:
            doc_type = str(doc.get("type") or "")
            doc_name = str(doc.get("filename_and_size") or "")
            url = str(doc.get("url") or "").strip()
            combined = f"{doc_type} {doc_name}".lower()
            if not url or "start list" not in combined:
                continue

            # Priorytet: zgodna kategoria + dzisiejsza lista startowa do konkursu/kwalifikacji > lista startowa treningu
            score = 0
            if target_cat and s_cat == target_cat:
                score += 20
            if s_date == target_date_str[:10]:
                score += 10
            if s_type == "COMPETITION" or "1st round" in combined or "competition" in combined:
                score += 6
            elif s_type == "QUA" or "qualification" in combined:
                score += 4
            if "training" in combined or "trial" in combined:
                score -= 3
            candidates.append((score, doc))

    if not candidates:
        return [], ""

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_doc = candidates[0][1]
    pdf_url = str(best_doc.get("url") or "").strip()
    source_label = str(best_doc.get("type") or "Start List").strip()

    resp = await _fetch_pdf_async(pdf_url)
    if not resp:
        return [], ""

    active_athletes = await db["athletes"].find(
        {"status": "Active"},
        {"_id": 0, "fis_code": 1, "full_name": 1},
    ).to_list(length=2000)

    try:
        ordered_codes = await run_in_scraper_executor(_extract_and_match_start_list_sync, resp, active_athletes)
    except Exception:
        return [], ""

    if not ordered_codes:
        return [], ""

    result = (ordered_codes, source_label)
    set_cached_value("medium", cache_key, result)
    return result


async def _fetch_pdf_async(url: str) -> bytes:
    def _get() -> bytes:
        r = safe_get(url, timeout=15.0)
        return r.content if r and r.status_code == 200 else b""

    try:
        return await run_in_scraper_executor(_get)
    except Exception:
        return b""
