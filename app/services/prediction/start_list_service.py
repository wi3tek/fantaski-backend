import datetime
import io
import re
from typing import Any, Dict, List, Tuple

import fitz

from app.infrastructure.cache import get_cached_value, set_cached_value
from app.services.scrapers.http_client import safe_get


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

    min_date = (t_dt - datetime.timedelta(days=3)).isoformat()
    sessions = await db["sessions"].find(
        {
            "event_place": {"$regex": f"^{re.escape(clean_place)}$", "$options": "i"},
            "date": {"$gte": min_date, "$lte": target_date_str[:10]},
            "documents.0": {"$exists": True},
        },
        {"date": 1, "time": 1, "session_type": 1, "category_code": 1, "documents": 1},
    ).sort([("date", -1), ("time", -1)]).to_list(length=20)

    candidates: List[Tuple[int, Dict[str, Any]]] = []
    for s in sessions:
        s_date = str(s.get("date") or "")[:10]
        s_type = str(s.get("session_type") or "").upper()
        for doc in s.get("documents") or []:
            doc_type = str(doc.get("type") or "")
            doc_name = str(doc.get("filename_and_size") or "")
            url = str(doc.get("url") or "").strip()
            combined = f"{doc_type} {doc_name}".lower()
            if not url or "start list" not in combined:
                continue

            # Priorytet: dzisiejsza lista startowa do konkursu/kwalifikacji > lista startowa treningu
            score = 0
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

    try:
        with fitz.open(stream=io.BytesIO(resp), filetype="pdf") as pdf_doc:
            pdf_text = "\n".join(page.get_text("text") for page in pdf_doc)
    except Exception:
        return [], ""

    if not pdf_text.strip():
        return [], ""

    active_athletes = await db["athletes"].find(
        {"status": "Active"},
        {"fis_code": 1, "full_name": 1},
    ).to_list(length=2000)

    # Dopasowanie po fis_code w tekście PDF (zachowujemy kolejność z listy startowej)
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
        return [], ""

    positions.sort(key=lambda pair: pair[0])
    ordered_codes = [fc for _, fc in positions]
    result = (ordered_codes, source_label)
    set_cached_value("medium", cache_key, result)
    return result


async def _fetch_pdf_async(url: str) -> bytes:
    import asyncio

    def _get() -> bytes:
        r = safe_get(url, timeout=15.0)
        return r.content if r and r.status_code == 200 else b""

    try:
        return await asyncio.to_thread(_get)
    except Exception:
        return b""
