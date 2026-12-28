import datetime
import gc
import io
import re
import unicodedata
from typing import Any, Dict, List, Tuple

import pymupdf

from app.infrastructure.cache import get_cached_value, set_cached_value
from app.services.scrapers.http_client import safe_get
from app.services.scrapers.sync_coordinator import run_in_scraper_executor


def _norm_ascii(text: str) -> str:
    s = str(text or "").strip().upper()
    s = s.replace("Ł", "L").replace("Ø", "O").replace("ß", "SS").replace("Æ", "AE")
    decomposed = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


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
    pdf_ascii = _norm_ascii(pdf_text)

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
                continue

            ascii_name = _norm_ascii(full_name)
            idx_ascii = pdf_ascii.find(ascii_name)
            if idx_ascii != -1:
                seen_codes.add(fc_int)
                positions.append((idx_ascii, fc_int))
                continue

            # Dopasuj odwrócony układ "IMIE NAZWISKO" jeśli w PDF lub bazie kolejność jest inna
            parts = ascii_name.split()
            if len(parts) == 2:
                rev = f"{parts[1]} {parts[0]}"
                idx_rev = pdf_ascii.find(rev)
                if idx_rev != -1:
                    seen_codes.add(fc_int)
                    positions.append((idx_rev, fc_int))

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
    ('Start List' w type lub filename_and_size). Zapisuje sparsowaną listę na dokumencie sesji,
    aby uniknąć wielokrotnego pobierania i parsowania tego samego PDF-a.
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
    min_date = (t_dt - datetime.timedelta(days=4)).isoformat()
    max_date = (t_dt + datetime.timedelta(days=2)).isoformat()
    sess_query: Dict[str, Any] = {
        "event_place": {"$regex": f"^{re.escape(clean_place)}$", "$options": "i"},
        "date": {"$gte": min_date, "$lte": max_date},
        "documents.0": {"$exists": True},
    }
    if target_cat == "COC":
        sess_query["category_code"] = "COC"

    sessions = await db["sessions"].find(
        sess_query,
        {
            "_id": 1,
            "date": 1,
            "time": 1,
            "session_type": 1,
            "category_code": 1,
            "documents": 1,
            "start_list_fis_codes": 1,
            "start_list_label": 1,
            "start_list_source_url": 1,
        },
    ).sort([("date", -1), ("time", -1)]).to_list(length=25)

    candidates: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    for s in sessions:
        s_date = str(s.get("date") or "")[:10]
        s_type = str(s.get("session_type") or "").upper()
        s_cat = str(s.get("category_code") or "").upper().strip()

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

            score = 0
            if target_cat and s_cat == target_cat:
                score += 20
            if s_date == target_date_str[:10]:
                score += 10
            if s_type == "COMPETITION" or "1st round" in combined or "competition" in combined:
                score += 6
            elif s_type == "QUA" or "qualification" in combined:
                score += 4
            if "training" in combined and "qualification" not in combined:
                score -= 3
            candidates.append((score, doc, s))

    if not candidates:
        return [], ""

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_doc, best_sess = candidates[0]
    pdf_url = str(best_doc.get("url") or "").strip()
    source_label = str(best_doc.get("filename_and_size") or best_doc.get("type") or "Start List").strip()

    # Użyj zapisanej listy z MongoDB jeśli pochodzi z tego samego URL PDF (0 ms, bez ponownego parsowania!)
    saved_codes = best_sess.get("start_list_fis_codes")
    saved_url = str(best_sess.get("start_list_source_url") or "").strip()
    if isinstance(saved_codes, list) and len(saved_codes) >= 10 and saved_url == pdf_url:
        saved_label = str(best_sess.get("start_list_label") or source_label).strip()
        result = ([int(c) for c in saved_codes if c is not None], saved_label)
        set_cached_value("medium", cache_key, result)
        return result

    resp = await _fetch_pdf_async(pdf_url)
    if not resp:
        return [], ""

    active_athletes = await db["athletes"].find(
        {"status": "Active", "isDisabled": {"$ne": True}},
        {"_id": 0, "fis_code": 1, "full_name": 1},
    ).to_list(length=2000)

    try:
        ordered_codes = await run_in_scraper_executor(_extract_and_match_start_list_sync, resp, active_athletes)
    except Exception:
        return [], ""

    if not ordered_codes:
        return [], ""

    # Zapisz sparsowaną listę na sesji w MongoDB
    try:
        await db["sessions"].update_one(
            {"_id": best_sess["_id"]},
            {
                "$set": {
                    "start_list_fis_codes": ordered_codes,
                    "start_list_label": source_label,
                    "start_list_source_url": pdf_url,
                    "start_list_parsed_at": datetime.datetime.now(datetime.timezone.utc),
                }
            },
        )
    except Exception:
        pass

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
