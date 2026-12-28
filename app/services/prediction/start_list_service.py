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


_DISQUALIFIED_QUA_STATUSES = {"DNS", "DSQ", "DQ", "DNF", "NPS", "SCR", "DISQ", "DISQUALIFIED"}


async def detect_qualified_fis_codes_from_qua(
    db,
    hill_place: str,
    target_date_str: str,
    competition_type: str = "WC",
    hill_type: str = "LARGE",
) -> Tuple[List[int], str]:
    """
    Jeśli kwalifikacje (QUA) dla danego konkursu już się odbyły i mają wyniki w bazie,
    zwraca wyłącznie zawodników, którzy awansowali do konkursu (TOP 50 na skoczni normalnej/dużej,
    TOP 40 na skoczni mamuciej — wykluczając DNS/DSQ/DNF oraz tych spoza limitu awansu, np. >50).
    """
    if db is None or not hill_place or not target_date_str:
        return [], ""

    try:
        t_dt = datetime.date.fromisoformat(target_date_str[:10])
    except ValueError:
        return [], ""

    clean_place = hill_place.strip()
    target_cat = (competition_type or "WC").upper().strip()
    min_date = (t_dt - datetime.timedelta(days=2)).isoformat()
    max_date = t_dt.isoformat()

    q: Dict[str, Any] = {
        "event_place": {"$regex": f"^{re.escape(clean_place)}$", "$options": "i"},
        "date": {"$gte": min_date, "$lte": max_date},
        "session_type": {"$in": ["QUA", "QUALIFICATION"]},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
        "results_data.results.19": {"$exists": True},
    }
    if target_cat:
        q["category_code"] = target_cat

    qua_doc = await db["sessions"].find_one(
        q,
        {"_id": 1, "date": 1, "title": 1, "results_data.results": 1},
        sort=[("date", -1), ("time", -1)],
    )
    if not qua_doc:
        return [], ""

    rows = (qua_doc.get("results_data") or {}).get("results") or []
    cutoff = 40 if str(hill_type or "").upper() == "FLYING" else 50

    qualified: List[Tuple[int, int]] = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        status_up = str(row.get("status") or "").strip().upper()
        if status_up in _DISQUALIFIED_QUA_STATUSES:
            continue
        rk_raw = row.get("rank")
        if rk_raw is None:
            continue
        try:
            rk = int(str(rk_raw).strip().rstrip("."))
        except (TypeError, ValueError):
            continue
        if rk < 1 or rk > cutoff:
            continue
        fc_raw = row.get("fis_code")
        if fc_raw is None:
            continue
        try:
            fc = int(str(fc_raw).strip())
        except (TypeError, ValueError):
            continue
        if fc in seen:
            continue
        seen.add(fc)
        qualified.append((rk, fc))

    if len(qualified) < 20:
        return [], ""

    # Odwrotna kolejność miejsc z kwalifikacji (50 -> 1, jak na liście startowej konkursu)
    qualified.sort(key=lambda item: -item[0])
    label = f"Kwalifikacje {str(qua_doc.get('date') or '')[:10]} (TOP {cutoff})".strip()
    return [fc for _, fc in qualified], label


async def detect_start_list_fis_codes_for_event(
    db,
    hill_place: str,
    target_date_str: str,
    competition_type: str = "WC",
    hill_type: str = "LARGE",
) -> Tuple[List[int], str]:
    """
    Sprawdza czy w bazie dla danego weekendu/konkursu opublikowano oficjalną listę startową PDF
    ('Start List' w type lub filename_and_size) lub wyniki zakończonych kwalifikacji (QUA).
    Kolejność priorytetów dla konkursu:
    1) Oficjalny PDF Start List 1st Round / Competition
    2) Zakończone wyniki QUA (ściśle TOP 50 / TOP 40, wyklucza zawodników, którzy odpadli!)
    3) Zapisany / sparsowany PDF Start List Training & Qualification
    """
    if db is None or not hill_place or not target_date_str:
        return [], ""

    clean_place = hill_place.strip()
    ht_key = str(hill_type or "LARGE").upper()
    cache_key = f"start_list_{clean_place.lower()}_{target_date_str}_{competition_type.upper()}_{ht_key}"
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

    comp_pdf_candidates: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    other_pdf_candidates: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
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

            is_comp_pdf = (
                "1st round" in combined
                or "first round" in combined
                or ("competition" in combined and "qualification" not in combined)
                or (s_type == "COMPETITION" and "qualification" not in combined and "training" not in combined)
            )
            score = 0
            if target_cat and s_cat == target_cat:
                score += 20
            if s_date == target_date_str[:10]:
                score += 10
            if is_comp_pdf:
                score += 8
                comp_pdf_candidates.append((score, doc, s))
            else:
                if s_type == "QUA" or "qualification" in combined:
                    score += 4
                if "training" in combined and "qualification" not in combined:
                    score -= 3
                other_pdf_candidates.append((score, doc, s))

    # 1) Jeśli nie ma dedykowanego PDF-a 1. serii konkursu, a kwalifikacje QUA już się zakończyły -> użyj strictly TOP 50 / TOP 40 z QUA!
    if not comp_pdf_candidates:
        qua_codes, qua_label = await detect_qualified_fis_codes_from_qua(
            db,
            hill_place=clean_place,
            target_date_str=target_date_str,
            competition_type=target_cat,
            hill_type=ht_key,
        )
        if qua_codes:
            result = (qua_codes, qua_label)
            set_cached_value("medium", cache_key, result)
            return result

    candidates = comp_pdf_candidates or other_pdf_candidates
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
