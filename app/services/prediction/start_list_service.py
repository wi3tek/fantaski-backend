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


def _parse_qua_rank(rk_raw: Any) -> int | None:
    if rk_raw is None:
        return None
    m = re.match(r"^[=*#\s]*(\d+)", str(rk_raw).strip())
    if not m:
        return None
    val = int(m.group(1))
    return val if val >= 1 else None


def _parse_qua_points(row: Dict[str, Any]) -> float | None:
    raw = row.get("total_points")
    if raw is None and isinstance(row.get("jumps"), list) and row["jumps"]:
        j0 = row["jumps"][0]
        if isinstance(j0, dict):
            raw = j0.get("points")
    if raw is None:
        return None
    try:
        return round(float(str(raw).strip().replace(",", ".")), 2)
    except (TypeError, ValueError):
        return None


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
    TOP 40 na skoczni mamuciej — wykluczając DNS/DSQ/DNF oraz obsługując remisy ex aequo).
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
        {"_id": 1, "date": 1, "title": 1, "hillType": 1, "hillSize": 1, "results_data.results": 1},
        sort=[("date", -1), ("time", -1)],
    )
    if not qua_doc:
        return [], ""

    rows = (qua_doc.get("results_data") or {}).get("results") or []
    try:
        doc_hs = int(qua_doc.get("hillSize") or 0)
    except (TypeError, ValueError):
        doc_hs = 0
    is_flying = (
        str(hill_type or "").upper() == "FLYING"
        or str(qua_doc.get("hillType") or "").upper() == "FLYING"
        or doc_hs >= 185
    )
    cutoff = 40 if is_flying else 50

    candidates: List[Tuple[int | None, float | None, int, int]] = []
    seen = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        status_up = str(row.get("status") or "").strip().upper()
        if status_up in _DISQUALIFIED_QUA_STATUSES:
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
        rk = _parse_qua_rank(row.get("rank"))
        pts = _parse_qua_points(row)
        candidates.append((rk, pts, idx, fc))

    if len(candidates) < 20:
        return [], ""

    ranked_count = sum(1 for rk, _, _, _ in candidates if rk is not None)
    qualified: List[Tuple[int, float, int, int]] = []

    if ranked_count >= 20:
        ranked_qualified = [
            (rk, pts, idx, fc)
            for rk, pts, idx, fc in candidates
            if rk is not None and 1 <= rk <= cutoff
        ]
        cutoff_pts: float | None = None
        at_cutoff_pts = [pts for rk, pts, _, _ in ranked_qualified if rk == cutoff and pts is not None]
        if at_cutoff_pts:
            cutoff_pts = min(at_cutoff_pts)
        elif len(ranked_qualified) >= cutoff:
            pts_vals = [pts for _, pts, _, _ in ranked_qualified if pts is not None]
            if pts_vals:
                cutoff_pts = min(pts_vals)

        for rk, pts, idx, fc in candidates:
            if rk is not None:
                if 1 <= rk <= cutoff:
                    qualified.append((rk, pts if pts is not None else 0.0, idx, fc))
            elif pts is not None and (cutoff_pts is None or pts >= cutoff_pts - 1e-6):
                eff_rk = cutoff if cutoff_pts is not None else (len(ranked_qualified) + 1)
                qualified.append((eff_rk, pts, idx, fc))
    else:
        # Gdy brakuje rankingu w rekordach QUA, wylicz klasyfikację po nocie z obsługą remisów ex aequo
        scored = [
            (pts, idx, fc)
            for _, pts, idx, fc in candidates
            if pts is not None
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        prev_pts: float | None = None
        prev_rk = 0
        for pos, (pts, idx, fc) in enumerate(scored, start=1):
            eff_rk = prev_rk if (prev_pts is not None and abs(pts - prev_pts) <= 1e-6) else pos
            prev_pts = pts
            prev_rk = eff_rk
            if eff_rk <= cutoff:
                qualified.append((eff_rk, pts, idx, fc))

    if len(qualified) < 20:
        return [], ""

    # Odwrotna kolejność miejsc z kwalifikacji (50 -> 1, jak na liście startowej konkursu)
    qualified.sort(key=lambda item: (-item[0], item[1], -item[2]))
    label = f"Kwalifikacje {str(qua_doc.get('date') or '')[:10]} (TOP {cutoff})".strip()
    return [fc for _, _, _, fc in qualified], label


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


_KO_PDF_SKIP_LINE_MARKERS = (
    "HILL RECORD",
    "JURY",
    "TECHNICAL DELEGATE",
    "RACE DIRECTOR",
    "EQUIPMENT CONTROL",
    "STARTLIST",
    "START LIST",
    "WEATHER",
)


def _build_name_variants(name: str) -> List[str]:
    ascii_name = _norm_ascii(name)
    if len(ascii_name) < 4:
        return []
    variants = [ascii_name]
    parts = ascii_name.split()
    if len(parts) >= 2:
        variants.append(f"{' '.join(parts[1:])} {parts[0]}")
        variants.append(f"{parts[-1]} {' '.join(parts[:-1])}")
    seen: set = set()
    out: List[str] = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def extract_ko_startlist_order_from_pdf(
    pdf_bytes: bytes,
    qualified_athletes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Parsuje oficjalny PDF Start List 1. serii konkursu KO (SLR1) i zwraca listę
    dokładnie 50 zawodników w kolejności startowej 1. serii: [c1, f1, ..., c25, f25].
    W razie niejednoznaczności lub niepoprawnej struktury par KO zwraca [].
    """
    if not pdf_bytes or len(qualified_athletes) < 50:
        return []

    pdf_doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    lines: List[str] = []
    try:
        for page in pdf_doc:
            words = page.get_text("words")
            if words:
                words_sorted = sorted(words, key=lambda w: (round(w[1] / 5) * 5, w[0]))
                curr_y = None
                curr_words: List[str] = []
                for w in words_sorted:
                    y = round(w[1] / 5) * 5
                    if curr_y is None:
                        curr_y = y
                    if y != curr_y:
                        lines.append(" ".join(curr_words))
                        curr_words = [w[4]]
                        curr_y = y
                    else:
                        curr_words.append(w[4])
                if curr_words:
                    lines.append(" ".join(curr_words))
            else:
                lines.extend(page.get_text("text").splitlines())
    finally:
        try:
            pdf_doc.close()
        except Exception:
            pass
        gc.collect()

    if not lines:
        return []

    prepared = []
    for ath in qualified_athletes:
        name = str(ath.get("name") or "").strip()
        country = str(ath.get("country") or "").strip().upper()
        fc = ath.get("fis_code")
        try:
            fc_int = int(fc) if fc is not None else None
        except (TypeError, ValueError):
            fc_int = None
        variants = _build_name_variants(name)
        name_tokens = [tok for tok in _norm_ascii(name).split() if len(tok) >= 3]
        if not variants and fc_int is None:
            continue
        prepared.append({
            "ath": ath,
            "fc_int": fc_int,
            "country": country,
            "variants": variants,
            "tokens": name_tokens,
        })

    matched_entries: List[Tuple[int, int, Dict[str, Any]]] = []
    seen_ids: set = set()

    for line_idx, raw_line in enumerate(lines):
        line_ascii = _norm_ascii(raw_line)
        if not line_ascii:
            continue
        if any(marker in line_ascii for marker in _KO_PDF_SKIP_LINE_MARKERS):
            continue

        for entry in prepared:
            ath_id = id(entry["ath"])
            if ath_id in seen_ids:
                continue

            country = entry["country"]
            has_country = bool(country and re.search(rf"\b{re.escape(country)}\b", line_ascii))

            match_pos: int | None = None
            for variant in entry["variants"]:
                m_var = re.search(rf"(?<![A-Z]){re.escape(variant)}(?![A-Z])", line_ascii)
                if m_var and (not country or has_country):
                    match_pos = m_var.start()
                    break

            if match_pos is None and entry["fc_int"] is not None and entry["fc_int"] >= 1000:
                m_fc = re.search(rf"(?<!\d){entry['fc_int']}(?!\d)", line_ascii)
                if m_fc:
                    has_tok = any(re.search(rf"\b{re.escape(tok)}\b", line_ascii) for tok in entry["tokens"])
                    if has_country or has_tok:
                        match_pos = m_fc.start()

            if match_pos is not None:
                seen_ids.add(ath_id)
                matched_entries.append((line_idx, match_pos, entry["ath"]))

    if len(matched_entries) != 50:
        return []

    matched_entries.sort(key=lambda item: (item[0], item[1]))
    ordered = [item[2] for item in matched_entries]

    # Walidacja struktury KO (w parach [challenger, favorite] faworyt ma zazwyczaj >= pkt niż rywal)
    valid_direction = 0
    comparable_pairs = 0
    for idx in range(0, 50, 2):
        pts_c = ordered[idx].get("qua_points")
        pts_f = ordered[idx + 1].get("qua_points")
        if pts_c is not None and pts_f is not None:
            comparable_pairs += 1
            if float(pts_f) + 1e-6 >= float(pts_c):
                valid_direction += 1

    if comparable_pairs >= 20 and valid_direction < 18:
        return []

    return ordered
