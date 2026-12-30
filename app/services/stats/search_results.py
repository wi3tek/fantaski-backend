# app/services/stats/search_results.py
import re
import unicodedata
from collections import defaultdict
from typing import Any, Iterable, Optional

_POLISH_TRANSLATION = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻß", "acelnoszzACELNOSZZs")

_DIACRITIC_REGEX_CLASSES = {
    "a": "[aąäáàâå]",
    "c": "[cćčç]",
    "e": "[eęéèêěë]",
    "i": "[iíìîï]",
    "l": "[lłĺľ]",
    "n": "[nńňñ]",
    "o": "[oóöøòôõ]",
    "s": "[sśšß]",
    "u": "[uüúùû]",
    "y": "[yýÿ]",
    "z": "[zżźž]",
}


def normalize_athlete_name(name: Optional[str]) -> str:
    """Normalizuje nazwisko skoczka (usuwa znaki diakrytyczne, nadmiarowe spacje i wielkość liter)."""
    if not name:
        return ""
    text = str(name).translate(_POLISH_TRANSLATION)
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    ascii_text = re.sub(r"[^a-zA-Z0-9\s-]", " ", ascii_text)
    return re.sub(r"\s+", " ", ascii_text).strip().lower()


def _token_key(norm_name: str) -> str:
    tokens = [tok for tok in re.split(r"[\s-]+", norm_name) if tok]
    return " ".join(sorted(tokens)) if tokens else ""


def _fold_ascii(name: str) -> str:
    text = str(name).translate(_POLISH_TRANSLATION)
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _name_to_flexible_regex_fragment(name: str) -> str:
    """Buduje elastyczny wzorzec regex dopasowujący spacje, wielkość liter i podstawowe znaki diakrytyczne."""
    folded = _fold_ascii(re.sub(r"\s+", " ", name.strip()))
    parts: list[str] = []
    for ch in folded:
        if ch.isspace():
            parts.append(r"\s+")
        else:
            low = ch.lower()
            if low in _DIACRITIC_REGEX_CLASSES:
                parts.append(_DIACRITIC_REGEX_CLASSES[low])
            else:
                parts.append(re.escape(ch))
    return "".join(parts)


def _build_chunked_name_regexes(names: Iterable[str], chunk_size: int = 60) -> list[str]:
    fragments = [_name_to_flexible_regex_fragment(n) for n in names if n and n.strip()]
    fragments = [f for f in fragments if f]
    if not fragments:
        return []
    regexes: list[str] = []
    for i in range(0, len(fragments), chunk_size):
        chunk = fragments[i : i + chunk_size]
        regexes.append(rf"^\s*(?:{'|'.join(chunk)})\s*$")
    return regexes


def _build_expanded_name_variants(names: Iterable[str]) -> list[str]:
    variants: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        if val and val not in seen:
            seen.add(val)
            variants.append(val)

    for raw in names:
        clean = re.sub(r"\s+", " ", str(raw or "").strip())
        if not clean:
            continue
        folded = _fold_ascii(clean)
        for base in (clean, folded):
            _add(base)
            _add(base.upper())
            _add(base.lower())
            _add(base.title())
            tokens = base.split(" ")
            if len(tokens) == 2:
                swapped = f"{tokens[1]} {tokens[0]}"
                _add(swapped)
                _add(swapped.upper())
                _add(swapped.lower())
                _add(swapped.title())
    return variants


def _round_sort_value(round_val: Any) -> int:
    if isinstance(round_val, int):
        return round_val
    if isinstance(round_val, float):
        return int(round_val)
    if isinstance(round_val, str):
        m = re.match(r"^\s*(-?\d+)", round_val)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                return 0
    return 0


def _normalize_fis_code_key(raw_code: Any) -> Optional[str]:
    if raw_code is None or isinstance(raw_code, bool):
        return None
    text = str(raw_code).strip()
    if not text:
        return None
    try:
        return str(int(text))
    except ValueError:
        return text


async def _resolve_athlete_fis_codes(
    db: Any,
    clean_names: list[str],
    explicit_fis_codes: list[int],
) -> tuple[dict[str, str], list[Any]]:
    """
    Próbuje powiązać nazwiska (i opcjonalne fis_code) z rekordami w kolekcji `athletes`,
    aby dopasowanie w `sessions` działało również po `fis_code`.
    Zwraca `(fis_key -> canonical_name, fis_code_variants)`.
    """
    fis_to_canonical: dict[str, str] = {}
    fis_code_variants: list[Any] = []
    seen_variants: set[tuple[type, Any]] = set()

    def _add_fis_variant(raw_fc: Any) -> Optional[str]:
        key = _normalize_fis_code_key(raw_fc)
        if not key:
            return None
        candidates: list[Any] = [key]
        if key.isdigit():
            candidates.append(int(key))
        for cand in candidates:
            sig = (type(cand), cand)
            if sig not in seen_variants:
                seen_variants.add(sig)
                fis_code_variants.append(cand)
        return key

    for fc in explicit_fis_codes:
        _add_fis_variant(fc)

    if not clean_names and not explicit_fis_codes:
        return fis_to_canonical, fis_code_variants

    norm_to_canonical = {normalize_athlete_name(n): n for n in clean_names if normalize_athlete_name(n)}
    token_counts: dict[str, int] = defaultdict(int)
    token_to_canonical: dict[str, str] = {}
    for n in clean_names:
        tk = _token_key(normalize_athlete_name(n))
        if tk:
            token_counts[tk] += 1
            token_to_canonical[tk] = n
    unique_token_to_canonical = {
        tk: cname for tk, cname in token_to_canonical.items() if token_counts[tk] == 1
    }

    try:
        athletes_col = db["athletes"]
    except Exception:
        return fis_to_canonical, fis_code_variants

    if athletes_col is None:
        return fis_to_canonical, fis_code_variants

    or_clauses: list[dict[str, Any]] = []
    if clean_names:
        or_clauses.append({"full_name": {"$in": _build_expanded_name_variants(clean_names)}})
    if fis_code_variants:
        or_clauses.append({"fis_code": {"$in": fis_code_variants}})

    if not or_clauses:
        return fis_to_canonical, fis_code_variants

    try:
        query = or_clauses[0] if len(or_clauses) == 1 else {"$or": or_clauses}
        cursor = athletes_col.find(query, {"_id": 0, "fis_code": 1, "full_name": 1})
        docs = await cursor.to_list(length=None)
    except Exception:
        return fis_to_canonical, fis_code_variants

    for doc in docs or []:
        if not isinstance(doc, dict):
            continue
        fc_key = _add_fis_variant(doc.get("fis_code"))
        if not fc_key:
            continue
        full_name = str(doc.get("full_name") or "").strip()
        if not full_name:
            continue
        if full_name in clean_names:
            fis_to_canonical[fc_key] = full_name
            continue
        norm_full = normalize_athlete_name(full_name)
        if norm_full in norm_to_canonical:
            fis_to_canonical[fc_key] = norm_to_canonical[norm_full]
            continue
        tk_full = _token_key(norm_full)
        if tk_full in unique_token_to_canonical:
            fis_to_canonical[fc_key] = unique_token_to_canonical[tk_full]
        elif not clean_names:
            fis_to_canonical[fc_key] = full_name

    return fis_to_canonical, fis_code_variants


async def search_athlete_results(
    db,
    names=None,
    place=None,
    hill_type=None,
    date_from=None,
    date_to=None,
    category=None,
    limit=None,
    session_type=None,
    fis_codes=None,
):
    """
    Przeszukuje kolekcję 'sessions' w bazie MongoDB według podanych kryteriów.
    Ogranicza wyniki do dokładnie N ostatnich możliwych skoków (serii/rund),
    pomija puste/odwołane sesje i odpornie dopasowuje nazwiska oraz kody FIS.
    """
    clean_names: list[str] = []
    seen_clean_names: set[str] = set()
    for raw_n in names or []:
        if raw_n is None:
            continue
        trimmed = str(raw_n).strip()
        if trimmed and trimmed not in seen_clean_names:
            seen_clean_names.add(trimmed)
            clean_names.append(trimmed)

    explicit_fis_codes: list[int] = []
    for raw_fc in fis_codes or []:
        if raw_fc is None or isinstance(raw_fc, bool):
            continue
        try:
            explicit_fis_codes.append(int(raw_fc))
        except (TypeError, ValueError):
            continue

    has_athlete_filter = bool(clean_names or explicit_fis_codes)

    fis_to_canonical, fis_code_variants = await _resolve_athlete_fis_codes(
        db, clean_names, explicit_fis_codes
    )

    # --- 1. BUDOWANIE ZAPYTANIA $match (FILTROWANIE W BAZIE) ---
    match_stage: dict[str, Any] = {
        "results_data.results.0": {"$exists": True},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
    }

    if place and str(place).strip():
        match_stage["event_place"] = {"$regex": re.escape(str(place).strip()), "$options": "i"}

    if category:
        if isinstance(category, list) and len(category) > 0:
            match_stage["category_code"] = {"$in": category}
        elif not isinstance(category, list):
            match_stage["category_code"] = category

    if hill_type and str(hill_type).strip():
        match_stage["hillType"] = str(hill_type).strip()

    if session_type and str(session_type).strip():
        match_stage["session_type"] = {"$regex": re.escape(str(session_type).strip()), "$options": "i"}

    if date_from or date_to:
        date_filter: dict[str, Any] = {}
        if date_from and str(date_from).strip():
            date_filter["$gte"] = str(date_from).strip()
        if date_to and str(date_to).strip():
            date_filter["$lte"] = str(date_to).strip()
        if date_filter:
            match_stage["date"] = date_filter

    if has_athlete_filter:
        elem_match_or: list[dict[str, Any]] = []
        if fis_code_variants:
            elem_match_or.append({"fis_code": {"$in": fis_code_variants}})
        if clean_names:
            expanded_variants = _build_expanded_name_variants(clean_names)
            if expanded_variants:
                elem_match_or.append({"name": {"$in": expanded_variants}})
            for regex_pattern in _build_chunked_name_regexes(clean_names):
                elem_match_or.append({"name": {"$regex": regex_pattern, "$options": "i"}})

        if len(elem_match_or) == 1:
            match_stage["results_data.results"] = {"$elemMatch": elem_match_or[0]}
        elif elem_match_or:
            match_stage["results_data.results"] = {"$elemMatch": {"$or": elem_match_or}}

    pipeline: list[dict[str, Any]] = [{"$match": match_stage}]

    # --- 2. SORTOWANIE SESJI I BEZPIECZNY BUFOR PRZED PODZIAŁEM NA RUNDY ---
    pipeline.append({"$sort": {"date": -1, "time": -1}})

    parsed_limit: Optional[int] = None
    if limit is not None:
        try:
            cand = int(limit)
            if cand > 0:
                parsed_limit = cand
        except (TypeError, ValueError):
            parsed_limit = None

    # Bufor 4x (min. 60, max. 300) gwarantuje zebranie co najmniej `limit` rund z realnymi skokami
    # nawet wtedy, gdy część dopasowanych sesji to sesje 1-seryjne lub pojedynczy zawodnik ma DNS/DSQ.
    session_buffer = min(max(parsed_limit * 4, 60), 300) if parsed_limit is not None else 250
    pipeline.append({"$limit": session_buffer})

    # --- 3. LEKKA PROJEKCJA PAYLOADU ---
    pipeline.append({
        "$project": {
            "codex": 1,
            "raceId": 1,
            "date": 1,
            "time": 1,
            "event_place": 1,
            "hillSize": 1,
            "hillType": 1,
            "category_code": 1,
            "session_type": 1,
            "results_data.results.name": 1,
            "results_data.results.fis_code": 1,
            "results_data.results.rank": 1,
            "results_data.results.competition_points": 1,
            "results_data.results.jumps": 1,
        }
    })

    # --- 4. POBRANIE DANYCH Z BAZY ---
    cursor = db["sessions"].aggregate(pipeline)
    sessions = await cursor.to_list(length=None)

    if not sessions:
        return []

    # --- 5. DOPASOWANIE ZAWODNIKÓW I IDENTYFIKACJA OSTATNICH 'N' RUND ---
    exact_to_canonical = {n: n for n in clean_names}
    norm_to_canonical: dict[str, str] = {}
    token_counts: dict[str, int] = defaultdict(int)
    token_to_canonical: dict[str, str] = {}

    for n in clean_names:
        norm_n = normalize_athlete_name(n)
        if norm_n and norm_n not in norm_to_canonical:
            norm_to_canonical[norm_n] = n
        tk = _token_key(norm_n)
        if tk:
            token_counts[tk] += 1
            token_to_canonical[tk] = n

    unique_token_to_canonical = {
        tk: cname for tk, cname in token_to_canonical.items() if token_counts[tk] == 1
    }
    explicit_fis_set = {_normalize_fis_code_key(fc) for fc in explicit_fis_codes}
    explicit_fis_set.discard(None)

    def _resolve_canonical_name(athlete_row: dict[str, Any]) -> Optional[str]:
        raw_name = str(athlete_row.get("name") or "").strip()
        fc_key = _normalize_fis_code_key(athlete_row.get("fis_code"))

        if not has_athlete_filter:
            return raw_name or (f"FIS {fc_key}" if fc_key else None)

        if fc_key and fc_key in fis_to_canonical:
            return fis_to_canonical[fc_key]

        if raw_name in exact_to_canonical:
            return exact_to_canonical[raw_name]

        norm_row = normalize_athlete_name(raw_name)
        if norm_row and norm_row in norm_to_canonical:
            return norm_to_canonical[norm_row]

        tk_row = _token_key(norm_row)
        if tk_row and tk_row in unique_token_to_canonical:
            return unique_token_to_canonical[tk_row]

        if fc_key and fc_key in explicit_fis_set:
            return raw_name or f"FIS {fc_key}"

        return None

    all_possible_rounds: set[tuple[str, str, Any, Any]] = set()
    raw_jumps: dict[str, list[tuple[tuple[str, str, Any, Any], dict[str, Any]]]] = defaultdict(list)

    for session in sessions:
        session_id = str(session.get("_id") or "")
        codex = session.get("codex")
        comp_date_str = str(session.get("date") or "9999-99-99")
        comp_time_str = str(session.get("time") or "99:99")
        event_place = session.get("event_place", "")

        results_data = session.get("results_data") or {}
        athletes = results_data.get("results") or []
        if not isinstance(athletes, list) or not athletes:
            continue

        round_session_key = codex if codex is not None else session_id

        for athlete in athletes:
            if not isinstance(athlete, dict):
                continue
            canonical_name = _resolve_canonical_name(athlete)
            if not canonical_name:
                continue

            jumps = athlete.get("jumps") or []
            if not isinstance(jumps, list) or not jumps:
                continue

            for jump in jumps:
                if not isinstance(jump, dict):
                    continue
                round_num = jump.get("round")

                # Unikalny identyfikator konkretnej serii skoków (np. 2 Seria w Zakopanem)
                round_identifier = (comp_date_str, comp_time_str, round_session_key, round_num)
                all_possible_rounds.add(round_identifier)

                record = {
                    "session_id": session_id,
                    "codex": codex,
                    "race_id": session.get("raceId"),
                    "date": comp_date_str,
                    "time": comp_time_str,
                    "place": event_place,
                    "hill_size": session.get("hillSize"),
                    "hill_type": session.get("hillType"),
                    "category": session.get("category_code"),
                    "session_type": session.get("session_type"),
                    "rank": athlete.get("rank"),
                    "round": round_num,
                    "distance": jump.get("distance"),
                    "points": jump.get("points"),
                    "jump_rank": jump.get("rank"),
                    "competition_points": athlete.get("competition_points", 0),
                }
                raw_jumps[canonical_name].append((round_identifier, record))

    if not all_possible_rounds:
        return []

    # Sortujemy WSZYSTKIE dostępne rundy chronologicznie (od najnowszych)
    sorted_rounds = sorted(
        list(all_possible_rounds),
        key=lambda x: (x[0], x[1], _round_sort_value(x[3])),
        reverse=True,
    )

    # Obcinamy do żądanego limitu skoków (rund)
    if parsed_limit is not None:
        allowed_rounds = set(sorted_rounds[:parsed_limit])
    else:
        allowed_rounds = set(sorted_rounds)

    # --- 6. BUDOWANIE FINALNEJ TABELI TYLKO DLA DOZWOLONYCH SKOKÓW ---
    grouped_results: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ath_name, jumps_with_id in raw_jumps.items():
        for round_id, record in jumps_with_id:
            if round_id in allowed_rounds:
                grouped_results[ath_name].append(record)

        grouped_results[ath_name].sort(
            key=lambda x: (x["date"], x["time"], _round_sort_value(x.get("round"))),
            reverse=True,
        )

    final_results = [{"name": ath_name, "jumps": jumps} for ath_name, jumps in grouped_results.items()]

    if clean_names:
        names_dict = {name: i for i, name in enumerate(clean_names)}
        final_results.sort(key=lambda x: names_dict.get(x["name"], 999999))

    return final_results
