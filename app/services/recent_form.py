# app/services/recent_form.py
"""
Lekki helper pobierający ostatnie wyniki COMPETITION (max 5 startów na zawodnika)
jednym zoptymalizowanym zapytaniem do kolekcji `sessions` (zero N+1!).
"""

from typing import Any, Iterable, Optional
from app.services.season_utils import get_current_fis_season_code

_KNOWN_STATUS_MAP = {
    "DSQ": "DSQ",
    "DQ": "DSQ",
    "DNS": "DNS",
    "DNF": "DNF",
    "NPS": "NPS",
    "NQ": "NQ",
    "DNQ": "NQ",
}


def _normalize_rank(raw_rank: Any, raw_status: Any = None) -> Optional[int | str]:
    """Normalizuje pozycję do int (>0) lub krótkiego kodu statusu (np. 'DSQ', 'DNS')."""
    if isinstance(raw_rank, bool):
        return None
    if isinstance(raw_rank, int):
        return raw_rank if raw_rank > 0 else None
    if isinstance(raw_rank, float):
        if raw_rank > 0 and raw_rank.is_integer():
            return int(raw_rank)
        return None

    if raw_rank is not None:
        text = str(raw_rank).strip().rstrip(".")
        if text.isdigit():
            val = int(text)
            return val if val > 0 else None
        upper = text.upper()
        if upper in _KNOWN_STATUS_MAP:
            return _KNOWN_STATUS_MAP[upper]

    if raw_status is not None:
        st_upper = str(raw_status).strip().upper()
        if st_upper in _KNOWN_STATUS_MAP:
            return _KNOWN_STATUS_MAP[st_upper]

    return None


def _season_variants(seasons: Iterable[str]) -> list[str | int]:
    vals: list[str | int] = []
    seen: set[str] = set()
    for s in seasons:
        clean = str(s).strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        vals.append(clean)
        if clean.isdigit():
            vals.append(int(clean))
    return vals


async def fetch_recent_form_map(
    db,
    fis_codes: Optional[Iterable[Any]] = None,
    seasons: Optional[Iterable[str]] = None,
    limit_competitions: int = 10,
    max_items: int = 5,
) -> dict[str, dict[str, list[Any]]]:
    """
    Zwraca słownik `{str(fis_code): {"recent_ranks": [...], "recent_form": [...]}}`
    dla ostatnich `max_items` konkursów `COMPETITION` w kolejności od najstarszego do najnowszego.

    Zapytanie wykonywane jest JEDEN raz (z lekką projekcją ostatnich ~10 sesji).
    Jeśli `fis_codes` jest podane, wyniki filtrowane są wyłącznie do tych zawodników.
    """
    target_codes: Optional[set[str]] = None
    if fis_codes is not None:
        target_codes = {
            str(code).strip()
            for code in fis_codes
            if code is not None and str(code).strip() != ""
        }
        if not target_codes:
            return {}

    base_query: dict[str, Any] = {
        "session_type": "COMPETITION",
        "results_data.results.0": {"$exists": True},
    }

    explicit_seasons = [str(s).strip() for s in (seasons or []) if str(s).strip()]
    query = dict(base_query)
    if explicit_seasons:
        query["season"] = {"$in": _season_variants(explicit_seasons)}
    else:
        current_season = get_current_fis_season_code()
        query["season"] = {"$in": _season_variants([current_season])}

    projection = {
        "_id": 0,
        "date": 1,
        "event_place": 1,
        "season": 1,
        "results_data.results.fis_code": 1,
        "results_data.results.rank": 1,
        "results_data.results.status": 1,
    }

    sessions = await (
        db["sessions"]
        .find(query, projection)
        .sort([("date", -1), ("time", -1)])
        .limit(limit_competitions)
        .to_list(length=limit_competitions)
    )

    # Fallback wyłącznie gdy brak jakichkolwiek konkursów w domyślnym bieżącym sezonie
    if not sessions and not explicit_seasons:
        sessions = await (
            db["sessions"]
            .find(base_query, projection)
            .sort([("date", -1), ("time", -1)])
            .limit(limit_competitions)
            .to_list(length=limit_competitions)
        )

    if not sessions:
        return {}

    # Deduplikacja ewentualnych zduplikowanych dokumentów tej samej daty+miejsca
    collected: dict[str, list[dict[str, Any]]] = {}
    seen_session_keys: set[tuple[str, str]] = set()
    remaining_targets = set(target_codes) if target_codes is not None else None

    for sess in sessions:
        date_str = str(sess.get("date") or "")[:10]
        place_str = str(sess.get("event_place") or "").strip()
        dedup_key = (date_str, place_str.lower())
        if date_str and dedup_key in seen_session_keys:
            continue
        seen_session_keys.add(dedup_key)

        results = (sess.get("results_data") or {}).get("results") or []
        if not isinstance(results, list):
            continue

        seen_in_session: set[str] = set()
        for row in results:
            if not isinstance(row, dict):
                continue
            raw_code = row.get("fis_code")
            if raw_code is None:
                continue
            code_str = str(raw_code).strip()
            if not code_str or code_str in seen_in_session:
                continue
            if target_codes is not None and code_str not in target_codes:
                continue

            entry_list = collected.get(code_str)
            if entry_list is not None and len(entry_list) >= max_items:
                continue

            norm_rank = _normalize_rank(row.get("rank"), row.get("status"))
            if norm_rank is None:
                continue

            seen_in_session.add(code_str)
            if entry_list is None:
                entry_list = []
                collected[code_str] = entry_list

            entry_list.append({
                "rank": norm_rank,
                "date": date_str,
                "place": place_str,
            })

            if remaining_targets is not None and len(entry_list) >= max_items:
                remaining_targets.discard(code_str)

        if remaining_targets is not None and not remaining_targets:
            break

    # Odwracamy kolejność na: od najstarszego do najnowszego (lewa -> prawa w FormStrip)
    result: dict[str, dict[str, list[Any]]] = {}
    for code_str, items in collected.items():
        ordered = list(reversed(items))
        result[code_str] = {
            "recent_ranks": [item["rank"] for item in ordered],
            "recent_form": ordered,
        }

    return result
