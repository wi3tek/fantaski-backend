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


_WINTER_CARD_CATEGORIES = ["WC", "OWG", "WSC", "SFWC"]
_WINTER_CARD_SESSION_TYPES = ["QUA", "COMPETITION"]
_CARD_STATUSES = {"DSQ", "DQ", "NPS"}


async def fetch_winter_cards_map(
    db,
    fis_codes: Optional[Iterable[Any]] = None,
    seasons: Optional[Iterable[str]] = None,
) -> dict[str, dict[str, Any]]:
    """
    Zlicza zimowe dyskwalifikacje (`DSQ`/`DQ`) i zawieszenia (`NPS`) w zawodach najwyższej rangi
    (`WC`, `OWG`, `WSC`, `SFWC` — `QUA` i `COMPETITION`) bieżącego sezonu FIS:
    - 1× DSQ -> żółta kartka (`"yellow"`)
    - >=2× DSQ lub >=1× NPS -> czerwona kartka / zawieszony (`"red"`)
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

    explicit_seasons = [str(s).strip() for s in (seasons or []) if str(s).strip()]
    target_season = explicit_seasons[0] if len(explicit_seasons) == 1 else get_current_fis_season_code()

    query: dict[str, Any] = {
        "season": {"$in": _season_variants([target_season])},
        "category_code": {"$in": _WINTER_CARD_CATEGORIES},
        "session_type": {"$in": _WINTER_CARD_SESSION_TYPES},
        "is_cancelled": {"$ne": True},
        "results_data.results.status": {"$in": list(_CARD_STATUSES)},
    }

    projection = {
        "_id": 0,
        "date": 1,
        "event_place": 1,
        "session_type": 1,
        "category_code": 1,
        "results_data.results.fis_code": 1,
        "results_data.results.status": 1,
    }

    sessions = await (
        db["sessions"]
        .find(query, projection)
        .sort([("date", 1), ("time", 1)])
        .to_list(length=500)
    )
    if not sessions:
        return {}

    by_athlete: dict[str, dict[str, Any]] = {}
    seen_session_keys: set[tuple[str, str, str]] = set()

    for sess in sessions:
        date_str = str(sess.get("date") or "")[:10]
        place_str = str(sess.get("event_place") or "").strip()
        stype_str = str(sess.get("session_type") or "").strip().upper()
        cat_str = str(sess.get("category_code") or "").strip().upper()
        dedup_key = (date_str, place_str.lower(), stype_str)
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
            raw_status = str(row.get("status") or "").strip().upper()
            if raw_status not in _CARD_STATUSES:
                continue
            norm_status = "DSQ" if raw_status in {"DSQ", "DQ"} else "NPS"

            raw_code = row.get("fis_code")
            if raw_code is None:
                continue
            code_str = str(raw_code).strip()
            if not code_str or code_str in seen_in_session:
                continue
            if target_codes is not None and code_str not in target_codes:
                continue
            seen_in_session.add(code_str)

            entry = by_athlete.setdefault(
                code_str,
                {"dsq_count": 0, "nps_count": 0, "events": []},
            )
            if norm_status == "DSQ":
                entry["dsq_count"] += 1
            else:
                entry["nps_count"] += 1
            entry["events"].append({
                "date": date_str,
                "place": place_str,
                "session_type": stype_str,
                "category_code": cat_str,
                "status": norm_status,
            })

    out: dict[str, dict[str, Any]] = {}
    for code_str, info in by_athlete.items():
        dsq_cnt = info["dsq_count"]
        nps_cnt = info["nps_count"]
        if dsq_cnt == 0 and nps_cnt == 0:
            continue
        card_type = "red" if (dsq_cnt >= 2 or nps_cnt >= 1) else "yellow"
        out[code_str] = {
            "card": card_type,
            "dsq_count": dsq_cnt,
            "nps_count": nps_cnt,
            "events": info["events"],
        }
    return out
