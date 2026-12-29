# app/services/recent_form.py
"""
Lekki helper pobierający ostatnie wyniki COMPETITION (max 5 startów na zawodnika)
równoległymi zoptymalizowanymi zapytaniami do kolekcji `sessions` (zero N+1!).
"""

import asyncio
from typing import Any, Iterable, Optional
from app.services.season_utils import get_current_fis_season_code

WC_TIER_CATEGORIES: tuple[str, ...] = ("WC", "OWG", "WSC", "SFWC")
_WC_TIER_SET = set(WC_TIER_CATEGORIES)
_COC_TIER_SET = {"COC"}
_FC_TIER_SET = {"FC"}

_TIER_CATEGORIES_MAP: dict[str, tuple[str, ...]] = {
    "WC": WC_TIER_CATEGORIES,
    "COC": ("COC",),
    "FC": ("FC",),
}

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


def _is_individual_comp_session(sess: dict[str, Any]) -> bool:
    if str(sess.get("type") or "").strip().upper() == "TEAM":
        return False
    if str(sess.get("gender") or "").strip().upper() == "W":
        return False
    title_low = str(sess.get("title") or "").strip().lower()
    if "team" in title_low or "super team" in title_low or "duet" in title_low:
        return False
    if sess.get("is_cancelled") is True:
        return False
    if (sess.get("results_data") or {}).get("is_cancelled") is True:
        return False
    return True


def _collect_form_entries(
    sessions: list[dict[str, Any]],
    target_codes: Optional[set[str]],
    max_items: int,
    allowed_categories: Optional[set[str]] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Zbiera do `max_items` najnowszych wpisów na zawodnika i zwraca kolejność od najstarszego do najnowszego."""
    collected: dict[str, list[dict[str, Any]]] = {}
    seen_session_keys: set[tuple[str, str, str]] = set()
    remaining_targets = set(target_codes) if target_codes is not None else None

    for sess in sessions:
        if not _is_individual_comp_session(sess):
            continue
        cat_code = str(sess.get("category_code") or "").strip().upper()
        if allowed_categories is not None and cat_code not in allowed_categories:
            continue

        date_str = str(sess.get("date") or "")[:10]
        place_str = str(sess.get("event_place") or "").strip()
        dedup_key = (date_str, place_str.lower(), cat_code)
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
                "category_code": cat_code,
            })

            if remaining_targets is not None and len(entry_list) >= max_items:
                remaining_targets.discard(code_str)

        if remaining_targets is not None and not remaining_targets:
            break

    return {code_str: list(reversed(items)) for code_str, items in collected.items()}


async def _fetch_sessions_with_fallback(
    db,
    query: dict[str, Any],
    fallback_query: Optional[dict[str, Any]],
    projection: dict[str, int],
    limit_count: int,
) -> list[dict[str, Any]]:
    docs = (
        await db["sessions"]
        .find(query, projection)
        .sort([("date", -1), ("time", -1)])
        .limit(limit_count)
        .to_list(length=limit_count)
    )
    if not docs and fallback_query is not None:
        docs = (
            await db["sessions"]
            .find(fallback_query, projection)
            .sort([("date", -1), ("time", -1)])
            .limit(limit_count)
            .to_list(length=limit_count)
        )
    return docs


async def fetch_recent_form_map(
    db,
    fis_codes: Optional[Iterable[Any]] = None,
    seasons: Optional[Iterable[str]] = None,
    limit_competitions: int = 10,
    max_items: int = 5,
    categories: Optional[Iterable[str]] = None,
    include_tiers: Optional[Iterable[str]] = None,
) -> dict[str, dict[str, list[Any]]]:
    """
    Zwraca słownik:
    `{str(fis_code): {
        "recent_ranks": [...], "recent_form": [...],
        "recent_ranks_wc": [...], "recent_form_wc": [...],
        "recent_ranks_fc": [...], "recent_form_fc": [...],
    }}`
    dla ostatnich `max_items` konkursów `COMPETITION` w kolejności od najstarszego do najnowszego.

    - `recent_ranks` / `recent_form`: pełny przekrój (lub kategoria z `categories`, np. `["COC"]`).
    - `recent_ranks_wc` / `recent_form_wc`: najwyższa ranga (`WC`, `OWG`, `WSC`, `SFWC`).
    - `recent_ranks_fc` / `recent_form_fc`: FIS Cup (`FC`) gdy `include_tiers` zawiera `"FC"`.
    Zapytania wykonywane są równolegle z lekką projekcją (zero N+1!).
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

    explicit_categories = [
        str(c).strip().upper()
        for c in (categories or [])
        if c is not None and str(c).strip() != ""
    ]
    requested_tiers = {
        str(t).strip().upper()
        for t in (include_tiers or [])
        if t is not None and str(t).strip().upper() in _TIER_CATEGORIES_MAP
    }

    base_query: dict[str, Any] = {
        "session_type": "COMPETITION",
        "type": {"$ne": "TEAM"},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
        "results_data.results.0": {"$exists": True},
    }
    if explicit_categories:
        base_query["category_code"] = {"$in": explicit_categories}

    explicit_seasons = [str(s).strip() for s in (seasons or []) if str(s).strip()]
    season_filter = _season_variants(
        explicit_seasons if explicit_seasons else [get_current_fis_season_code()]
    )

    projection = {
        "_id": 0,
        "date": 1,
        "event_place": 1,
        "season": 1,
        "category_code": 1,
        "type": 1,
        "gender": 1,
        "title": 1,
        "is_cancelled": 1,
        "results_data.is_cancelled": 1,
        "results_data.results.fis_code": 1,
        "results_data.results.rank": 1,
        "results_data.results.status": 1,
    }

    scan_limit = max(limit_competitions, 20)
    allow_fallback = not explicit_seasons

    query_all = {**base_query, "season": {"$in": season_filter}}
    fallback_all = dict(base_query) if allow_fallback else None

    tasks: dict[str, Any] = {}
    tasks["all"] = _fetch_sessions_with_fallback(
        db, query_all, fallback_all, projection, scan_limit
    )

    if not explicit_categories or "WC" in requested_tiers:
        wc_base = {
            "session_type": "COMPETITION",
            "type": {"$ne": "TEAM"},
            "is_cancelled": {"$ne": True},
            "results_data.is_cancelled": {"$ne": True},
            "results_data.results.0": {"$exists": True},
            "category_code": {"$in": list(WC_TIER_CATEGORIES)},
        }
        tasks["wc"] = _fetch_sessions_with_fallback(
            db,
            {**wc_base, "season": {"$in": season_filter}},
            wc_base if allow_fallback else None,
            projection,
            max(limit_competitions, 15),
        )

    if "COC" in requested_tiers and explicit_categories != ["COC"]:
        coc_base = {
            "session_type": "COMPETITION",
            "type": {"$ne": "TEAM"},
            "is_cancelled": {"$ne": True},
            "results_data.is_cancelled": {"$ne": True},
            "results_data.results.0": {"$exists": True},
            "category_code": "COC",
        }
        tasks["coc"] = _fetch_sessions_with_fallback(
            db,
            {**coc_base, "season": {"$in": season_filter}},
            coc_base if allow_fallback else None,
            projection,
            max(limit_competitions, 15),
        )

    if "FC" in requested_tiers:
        fc_base = {
            "session_type": "COMPETITION",
            "type": {"$ne": "TEAM"},
            "is_cancelled": {"$ne": True},
            "results_data.is_cancelled": {"$ne": True},
            "results_data.results.0": {"$exists": True},
            "category_code": "FC",
        }
        tasks["fc"] = _fetch_sessions_with_fallback(
            db,
            {**fc_base, "season": {"$in": season_filter}},
            fc_base if allow_fallback else None,
            projection,
            max(limit_competitions, 15),
        )

    task_keys = list(tasks.keys())
    task_results = await asyncio.gather(*[tasks[k] for k in task_keys])
    sessions_by_key = dict(zip(task_keys, task_results))

    sessions_all = sessions_by_key.get("all") or []
    sessions_wc = sessions_by_key.get("wc") if "wc" in sessions_by_key else sessions_all
    sessions_coc = sessions_by_key.get("coc") if "coc" in sessions_by_key else (
        sessions_all if explicit_categories == ["COC"] else []
    )
    sessions_fc = sessions_by_key.get("fc") or []

    if not sessions_all and not sessions_wc and not sessions_coc and not sessions_fc:
        return {}

    collected_all = _collect_form_entries(sessions_all, target_codes, max_items)
    collected_wc = _collect_form_entries(
        sessions_wc, target_codes, max_items, allowed_categories=_WC_TIER_SET
    )
    collected_coc = (
        _collect_form_entries(sessions_coc, target_codes, max_items, allowed_categories=_COC_TIER_SET)
        if ("COC" in requested_tiers or explicit_categories == ["COC"])
        else {}
    )
    collected_fc = (
        _collect_form_entries(sessions_fc, target_codes, max_items, allowed_categories=_FC_TIER_SET)
        if "FC" in requested_tiers
        else {}
    )

    all_codes = (
        set(collected_all.keys())
        | set(collected_wc.keys())
        | set(collected_coc.keys())
        | set(collected_fc.keys())
    )
    result: dict[str, dict[str, list[Any]]] = {}
    for code_str in all_codes:
        ordered_all = collected_all.get(code_str, [])
        ordered_wc = collected_wc.get(code_str, [])
        ordered_fc = collected_fc.get(code_str, [])
        entry: dict[str, list[Any]] = {
            "recent_ranks": [item["rank"] for item in ordered_all],
            "recent_form": ordered_all,
            "recent_ranks_wc": [item["rank"] for item in ordered_wc],
            "recent_form_wc": ordered_wc,
        }
        if "FC" in requested_tiers:
            entry["recent_ranks_fc"] = [item["rank"] for item in ordered_fc]
            entry["recent_form_fc"] = ordered_fc
        if "COC" in requested_tiers:
            ordered_coc = collected_coc.get(code_str, [])
            entry["recent_ranks_coc"] = [item["rank"] for item in ordered_coc]
            entry["recent_form_coc"] = ordered_coc
        result[code_str] = entry

    return result


_WINTER_CARD_CATEGORIES = list(WC_TIER_CATEGORIES)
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
