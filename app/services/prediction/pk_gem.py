import logging
from typing import Any, Dict, Iterable, List, Optional, Set

from app.services.recent_form import (
    WC_TIER_CATEGORIES,
    _CARD_STATUSES,
    _normalize_rank,
    _season_variants,
)
from app.services.season_utils import get_current_fis_season_code

logger = logging.getLogger(__name__)

# Próg niskiej ceny PK (w skali 0.1–2.0 mln, budżet 4.0 mln na 8 skoczków)
PK_FC_GEM_MAX_PRICE = 0.8
PK_FC_GEM_MIN_TOP10 = 2


def _normalize_code_str(raw: Any) -> Optional[str]:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    return text if text else None


def _normalize_code_int(raw: Any) -> Optional[int]:
    text = _normalize_code_str(raw)
    if not text or not text.isdigit():
        return None
    val = int(text)
    return val if val > 0 else None


async def fetch_pk_prices_map(
    db,
    fis_codes: Optional[Iterable[Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Pobiera mapę cen PK z kolekcji `pk_athletes_prices` kluczowaną stringiem `fis_code`.
    Nie modyfikuje ani nie czyta cen Pucharu Świata z kolekcji `athletes`.
    """
    if db is None:
        return {}

    query: Dict[str, Any] = {}
    if fis_codes is not None:
        int_codes: List[int] = []
        for raw in fis_codes:
            ci = _normalize_code_int(raw)
            if ci is not None:
                int_codes.append(ci)
        if not int_codes:
            return {}
        query["_id"] = {"$in": int_codes}

    docs = await db["pk_athletes_prices"].find(
        query,
        {
            "_id": 1,
            "fis_code": 1,
            "full_name": 1,
            "country_code": 1,
            "price": 1,
            "previous_price": 1,
            "price_delta": 1,
            "wc_bonus_flag": 1,
            "last_coc_points_avg": 1,
        },
    ).to_list(length=1500)

    out: Dict[str, Dict[str, Any]] = {}
    for doc in docs:
        code_str = _normalize_code_str(doc.get("fis_code") or doc.get("_id"))
        if not code_str:
            continue
        out[code_str] = {
            "fis_code": doc.get("fis_code") or doc.get("_id"),
            "full_name": str(doc.get("full_name") or ""),
            "country_code": str(doc.get("country_code") or ""),
            "price": float(doc["price"]) if doc.get("price") is not None else None,
            "previous_price": float(doc["previous_price"]) if doc.get("previous_price") is not None else None,
            "price_delta": float(doc["price_delta"]) if doc.get("price_delta") is not None else 0.0,
            "wc_bonus_flag": bool(doc.get("wc_bonus_flag", False)),
            "last_coc_points_avg": float(doc.get("last_coc_points_avg") or 0.0),
        }
    return out


async def fetch_pk_discipline_cards_map(
    db,
    fis_codes: Optional[Iterable[Any]] = None,
    season: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Zlicza dyskwalifikacje (`DSQ`/`DQ`) i zawieszenia (`NPS`) wyłącznie w kontekście
    Pucharu Kontynentalnego (`COC`, sesje `QUA` i `COMPETITION`) bieżącego sezonu FIS.
    """
    if db is None:
        return {}

    target_codes: Optional[Set[str]] = None
    if fis_codes is not None:
        target_codes = {
            cs for cs in (_normalize_code_str(c) for c in fis_codes) if cs is not None
        }
        if not target_codes:
            return {}

    target_season = str(season or get_current_fis_season_code()).strip()
    sessions = await (
        db["sessions"]
        .find(
            {
                "season": {"$in": _season_variants([target_season])},
                "category_code": "COC",
                "session_type": {"$in": ["QUA", "COMPETITION"]},
                "is_cancelled": {"$ne": True},
                "results_data.results.status": {"$in": list(_CARD_STATUSES)},
            },
            {
                "_id": 0,
                "date": 1,
                "event_place": 1,
                "session_type": 1,
                "category_code": 1,
                "results_data.results.fis_code": 1,
                "results_data.results.status": 1,
            },
        )
        .sort([("date", 1), ("time", 1)])
        .to_list(length=500)
    )
    if not sessions:
        return {}

    by_athlete: Dict[str, Dict[str, Any]] = {}
    seen_session_keys = set()

    for sess in sessions:
        date_str = str(sess.get("date") or "")[:10]
        place_str = str(sess.get("event_place") or "").strip()
        stype_str = str(sess.get("session_type") or "").strip().upper()
        dedup_key = (date_str, place_str.lower(), stype_str)
        if date_str and dedup_key in seen_session_keys:
            continue
        seen_session_keys.add(dedup_key)

        results = (sess.get("results_data") or {}).get("results") or []
        if not isinstance(results, list):
            continue

        seen_in_session: Set[str] = set()
        for row in results:
            if not isinstance(row, dict):
                continue
            raw_status = str(row.get("status") or "").strip().upper()
            if raw_status not in _CARD_STATUSES:
                continue
            norm_status = "DSQ" if raw_status in {"DSQ", "DQ"} else "NPS"

            code_str = _normalize_code_str(row.get("fis_code"))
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
                "category_code": "COC",
                "status": norm_status,
            })

    out: Dict[str, Dict[str, Any]] = {}
    for code_str, info in by_athlete.items():
        dsq_cnt = info["dsq_count"]
        nps_cnt = info["nps_count"]
        if dsq_cnt == 0 and nps_cnt == 0:
            continue
        out[code_str] = {
            "card": "red" if (dsq_cnt >= 2 or nps_cnt >= 1) else "yellow",
            "dsq_count": dsq_cnt,
            "nps_count": nps_cnt,
            "events": info["events"],
        }
    return out


async def fetch_fc_gem_stats_map(
    db,
    fis_codes: Iterable[Any],
    season: Optional[str] = None,
    pk_prices_map: Optional[Dict[str, Dict[str, Any]]] = None,
    max_price: float = PK_FC_GEM_MAX_PRICE,
) -> Dict[str, Dict[str, Any]]:
    """
    Wyznacza flagę `fc_gem: bool` dla zawodników prognozowanych w konkursie COC:
    - co najmniej 2 miejsca w Top 10 LUB co najmniej 1 zwycięstwo w `FC` (FIS Cup) w bieżącym sezonie,
    - brak ugruntowanego miejsca w Top 10 `WC` (0 miejsc w Top 10 WC/OWG/WSC/SFWC w bieżącym sezonie),
    - niska cena PK (`price <= max_price`, lub brak ceny PK).
    """
    target_codes: Set[str] = {
        cs for cs in (_normalize_code_str(c) for c in fis_codes) if cs is not None
    }
    if db is None or not target_codes:
        return {}

    target_season = str(season or get_current_fis_season_code()).strip()
    season_vals = _season_variants([target_season])

    projection = {
        "_id": 0,
        "date": 1,
        "event_place": 1,
        "category_code": 1,
        "results_data.results.fis_code": 1,
        "results_data.results.rank": 1,
        "results_data.results.status": 1,
    }

    fc_sessions = await db["sessions"].find(
        {
            "season": {"$in": season_vals},
            "category_code": "FC",
            "session_type": "COMPETITION",
            "type": {"$ne": "TEAM"},
            "is_cancelled": {"$ne": True},
            "results_data.is_cancelled": {"$ne": True},
            "results_data.results.0": {"$exists": True},
        },
        projection,
    ).to_list(length=300)

    wc_sessions = await db["sessions"].find(
        {
            "season": {"$in": season_vals},
            "category_code": {"$in": list(WC_TIER_CATEGORIES)},
            "session_type": "COMPETITION",
            "type": {"$ne": "TEAM"},
            "is_cancelled": {"$ne": True},
            "results_data.is_cancelled": {"$ne": True},
            "results_data.results.0": {"$exists": True},
        },
        projection,
    ).to_list(length=300)

    fc_stats: Dict[str, Dict[str, Any]] = {}
    seen_fc_sessions = set()
    for sess in fc_sessions:
        dedup_key = (
            str(sess.get("date") or "")[:10],
            str(sess.get("event_place") or "").strip().lower(),
        )
        if dedup_key[0] and dedup_key in seen_fc_sessions:
            continue
        seen_fc_sessions.add(dedup_key)

        results = (sess.get("results_data") or {}).get("results") or []
        seen_ath: Set[str] = set()
        for row in results:
            if not isinstance(row, dict):
                continue
            code_str = _normalize_code_str(row.get("fis_code"))
            if not code_str or code_str not in target_codes or code_str in seen_ath:
                continue
            seen_ath.add(code_str)

            rank = _normalize_rank(row.get("rank"))
            st = fc_stats.setdefault(
                code_str,
                {"starts": 0, "top10": 0, "wins": 0, "best_rank": None},
            )
            st["starts"] += 1
            if rank is not None:
                if st["best_rank"] is None or rank < st["best_rank"]:
                    st["best_rank"] = rank
                if rank <= 10:
                    st["top10"] += 1
                if rank == 1:
                    st["wins"] += 1

    wc_top10_counts: Dict[str, int] = {}
    seen_wc_sessions = set()
    for sess in wc_sessions:
        dedup_key = (
            str(sess.get("date") or "")[:10],
            str(sess.get("event_place") or "").strip().lower(),
        )
        if dedup_key[0] and dedup_key in seen_wc_sessions:
            continue
        seen_wc_sessions.add(dedup_key)

        results = (sess.get("results_data") or {}).get("results") or []
        seen_ath: Set[str] = set()
        for row in results:
            if not isinstance(row, dict):
                continue
            code_str = _normalize_code_str(row.get("fis_code"))
            if not code_str or code_str not in target_codes or code_str in seen_ath:
                continue
            seen_ath.add(code_str)

            rank = _normalize_rank(row.get("rank"))
            if rank is not None and rank <= 10:
                wc_top10_counts[code_str] = wc_top10_counts.get(code_str, 0) + 1

    out: Dict[str, Dict[str, Any]] = {}
    prices = pk_prices_map or {}
    for code_str in target_codes:
        st = fc_stats.get(code_str)
        if not st:
            continue
        fc_top10 = int(st["top10"])
        fc_wins = int(st["wins"])
        fc_starts = int(st["starts"])
        fc_best = st["best_rank"]
        wc_top10 = int(wc_top10_counts.get(code_str, 0))
        pk_price = prices.get(code_str, {}).get("price")
        low_price_ok = pk_price is None or float(pk_price) <= float(max_price)

        is_gem = (
            (fc_top10 >= PK_FC_GEM_MIN_TOP10 or fc_wins >= 1)
            and wc_top10 == 0
            and low_price_ok
        )
        desc_parts = [f"{fc_top10}x TOP 10 w {fc_starts} startach FIS Cup (FC)"]
        if fc_wins > 0:
            desc_parts.append(f"{fc_wins}x zwycięstwo")
        elif fc_best is not None:
            desc_parts.append(f"najl. msc. #{fc_best}")
        if pk_price is not None:
            desc_parts.append(f"niska cena PK ({pk_price:.1f})")

        out[code_str] = {
            "fc_gem": is_gem,
            "fc_starts": fc_starts,
            "fc_top10_count": fc_top10,
            "fc_wins": fc_wins,
            "fc_best_rank": fc_best,
            "wc_top10_count": wc_top10,
            "description": ", ".join(desc_parts) + ".",
        }
    return out


def build_fc_gem_profile(info: Dict[str, Any]) -> Dict[str, str]:
    """Buduje obiekt profilu UI dla badge 'Perełka FC (FIS Cup)'."""
    return {
        "code": "fc_gem",
        "icon": "💎",
        "label": "Perełka FC (FIS Cup)",
        "tag_class": "badge-fc-gem",
        "description": str(info.get("description") or "Mocne wyniki w FIS Cup przy niskiej cenie PK."),
    }
