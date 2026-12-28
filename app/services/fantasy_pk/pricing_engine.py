import datetime
import logging
from typing import Any, Dict, List, Optional, Set

from pymongo import UpdateOne
from pymongo.errors import DuplicateKeyError

from app.config import COMPETITION_POINTS
from app.infrastructure.cache import clear_cache
from app.services.fantasy_pk.constants import (
    PK_CATEGORY_CODE,
    PK_PRICE_MAX,
    PK_PRICE_MIN,
    normalize_fis_code,
    round_pk_money,
    round_pk_price,
    utc_now,
)
from app.services.recent_form import WC_TIER_CATEGORIES, _normalize_rank
from app.services.season_utils import get_current_fis_season_code

logger = logging.getLogger(__name__)

_SEED_COMPETITIONS_LIMIT = 15
_WC_BONUS_INCREMENT = 0.2
_PRIOR_WEIGHT = 1.5
_PRIOR_AVG_POINTS = 4.0


def _season_variants(season: str) -> List[Any]:
    vals: List[Any] = [str(season)]
    if str(season).isdigit():
        vals.append(int(str(season)))
    return vals


def _compute_price_from_coc_avg(
    weighted_avg: float,
    has_coc_starts: bool,
    wc_bonus_flag: bool,
) -> float:
    """Przelicza ważoną średnią punktów COC na cenę PK [0.1..2.0] ze stopniem 0.1."""
    if has_coc_starts:
        norm = max(0.0, float(weighted_avg)) / 85.0
        base = 0.1 + 1.65 * (norm ** 0.85)
    else:
        base = 0.1
    if wc_bonus_flag:
        base += _WC_BONUS_INCREMENT
    return round_pk_price(max(PK_PRICE_MIN, min(PK_PRICE_MAX, base)))


def _expected_points_for_price(price: float) -> float:
    """Szacuje oczekiwane punkty konkursowe COC dla bieżącej ceny PK."""
    p = max(PK_PRICE_MIN, min(PK_PRICE_MAX, float(price)))
    if p <= PK_PRICE_MIN:
        return 0.0
    ratio = max(0.0, (p - 0.1) / 1.7)
    expected = (ratio ** (1.0 / 0.85)) * 85.0
    return min(100.0, max(0.0, expected))


def _delta_from_performance_diff(diff: float) -> float:
    """Wyznacza delikatną korektę ceny (±0.1 lub ±0.2) na bazie wyniku vs oczekiwania."""
    if diff >= 30.0:
        return 0.2
    if diff >= 12.0:
        return 0.1
    if diff <= -30.0:
        return -0.2
    if diff <= -12.0:
        return -0.1
    return 0.0


async def _fetch_current_season_wc_fis_codes(db, season: str) -> Set[int]:
    """Zwraca zbiór kodów FIS skoczków, którzy startowali w zawodach WC w bieżącym sezonie."""
    raw_codes = await db["sessions"].distinct(
        "results_data.results.fis_code",
        {
            "season": {"$in": _season_variants(season)},
            "category_code": {"$in": list(WC_TIER_CATEGORIES)},
            "session_type": {"$in": ["COMPETITION", "QUA"]},
            "is_cancelled": {"$ne": True},
        },
    )
    out: Set[int] = set()
    for raw in raw_codes:
        fc = normalize_fis_code(raw)
        if fc is not None:
            out.add(fc)
    return out


async def _fetch_recent_coc_competitions(db, limit: int = _SEED_COMPETITIONS_LIMIT) -> List[Dict[str, Any]]:
    """Pobiera ostatnie `limit` konkursów indywidualnych COC z wynikami."""
    scan_limit = max(10, min(25, int(limit)))
    cursor = (
        db["sessions"]
        .find(
            {
                "category_code": PK_CATEGORY_CODE,
                "session_type": "COMPETITION",
                "type": {"$ne": "TEAM"},
                "is_cancelled": {"$ne": True},
                "results_data.is_cancelled": {"$ne": True},
                "results_data.results.0": {"$exists": True},
            },
            {
                "_id": 1,
                "date": 1,
                "time": 1,
                "season": 1,
                "event_place": 1,
                "results_data.results.fis_code": 1,
                "results_data.results.rank": 1,
                "results_data.results.status": 1,
            },
        )
        .sort([("date", -1), ("time", -1), ("_id", -1)])
        .limit(scan_limit)
    )
    return await cursor.to_list(length=scan_limit)


def _compute_coc_weighted_averages(
    coc_sessions: List[Dict[str, Any]],
) -> Dict[int, float]:
    """Oblicza ważoną średnią punktów COC na zawodnika (świeższe starty mają większą wagę)."""
    weighted_sum: Dict[int, float] = {}
    weight_total: Dict[int, float] = {}

    for idx, sess in enumerate(coc_sessions):
        weight = max(0.25, 1.0 - 0.05 * idx)
        results = (sess.get("results_data") or {}).get("results") or []
        seen_in_session: Set[int] = set()
        for row in results:
            if not isinstance(row, dict):
                continue
            fc = normalize_fis_code(row.get("fis_code"))
            if fc is None or fc in seen_in_session:
                continue
            seen_in_session.add(fc)

            norm_rank = _normalize_rank(row.get("rank"), row.get("status"))
            raw_status = str(row.get("status") or "").strip().upper()
            pts = 0
            if isinstance(norm_rank, int) and raw_status in {"", "CLASSIFIED"}:
                pts = int(COMPETITION_POINTS.get(norm_rank, 0))

            weighted_sum[fc] = weighted_sum.get(fc, 0.0) + weight * pts
            weight_total[fc] = weight_total.get(fc, 0.0) + weight

    averages: Dict[int, float] = {}
    for fc, w_sum in weighted_sum.items():
        w_tot = weight_total.get(fc, 0.0)
        if w_tot <= 0:
            continue
        averages[fc] = round((w_sum + _PRIOR_WEIGHT * _PRIOR_AVG_POINTS) / (w_tot + _PRIOR_WEIGHT), 2)
    return averages


async def seed_pk_prices(
    db,
    limit_competitions: int = _SEED_COMPETITIONS_LIMIT,
    overwrite_existing: bool = True,
) -> Dict[str, Any]:
    """
    Zasiewa / przelicza początkowe ceny Fantasy PK w kolekcji `pk_athletes_prices`
    na podstawie ostatnich 10-15 konkursów COC oraz flagi startów w WC w bieżącym sezonie.
    Nigdy nie modyfikuje istniejącej kolekcji `athletes`.
    """
    if db is None:
        return {"status": "no_db", "seeded_count": 0, "updated_count": 0}

    now = utc_now()
    cur_season = get_current_fis_season_code()
    coc_sessions = await _fetch_recent_coc_competitions(db, limit=limit_competitions)
    coc_avg_map = _compute_coc_weighted_averages(coc_sessions)
    wc_fis_codes = await _fetch_current_season_wc_fis_codes(db, cur_season)

    # Kandydaci: aktywni zawodnicy, którzy pojawili się w COC w bieżącym/poprzednim sezonie lub w ostatnich COC/WC
    prev_season = str(int(cur_season) - 1) if cur_season.isdigit() else cur_season
    coc_recent_codes_raw = await db["sessions"].distinct(
        "results_data.results.fis_code",
        {
            "category_code": PK_CATEGORY_CODE,
            "season": {"$in": _season_variants(cur_season) + _season_variants(prev_season)},
        },
    )
    candidate_codes: Set[int] = set(coc_avg_map.keys()) | set(wc_fis_codes)
    for raw in coc_recent_codes_raw:
        fc = normalize_fis_code(raw)
        if fc is not None:
            candidate_codes.add(fc)

    athlete_query: Dict[str, Any] = {
        "status": "Active",
        "isDisabled": {"$ne": True},
    }
    if candidate_codes:
        athlete_query["fis_code"] = {"$in": list(candidate_codes)}

    athletes = await db["athletes"].find(
        athlete_query,
        {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1},
    ).to_list(length=1000)

    existing_docs = await db["pk_athletes_prices"].find(
        {},
        {"_id": 1, "price": 1, "price_history": 1},
    ).to_list(length=2000)
    existing_by_id = {doc["_id"]: doc for doc in existing_docs}

    ops: List[UpdateOne] = []
    seeded_count = 0
    updated_count = 0

    for ath in athletes:
        fc = normalize_fis_code(ath.get("fis_code"))
        if fc is None:
            continue

        full_name = str(ath.get("full_name") or f"Athlete {fc}").strip()
        country_code = str(ath.get("country_code") or "").strip().upper()
        has_coc = fc in coc_avg_map
        coc_avg = float(coc_avg_map.get(fc, 0.0))
        wc_flag = fc in wc_fis_codes
        new_price = _compute_price_from_coc_avg(coc_avg, has_coc, wc_flag)

        existing = existing_by_id.get(fc)
        if existing is not None and not overwrite_existing:
            continue

        prev_price = float(existing.get("price", new_price)) if existing else new_price
        delta = round_pk_money(new_price - prev_price)
        history_entry = {
            "source": "seed",
            "session_id": None,
            "price": new_price,
            "previous_price": prev_price,
            "delta": delta,
            "coc_points_avg": coc_avg,
            "wc_bonus_flag": wc_flag,
            "updated_at": now,
        }

        if existing is None:
            seeded_count += 1
        else:
            updated_count += 1

        ops.append(
            UpdateOne(
                {"_id": fc},
                {
                    "$set": {
                        "fis_code": fc,
                        "full_name": full_name,
                        "country_code": country_code,
                        "price": new_price,
                        "previous_price": prev_price,
                        "price_delta": delta,
                        "price_updated_at": now,
                        "wc_bonus_flag": wc_flag,
                        "last_coc_points_avg": coc_avg,
                    },
                    "$push": {"price_history": history_entry},
                },
                upsert=True,
            )
        )

    if ops:
        await db["pk_athletes_prices"].bulk_write(ops, ordered=False)
        clear_cache("short")
        clear_cache("medium")

    return {
        "status": "seeded",
        "competitions_used": len(coc_sessions),
        "seeded_count": seeded_count,
        "updated_count": updated_count,
        "total_athletes": len(ops),
    }


async def update_pk_prices_for_session(
    db,
    session_id: str,
) -> Dict[str, Any]:
    """
    Aktualizuje ceny PK po pojedynczym oficjalnym konkursie COC (max ±0.2 na kolejkę)
    i zapisuje pełną historię zarówno w `pk_athletes_prices.price_history`, jak i w `pk_price_history`.
    Operacja jest idempotentna względem `session_id`.
    """
    if db is None or not session_id:
        return {"status": "invalid", "updated_count": 0}

    clean_sid = str(session_id).strip()
    existing_history = await db["pk_price_history"].find_one({"session_id": clean_sid}, {"_id": 1})
    if existing_history is not None:
        return {"status": "already_processed", "session_id": clean_sid, "updated_count": 0}

    session_doc = await db["sessions"].find_one(
        {"_id": clean_sid},
        {
            "_id": 1,
            "category_code": 1,
            "session_type": 1,
            "type": 1,
            "event_place": 1,
            "date": 1,
            "is_cancelled": 1,
            "results_data": 1,
        },
    )
    if not session_doc:
        return {"status": "session_not_found", "session_id": clean_sid, "updated_count": 0}

    if (
        str(session_doc.get("category_code") or "").strip().upper() != PK_CATEGORY_CODE
        or str(session_doc.get("session_type") or "").strip().upper() != "COMPETITION"
        or str(session_doc.get("type") or "").strip().upper() == "TEAM"
        or session_doc.get("is_cancelled") is True
    ):
        return {"status": "not_coc_individual_competition", "session_id": clean_sid, "updated_count": 0}

    results = (session_doc.get("results_data") or {}).get("results") or []
    if not isinstance(results, list) or not results:
        return {"status": "no_results", "session_id": clean_sid, "updated_count": 0}

    if await db["pk_athletes_prices"].count_documents({}, limit=1) == 0:
        await seed_pk_prices(db)

    now = utc_now()
    cur_season = get_current_fis_season_code()
    wc_fis_codes = await _fetch_current_season_wc_fis_codes(db, cur_season)
    coc_sessions = await _fetch_recent_coc_competitions(db, limit=_SEED_COMPETITIONS_LIMIT)
    coc_avg_map = _compute_coc_weighted_averages(coc_sessions)

    # Zbieramy kody FIS z wyników i dociągamy aktualne ceny oraz dane zawodników
    participant_rows: Dict[int, Dict[str, Any]] = {}
    for row in results:
        if not isinstance(row, dict):
            continue
        fc = normalize_fis_code(row.get("fis_code"))
        if fc is not None and fc not in participant_rows:
            participant_rows[fc] = row

    if not participant_rows:
        return {"status": "no_valid_participants", "session_id": clean_sid, "updated_count": 0}

    fc_list = list(participant_rows.keys())
    existing_price_docs = await db["pk_athletes_prices"].find(
        {"_id": {"$in": fc_list}},
        {"_id": 1, "price": 1, "full_name": 1, "country_code": 1},
    ).to_list(length=len(fc_list))
    price_by_fc = {doc["_id"]: doc for doc in existing_price_docs}

    missing_fcs = [fc for fc in fc_list if fc not in price_by_fc]
    athletes_by_fc: Dict[int, Dict[str, Any]] = {}
    if missing_fcs:
        ath_docs = await db["athletes"].find(
            {"fis_code": {"$in": missing_fcs}},
            {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1},
        ).to_list(length=len(missing_fcs))
        for ath in ath_docs:
            fc_a = normalize_fis_code(ath.get("fis_code"))
            if fc_a is not None:
                athletes_by_fc[fc_a] = ath

    price_ops: List[UpdateOne] = []
    history_docs: List[Dict[str, Any]] = []
    place_label = str(session_doc.get("event_place") or "").strip()
    date_label = str(session_doc.get("date") or "")[:10]
    changed_count = 0

    for fc, row in participant_rows.items():
        existing = price_by_fc.get(fc)
        wc_flag = fc in wc_fis_codes
        coc_avg = float(coc_avg_map.get(fc, 0.0))

        if existing is not None:
            old_price = round_pk_price(float(existing.get("price", PK_PRICE_MIN)))
            full_name = str(existing.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
            country_code = str(existing.get("country_code") or row.get("country") or "").strip().upper()
        else:
            ath = athletes_by_fc.get(fc, {})
            full_name = str(ath.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
            country_code = str(ath.get("country_code") or row.get("country") or "").strip().upper()
            old_price = _compute_price_from_coc_avg(coc_avg, fc in coc_avg_map, wc_flag)

        norm_rank = _normalize_rank(row.get("rank"), row.get("status"))
        raw_status = str(row.get("status") or "").strip().upper()
        actual_pts = 0
        if isinstance(norm_rank, int) and raw_status in {"", "CLASSIFIED"}:
            actual_pts = int(COMPETITION_POINTS.get(norm_rank, 0))

        expected_pts = _expected_points_for_price(old_price)
        raw_delta = _delta_from_performance_diff(actual_pts - expected_pts)
        new_price = round_pk_price(old_price + raw_delta)
        actual_delta = round_pk_money(new_price - old_price)
        if actual_delta != 0.0:
            changed_count += 1

        history_entry = {
            "source": "competition",
            "session_id": clean_sid,
            "event_place": place_label,
            "date": date_label,
            "price": new_price,
            "previous_price": old_price,
            "delta": actual_delta,
            "actual_pts": actual_pts,
            "expected_pts": round(expected_pts, 1),
            "updated_at": now,
        }

        price_ops.append(
            UpdateOne(
                {"_id": fc},
                {
                    "$set": {
                        "fis_code": fc,
                        "full_name": full_name,
                        "country_code": country_code,
                        "price": new_price,
                        "previous_price": old_price,
                        "price_delta": actual_delta,
                        "price_updated_at": now,
                        "wc_bonus_flag": wc_flag,
                        "last_coc_points_avg": coc_avg,
                    },
                    "$push": {"price_history": history_entry},
                },
                upsert=True,
            )
        )
        history_docs.append({
            "session_id": clean_sid,
            "fis_code": fc,
            "full_name": full_name,
            "event_place": place_label,
            "date": date_label,
            "price": new_price,
            "previous_price": old_price,
            "delta": actual_delta,
            "actual_pts": actual_pts,
            "expected_pts": round(expected_pts, 1),
            "updated_at": now,
        })

    if price_ops:
        await db["pk_athletes_prices"].bulk_write(price_ops, ordered=False)
    if history_docs:
        try:
            await db["pk_price_history"].insert_many(history_docs, ordered=False)
        except DuplicateKeyError:
            pass
        except Exception as exc:
            logger.warning(f"[Fantasy PK] Błąd zapisu pk_price_history dla {clean_sid}: {exc}")

    clear_cache("short")
    clear_cache("medium")
    return {
        "status": "updated",
        "session_id": clean_sid,
        "updated_count": len(price_ops),
        "changed_count": changed_count,
    }
