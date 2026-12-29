import asyncio
import datetime
import logging
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pymongo import DeleteMany, UpdateOne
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
from app.services.scrapers.schedule_window import parse_session_start_dt
from app.services.season_utils import get_current_fis_season_code

logger = logging.getLogger(__name__)

ENGINE_TIERS: Tuple[str, ...] = ("COC", "WC", "FC")
_SEED_COMPETITIONS_LIMIT = 15
_WC_QUA_SOFT_INCREMENT = 0.1
_PRIOR_WEIGHT = 1.5
_PRIOR_AVG_POINTS = 4.0

# Krzyżowe przeliczniki punktów między cyklami (waga punktów źródłowych względem docelowego cyklu)
CROSS_TIER_MULTIPLIERS: Dict[str, Dict[str, float]] = {
    "COC": {"COC": 1.0, "WC": 1.60, "FC": 0.45},
    "WC": {"WC": 1.0, "COC": 0.55, "FC": 0.20},
    "FC": {"FC": 1.0, "COC": 1.50, "WC": 2.00},
}


def _season_variants(season: str) -> List[Any]:
    vals: List[Any] = [str(season)]
    if str(season).isdigit():
        vals.append(int(str(season)))
    return vals


def _tier_categories_for(tier: str) -> List[str]:
    clean = str(tier or "").strip().upper()
    if clean == "WC":
        return list(WC_TIER_CATEGORIES)
    if clean == "COC":
        return [PK_CATEGORY_CODE]
    if clean == "FC":
        return ["FC"]
    raise ValueError(f"Nieobsługiwany cykl cenowy: {tier}")


def _normalize_tier(category_code: Any) -> Optional[str]:
    cat = str(category_code or "").strip().upper()
    if cat in WC_TIER_CATEGORIES:
        return "WC"
    if cat == PK_CATEGORY_CODE:
        return "COC"
    if cat == "FC":
        return "FC"
    return None


def _is_individual_session_doc(sess: Dict[str, Any]) -> bool:
    if str(sess.get("type") or "").strip().upper() == "TEAM":
        return False
    if str(sess.get("gender") or "").strip().upper() == "W":
        return False
    title_low = str(sess.get("title") or "").strip().lower()
    if "team" in title_low or "super team" in title_low or "duet" in title_low:
        return False
    if sess.get("is_cancelled") is True:
        return False
    res_data = sess.get("results_data") or {}
    if res_data.get("is_cancelled") is True:
        return False
    results = res_data.get("results")
    return isinstance(results, list) and len(results) > 0


def _extract_session_comp_dt(sess: Dict[str, Any]) -> datetime.datetime:
    start_pl = parse_session_start_dt(sess)
    if start_pl is not None:
        return start_pl.astimezone(datetime.timezone.utc)
    date_str = str(sess.get("date") or "")[:10]
    if date_str:
        try:
            d = datetime.date.fromisoformat(date_str)
            return datetime.datetime.combine(d, datetime.time(12, 0), tzinfo=datetime.timezone.utc)
        except ValueError:
            pass
    return utc_now()


def _extract_session_points(row: Dict[str, Any]) -> int:
    norm_rank = _normalize_rank(row.get("rank"), row.get("status"))
    raw_status = str(row.get("status") or "").strip().upper()
    if isinstance(norm_rank, int) and raw_status in {"", "CLASSIFIED"}:
        return int(COMPETITION_POINTS.get(norm_rank, 0))
    return 0


def _compute_price_from_weighted_avg(
    weighted_avg: float,
    has_starts: bool,
    soft_wc_qua_bonus: bool = False,
) -> float:
    """Przelicza ważoną średnią punktów na cenę [0.1..2.0] ze stopniem 0.1."""
    if has_starts:
        norm = max(0.0, float(weighted_avg)) / 75.0
        base = 0.1 + 1.9 * (norm ** 0.85)
    else:
        base = 0.1
        if soft_wc_qua_bonus:
            base += _WC_QUA_SOFT_INCREMENT
    return round_pk_price(max(PK_PRICE_MIN, min(PK_PRICE_MAX, base)))


def _compute_price_from_coc_avg(
    weighted_avg: float,
    has_coc_starts: bool,
    wc_bonus_flag: bool,
) -> float:
    """Wrapper wstecznie kompatybilny: przelicza średnią COC (lub krzyżową) na cenę PK [0.1..2.0]."""
    return _compute_price_from_weighted_avg(
        weighted_avg=weighted_avg,
        has_starts=has_coc_starts,
        soft_wc_qua_bonus=bool(wc_bonus_flag and not has_coc_starts),
    )


def _expected_points_for_price(price: float) -> float:
    """Szacuje oczekiwane punkty konkursowe dla bieżącej ceny [0.1..2.0]."""
    p = max(PK_PRICE_MIN, min(PK_PRICE_MAX, float(price)))
    if p <= PK_PRICE_MIN:
        return 0.0
    ratio = max(0.0, (p - 0.1) / 1.9)
    expected = (ratio ** (1.0 / 0.85)) * 75.0
    return min(75.0, max(0.0, expected))


def _delta_from_performance_diff(diff: float, expected_pts: Optional[float] = None) -> float:
    """
    Wyznacza korektę ceny (±0.1 lub ±0.2) na bazie wyniku vs oczekiwania:
    - eliminuje martwą strefę dla tanich zawodników (0.2–0.4 mln po 0 pkt może spaść do 0.1),
    - łagodzi spadki ścisłej czołówki (1.3–2.0 mln nie traci po jednym 4.–5. miejscu).
    """
    if expected_pts is not None:
        exp = max(0.0, float(expected_pts))
        up_1 = min(14.0, max(7.0, 6.0 + exp * 0.20))
        up_2 = min(32.0, max(20.0, 18.0 + exp * 0.30))
        down_1 = min(18.0, max(1.8, exp * 0.45))
        down_2 = min(38.0, max(16.0, exp * 0.72))
        if diff >= up_2:
            return 0.2
        if diff >= up_1:
            return 0.1
        if diff <= -down_2:
            return -0.2
        if diff <= -down_1:
            return -0.1
        return 0.0

    if diff >= 30.0:
        return 0.2
    if diff >= 12.0:
        return 0.1
    if diff <= -30.0:
        return -0.2
    if diff <= -12.0:
        return -0.1
    return 0.0


def _compute_cross_tier_weighted_avg(
    sessions_by_tier: Dict[str, List[Dict[str, Any]]],
    target_tier: str,
) -> Dict[int, float]:
    """
    Liczy ważoną średnią z ostatnich ok. 15 konkursów indywidualnych per cykl
    ze wspólnymi wagami czasowymi i przelicznikami krzyżowymi dla `target_tier`.
    """
    clean_target = str(target_tier or "").strip().upper()
    multipliers = CROSS_TIER_MULTIPLIERS.get(clean_target)
    if not multipliers:
        raise ValueError(f"Nieznany cykl docelowy: {target_tier}")

    weighted_sum: Dict[int, float] = {}
    weight_total: Dict[int, float] = {}

    for raw_tier, sessions in (sessions_by_tier or {}).items():
        src_tier = str(raw_tier or "").strip().upper()
        mult = multipliers.get(src_tier, 0.0)
        if mult <= 0.0 or not sessions:
            continue

        for idx, sess in enumerate(sessions[:_SEED_COMPETITIONS_LIMIT]):
            if not _is_individual_session_doc(sess):
                continue
            time_w = max(0.25, 1.0 - 0.05 * idx)
            results = (sess.get("results_data") or {}).get("results") or []
            seen_in_session: Set[int] = set()
            for row in results:
                if not isinstance(row, dict):
                    continue
                fc = normalize_fis_code(row.get("fis_code"))
                if fc is None or fc in seen_in_session:
                    continue
                seen_in_session.add(fc)

                pts = _extract_session_points(row) * mult
                weighted_sum[fc] = weighted_sum.get(fc, 0.0) + time_w * pts
                weight_total[fc] = weight_total.get(fc, 0.0) + time_w

    averages: Dict[int, float] = {}
    for fc, w_sum in weighted_sum.items():
        w_tot = weight_total.get(fc, 0.0)
        if w_tot <= 0.0:
            continue
        averages[fc] = round(
            (w_sum + _PRIOR_WEIGHT * _PRIOR_AVG_POINTS) / (w_tot + _PRIOR_WEIGHT),
            2,
        )
    return averages


def _compute_coc_weighted_averages(
    coc_sessions: List[Dict[str, Any]],
) -> Dict[int, float]:
    """Zachowany alias jednoczłonowy — deleguje do wspólnego silnika krzyżowego."""
    return _compute_cross_tier_weighted_avg({"COC": coc_sessions}, "COC")


def _season_window_bounds(season: str) -> Tuple[str, str, str]:
    clean = str(season or "").strip()
    if clean.isdigit():
        yr = int(clean)
        return f"{yr - 1}-11-01", f"{yr - 1}-07-01", f"{yr}-06-30"
    cur_yr = datetime.date.today().year
    return f"{cur_yr - 1}-11-01", f"{cur_yr - 1}-07-01", f"{cur_yr}-06-30"


async def _fetch_recent_tier_competitions(
    db,
    tier: str,
    limit: int = _SEED_COMPETITIONS_LIMIT,
    before_date: Optional[str] = None,
    exclude_season: Optional[str] = None,
    exclude_session_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Pobiera ostatnie `limit` oficjalnych konkursów indywidualnych dla wybranego cyklu."""
    scan_limit = max(10, min(35, int(limit) + 5))
    query: Dict[str, Any] = {
        "category_code": {"$in": _tier_categories_for(tier)},
        "session_type": "COMPETITION",
        "type": {"$ne": "TEAM"},
        "gender": {"$ne": "W"},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
        "results_data.results.0": {"$exists": True},
        "results_status": {"$ne": "PROVISIONAL"},
    }
    if before_date:
        query["date"] = {"$lt": before_date}
    if exclude_season:
        query["season"] = {"$nin": _season_variants(exclude_season)}

    docs = (
        await db["sessions"]
        .find(
            query,
            {
                "_id": 1,
                "date": 1,
                "time": 1,
                "season": 1,
                "type": 1,
                "gender": 1,
                "title": 1,
                "event_place": 1,
                "category_code": 1,
                "is_cancelled": 1,
                "results_status": 1,
                "results_data.is_cancelled": 1,
                "results_data.results.fis_code": 1,
                "results_data.results.rank": 1,
                "results_data.results.status": 1,
            },
        )
        .sort([("date", -1), ("time", -1), ("_id", -1)])
        .limit(scan_limit)
        .to_list(length=scan_limit)
    )
    filtered: List[Dict[str, Any]] = []
    for doc in docs:
        if exclude_session_ids and str(doc.get("_id") or "") in exclude_session_ids:
            continue
        if not _is_individual_session_doc(doc):
            continue
        filtered.append(doc)
        if len(filtered) >= limit:
            break
    return filtered


async def _fetch_all_recent_tier_competitions(
    db,
    limit: int = _SEED_COMPETITIONS_LIMIT,
    before_date: Optional[str] = None,
    exclude_season: Optional[str] = None,
    exclude_session_ids: Optional[Set[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    coc_s, wc_s, fc_s = await asyncio.gather(
        _fetch_recent_tier_competitions(
            db, "COC", limit=limit, before_date=before_date,
            exclude_season=exclude_season, exclude_session_ids=exclude_session_ids,
        ),
        _fetch_recent_tier_competitions(
            db, "WC", limit=limit, before_date=before_date,
            exclude_season=exclude_season, exclude_session_ids=exclude_session_ids,
        ),
        _fetch_recent_tier_competitions(
            db, "FC", limit=limit, before_date=before_date,
            exclude_season=exclude_season, exclude_session_ids=exclude_session_ids,
        ),
    )
    return {"COC": coc_s, "WC": wc_s, "FC": fc_s}


async def _fetch_distinct_fis_codes_for_query(db, query: Dict[str, Any]) -> Set[int]:
    raw_codes = await db["sessions"].distinct("results_data.results.fis_code", query)
    out: Set[int] = set()
    for raw in raw_codes:
        fc = normalize_fis_code(raw)
        if fc is not None:
            out.add(fc)
    return out


async def _fetch_current_season_wc_fis_codes(db, season: str) -> Set[int]:
    """Zwraca zbiór kodów FIS skoczków, którzy startowali w zawodach WC w bieżącym sezonie."""
    return await _fetch_distinct_fis_codes_for_query(
        db,
        {
            "season": {"$in": _season_variants(season)},
            "category_code": {"$in": list(WC_TIER_CATEGORIES)},
            "session_type": {"$in": ["COMPETITION", "QUA"]},
            "type": {"$ne": "TEAM"},
            "gender": {"$ne": "W"},
            "is_cancelled": {"$ne": True},
            "results_data.is_cancelled": {"$ne": True},
        },
    )


async def _fetch_active_athletes_with_history(
    db,
    *,
    before_date: Optional[str] = None,
    exclude_season: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Zwraca aktywnych, niewyłączonych zawodników, którzy posiadają co najmniej 1 wynik
    w indywidualnych lub kwalifikacyjnych sesjach w bazie, wraz z ich udziałem per cykl.
    """
    active_docs = await db["athletes"].find(
        {"status": "Active", "isDisabled": {"$ne": True}},
        {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1},
    ).to_list(length=5000)

    active_by_fc: Dict[int, Dict[str, Any]] = {}
    for doc in active_docs:
        fc = normalize_fis_code(doc.get("fis_code"))
        if fc is not None:
            active_by_fc[fc] = doc

    if not active_by_fc:
        return {
            "active_by_fc": {},
            "any_history_codes": set(),
            "tier_history_codes": {"COC": set(), "WC": set(), "FC": set()},
        }

    base_q: Dict[str, Any] = {
        "session_type": {"$in": ["COMPETITION", "QUA"]},
        "type": {"$ne": "TEAM"},
        "gender": {"$ne": "W"},
        "is_cancelled": {"$ne": True},
        "results_data.is_cancelled": {"$ne": True},
        "results_data.results.0": {"$exists": True},
    }
    if before_date:
        base_q["date"] = {"$lt": before_date}
    if exclude_season:
        base_q["season"] = {"$nin": _season_variants(exclude_season)}

    any_q = dict(base_q)
    coc_q = {**base_q, "category_code": PK_CATEGORY_CODE}
    wc_q = {**base_q, "category_code": {"$in": list(WC_TIER_CATEGORIES)}}
    fc_q = {**base_q, "category_code": "FC"}

    any_codes, coc_codes, wc_codes, fc_codes = await asyncio.gather(
        _fetch_distinct_fis_codes_for_query(db, any_q),
        _fetch_distinct_fis_codes_for_query(db, coc_q),
        _fetch_distinct_fis_codes_for_query(db, wc_q),
        _fetch_distinct_fis_codes_for_query(db, fc_q),
    )

    active_set = set(active_by_fc.keys())
    return {
        "active_by_fc": active_by_fc,
        "any_history_codes": any_codes & active_set,
        "tier_history_codes": {
            "COC": coc_codes & active_set,
            "WC": wc_codes & active_set,
            "FC": fc_codes & active_set,
        },
    }


async def seed_pk_prices(
    db,
    limit_competitions: int = _SEED_COMPETITIONS_LIMIT,
    overwrite_existing: bool = True,
) -> Dict[str, Any]:
    """
    Zasiewa / przelicza początkowe ceny Fantasy PK w kolekcji `pk_athletes_prices`
    na podstawie krzyżowej ważonej średniej z ostatnich ~15 konkursów (COC, WC, FC).
    Wyceny dostają wyłącznie aktywni zawodnicy (`status == "Active"`, `isDisabled != True`)
    z co najmniej 1 wynikiem w sesji indywidualnej lub kwalifikacyjnej.
    Nigdy nie modyfikuje kolekcji `athletes` ani `esm_price_snapshots`.
    """
    if db is None:
        return {"status": "no_db", "seeded_count": 0, "updated_count": 0}

    now = utc_now()
    cur_season = get_current_fis_season_code()
    prev_season = str(int(cur_season) - 1) if cur_season.isdigit() else cur_season

    sessions_by_tier, history_info, wc_fis_codes, recent_season_coc, recent_season_fc = await asyncio.gather(
        _fetch_all_recent_tier_competitions(db, limit=limit_competitions),
        _fetch_active_athletes_with_history(db),
        _fetch_current_season_wc_fis_codes(db, cur_season),
        _fetch_distinct_fis_codes_for_query(
            db,
            {
                "category_code": PK_CATEGORY_CODE,
                "season": {"$in": _season_variants(cur_season) + _season_variants(prev_season)},
                "session_type": {"$in": ["COMPETITION", "QUA"]},
                "type": {"$ne": "TEAM"},
                "gender": {"$ne": "W"},
                "is_cancelled": {"$ne": True},
            },
        ),
        _fetch_distinct_fis_codes_for_query(
            db,
            {
                "category_code": "FC",
                "season": {"$in": _season_variants(cur_season) + _season_variants(prev_season)},
                "session_type": {"$in": ["COMPETITION", "QUA"]},
                "type": {"$ne": "TEAM"},
                "gender": {"$ne": "W"},
                "is_cancelled": {"$ne": True},
            },
        ),
    )

    cross_avg_map = _compute_cross_tier_weighted_avg(sessions_by_tier, "COC")
    active_by_fc: Dict[int, Dict[str, Any]] = history_info["active_by_fc"]
    eligible_codes: Set[int] = history_info["any_history_codes"]

    candidate_codes = (
        set(cross_avg_map.keys())
        | wc_fis_codes
        | recent_season_coc
        | recent_season_fc
    ) & eligible_codes

    existing_docs = await db["pk_athletes_prices"].find(
        {},
        {"_id": 1, "price": 1, "price_history": 1},
    ).to_list(length=3000)
    existing_by_id = {doc["_id"]: doc for doc in existing_docs}

    ops: List[Any] = []
    seeded_count = 0
    updated_count = 0

    if overwrite_existing and existing_by_id:
        stale_ids = [doc_id for doc_id in existing_by_id.keys() if doc_id not in candidate_codes]
        if stale_ids:
            ops.append(DeleteMany({"_id": {"$in": stale_ids}}))

    for fc in sorted(candidate_codes):
        ath = active_by_fc.get(fc)
        if not ath:
            continue

        full_name = str(ath.get("full_name") or f"Athlete {fc}").strip()
        country_code = str(ath.get("country_code") or "").strip().upper()
        has_starts = fc in cross_avg_map
        weighted_avg = float(cross_avg_map.get(fc, 0.0))
        wc_flag = fc in wc_fis_codes
        new_price = _compute_price_from_weighted_avg(
            weighted_avg,
            has_starts=has_starts,
            soft_wc_qua_bonus=wc_flag,
        )

        existing = existing_by_id.get(fc)
        if existing is not None and not overwrite_existing:
            continue

        prev_price = float(existing.get("price", new_price)) if existing else new_price
        delta = round_pk_money(new_price - prev_price)
        history_entry = {
            "source": "seed",
            "season": cur_season,
            "session_id": None,
            "price": new_price,
            "previous_price": prev_price,
            "delta": delta,
            "coc_points_avg": weighted_avg,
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
                        "last_coc_points_avg": weighted_avg,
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
        "competitions_used": sum(len(v) for v in sessions_by_tier.values()),
        "seeded_count": seeded_count,
        "updated_count": updated_count,
        "total_athletes": len(candidate_codes),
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
            "gender": 1,
            "title": 1,
            "season": 1,
            "event_place": 1,
            "date": 1,
            "is_cancelled": 1,
            "results_status": 1,
            "results_data": 1,
        },
    )
    if not session_doc:
        return {"status": "session_not_found", "session_id": clean_sid, "updated_count": 0}

    if (
        str(session_doc.get("category_code") or "").strip().upper() != PK_CATEGORY_CODE
        or str(session_doc.get("session_type") or "").strip().upper() != "COMPETITION"
        or str(session_doc.get("results_status") or "").strip().upper() == "PROVISIONAL"
        or not _is_individual_session_doc(session_doc)
    ):
        return {"status": "not_coc_individual_competition", "session_id": clean_sid, "updated_count": 0}

    results = (session_doc.get("results_data") or {}).get("results") or []
    if not isinstance(results, list) or not results:
        return {"status": "no_results", "session_id": clean_sid, "updated_count": 0}

    if await db["pk_athletes_prices"].count_documents({}, limit=1) == 0:
        await seed_pk_prices(db)

    now = utc_now()
    session_season = str(session_doc.get("season") or get_current_fis_season_code()).strip()
    date_label = str(session_doc.get("date") or "")[:10]

    sessions_by_tier, wc_fis_codes = await asyncio.gather(
        _fetch_all_recent_tier_competitions(
            db,
            limit=_SEED_COMPETITIONS_LIMIT,
            exclude_session_ids={clean_sid},
        ),
        _fetch_current_season_wc_fis_codes(db, session_season),
    )
    cross_avg_map = _compute_cross_tier_weighted_avg(sessions_by_tier, "COC")
    all_sessions_with_cur = dict(sessions_by_tier)
    all_sessions_with_cur["COC"] = [session_doc] + list(sessions_by_tier.get("COC") or [])
    updated_avg_map = _compute_cross_tier_weighted_avg(all_sessions_with_cur, "COC")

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
    ath_docs, existing_price_docs = await asyncio.gather(
        db["athletes"].find(
            {"fis_code": {"$in": fc_list}},
            {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1, "status": 1, "isDisabled": 1},
        ).to_list(length=len(fc_list) + 5),
        db["pk_athletes_prices"].find(
            {"_id": {"$in": fc_list}},
            {"_id": 1, "price": 1, "full_name": 1, "country_code": 1},
        ).to_list(length=len(fc_list) + 5),
    )
    athletes_by_fc = {
        normalize_fis_code(a.get("fis_code")): a
        for a in ath_docs
        if normalize_fis_code(a.get("fis_code")) is not None
    }
    price_by_fc = {doc["_id"]: doc for doc in existing_price_docs}

    price_ops: List[UpdateOne] = []
    history_docs: List[Dict[str, Any]] = []
    place_label = str(session_doc.get("event_place") or "").strip()
    changed_count = 0

    for fc, row in participant_rows.items():
        ath = athletes_by_fc.get(fc)
        # Wyceny tylko dla aktywnych, niewyłączonych zawodników
        if not ath or ath.get("status") != "Active" or ath.get("isDisabled") is True:
            continue

        existing = price_by_fc.get(fc)
        wc_flag = fc in wc_fis_codes
        coc_avg_after = float(updated_avg_map.get(fc, cross_avg_map.get(fc, 0.0)))

        if existing is not None:
            old_price = round_pk_price(float(existing.get("price", PK_PRICE_MIN)))
            full_name = str(ath.get("full_name") or existing.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
            country_code = str(ath.get("country_code") or existing.get("country_code") or row.get("country") or "").strip().upper()
        else:
            full_name = str(ath.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
            country_code = str(ath.get("country_code") or row.get("country") or "").strip().upper()
            old_price = _compute_price_from_weighted_avg(
                float(cross_avg_map.get(fc, 0.0)),
                has_starts=fc in cross_avg_map,
                soft_wc_qua_bonus=wc_flag,
            )

        actual_pts = _extract_session_points(row)
        expected_pts = _expected_points_for_price(old_price)
        raw_delta = _delta_from_performance_diff(actual_pts - expected_pts, expected_pts=expected_pts)
        new_price = round_pk_price(old_price + raw_delta)
        actual_delta = round_pk_money(new_price - old_price)
        if actual_delta != 0.0:
            changed_count += 1

        history_entry = {
            "source": "competition",
            "season": session_season,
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
                        "last_coc_points_avg": coc_avg_after,
                    },
                    "$push": {"price_history": history_entry},
                },
                upsert=True,
            )
        )
        history_docs.append({
            "session_id": clean_sid,
            "season": session_season,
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


async def update_engine_tier_prices_for_session(
    db,
    session_id: str,
) -> Dict[str, Any]:
    """
    Idempotentna aktualizacja cen silnika FantaSKI dla pojedynczego oficjalnego konkursu
    indywidualnego (`WC` lub `FC` w `engine_tier_prices` / `engine_tier_price_history`,
    oraz delegacja do `update_pk_prices_for_session` dla `COC`).
    Nigdy nie dotyka `esm_price_snapshots`.
    """
    if db is None or not session_id:
        return {"status": "invalid", "updated_count": 0}

    clean_sid = str(session_id).strip()
    session_doc = await db["sessions"].find_one(
        {"_id": clean_sid},
        {
            "_id": 1,
            "category_code": 1,
            "session_type": 1,
            "type": 1,
            "gender": 1,
            "title": 1,
            "season": 1,
            "event_place": 1,
            "date": 1,
            "time": 1,
            "is_cancelled": 1,
            "results_status": 1,
            "results_data": 1,
        },
    )
    if not session_doc:
        return {"status": "session_not_found", "session_id": clean_sid, "updated_count": 0}

    tier = _normalize_tier(session_doc.get("category_code"))
    if tier is None:
        return {"status": "unsupported_category", "session_id": clean_sid, "updated_count": 0}
    if tier == "COC":
        return await update_pk_prices_for_session(db, clean_sid)

    if (
        str(session_doc.get("session_type") or "").strip().upper() != "COMPETITION"
        or str(session_doc.get("results_status") or "").strip().upper() == "PROVISIONAL"
        or not _is_individual_session_doc(session_doc)
    ):
        return {"status": "not_individual_competition", "tier": tier, "session_id": clean_sid, "updated_count": 0}

    existing_hist = await db["engine_tier_price_history"].find_one(
        {"tier": tier, "session_id": clean_sid},
        {"_id": 1},
    )
    if existing_hist is not None:
        return {"status": "already_processed", "tier": tier, "session_id": clean_sid, "updated_count": 0}

    results = (session_doc.get("results_data") or {}).get("results") or []
    participant_rows: Dict[int, Dict[str, Any]] = {}
    for row in results:
        if not isinstance(row, dict):
            continue
        fc = normalize_fis_code(row.get("fis_code"))
        if fc is not None and fc not in participant_rows:
            participant_rows[fc] = row

    if not participant_rows:
        return {"status": "no_valid_participants", "tier": tier, "session_id": clean_sid, "updated_count": 0}

    fc_list = list(participant_rows.keys())
    price_ids = [f"{tier}_{fc}" for fc in fc_list]
    session_season = str(session_doc.get("season") or get_current_fis_season_code()).strip()
    date_label = str(session_doc.get("date") or "")[:10]
    place_label = str(session_doc.get("event_place") or "").strip()
    comp_dt = _extract_session_comp_dt(session_doc)

    ath_docs, existing_price_docs, sessions_by_tier = await asyncio.gather(
        db["athletes"].find(
            {"fis_code": {"$in": fc_list}},
            {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1, "status": 1, "isDisabled": 1},
        ).to_list(length=len(fc_list) + 5),
        db["engine_tier_prices"].find(
            {"_id": {"$in": price_ids}},
            {"_id": 1, "fis_code": 1, "price": 1, "full_name": 1, "country_code": 1},
        ).to_list(length=len(price_ids) + 5),
        _fetch_all_recent_tier_competitions(
            db,
            limit=_SEED_COMPETITIONS_LIMIT,
            exclude_session_ids={clean_sid},
        ),
    )

    athletes_by_fc = {
        normalize_fis_code(a.get("fis_code")): a
        for a in ath_docs
        if normalize_fis_code(a.get("fis_code")) is not None
    }
    price_by_fc = {
        normalize_fis_code(d.get("fis_code")): d
        for d in existing_price_docs
        if normalize_fis_code(d.get("fis_code")) is not None
    }

    cross_avg_before = _compute_cross_tier_weighted_avg(sessions_by_tier, tier)
    all_with_cur = dict(sessions_by_tier)
    all_with_cur[tier] = [session_doc] + list(sessions_by_tier.get(tier) or [])
    cross_avg_after = _compute_cross_tier_weighted_avg(all_with_cur, tier)

    price_ops: List[UpdateOne] = []
    history_docs: List[Dict[str, Any]] = []
    changed_count = 0

    for fc, row in participant_rows.items():
        ath = athletes_by_fc.get(fc)
        if not ath or ath.get("status") != "Active" or ath.get("isDisabled") is True:
            continue

        existing = price_by_fc.get(fc)
        if existing is not None:
            old_price = round_pk_price(float(existing.get("price", PK_PRICE_MIN)))
        else:
            old_price = _compute_price_from_weighted_avg(
                float(cross_avg_before.get(fc, 0.0)),
                has_starts=fc in cross_avg_before,
            )

        full_name = str(ath.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
        country_code = str(ath.get("country_code") or row.get("country") or "").strip().upper()

        actual_pts = _extract_session_points(row)
        expected_pts = _expected_points_for_price(old_price)
        raw_delta = _delta_from_performance_diff(actual_pts - expected_pts, expected_pts=expected_pts)
        new_price = round_pk_price(old_price + raw_delta)
        actual_delta = round_pk_money(new_price - old_price)
        if actual_delta != 0.0:
            changed_count += 1

        doc_id = f"{tier}_{fc}"
        history_entry = {
            "source": "competition",
            "tier": tier,
            "season": session_season,
            "session_id": clean_sid,
            "event_place": place_label,
            "date": date_label,
            "price": new_price,
            "previous_price": old_price,
            "delta": actual_delta,
            "actual_pts": actual_pts,
            "expected_pts": round(expected_pts, 1),
            "updated_at": comp_dt,
        }

        price_ops.append(
            UpdateOne(
                {"_id": doc_id},
                {
                    "$set": {
                        "tier": tier,
                        "fis_code": fc,
                        "full_name": full_name,
                        "country_code": country_code,
                        "price": new_price,
                        "previous_price": old_price,
                        "price_delta": actual_delta,
                        "price_updated_at": comp_dt,
                        "last_points_avg": float(cross_avg_after.get(fc, cross_avg_before.get(fc, 0.0))),
                    },
                    "$push": {"price_history": history_entry},
                },
                upsert=True,
            )
        )
        history_docs.append({
            "tier": tier,
            "session_id": clean_sid,
            "season": session_season,
            "fis_code": fc,
            "full_name": full_name,
            "event_place": place_label,
            "date": date_label,
            "price": new_price,
            "previous_price": old_price,
            "delta": actual_delta,
            "actual_pts": actual_pts,
            "expected_pts": round(expected_pts, 1),
            "updated_at": comp_dt,
        })

    if price_ops:
        await db["engine_tier_prices"].bulk_write(price_ops, ordered=False)
    if history_docs:
        try:
            await db["engine_tier_price_history"].insert_many(history_docs, ordered=False)
        except DuplicateKeyError:
            pass
        except Exception as exc:
            logger.warning(f"[FantaSKI Pricing] Błąd zapisu engine_tier_price_history ({tier}/{clean_sid}): {exc}")

    clear_cache("short")
    clear_cache("medium")
    return {
        "status": "updated",
        "tier": tier,
        "session_id": clean_sid,
        "updated_count": len(price_ops),
        "changed_count": changed_count,
    }


def _entry_belongs_to_season(
    entry: Dict[str, Any],
    clean_season: str,
    season_comp_ids: Set[str],
    season_date_min: str,
    season_date_max: str,
) -> bool:
    entry_season = str(entry.get("season") or "").strip()
    if entry_season:
        return entry_season == clean_season
    sid = str(entry.get("session_id") or "").strip()
    if sid and sid in season_comp_ids:
        return True
    ev_date = str(entry.get("date") or "")[:10]
    if ev_date and season_date_min <= ev_date <= season_date_max:
        return True
    if str(entry.get("source") or "").strip().lower() == "seed":
        upd = entry.get("updated_at")
        if isinstance(upd, datetime.datetime):
            upd_d = upd.date().isoformat()
            if season_date_min <= upd_d <= season_date_max:
                return True
        if clean_season == get_current_fis_season_code():
            return True
    return False


async def replay_season_prices(
    db,
    season: Optional[str] = None,
    tiers: Iterable[str] = ENGINE_TIERS,
) -> Dict[str, Any]:
    """
    Pełny chronologiczny replay cen dla wybranego sezonu (np. "2027") i cykli (`COC`, `WC`, `FC`):
    1. Ustala datę startową sezonu (dzień przed 1. konkursem tego cyklu w sezonie lub `{season-1}-11-01`).
    2. Wylicza cenę otwarcia (`source="seed"`) wyłącznie z konkursów sprzed startu tego sezonu
       z użyciem krzyżowych wag `WC <-> COC <-> FC`.
    3. Odtwarza chronologicznie każdy rozegrany oficjalny konkurs indywidualny `COMPETITION` danego cyklu.
    4. Czyści i nadpisuje historię wybranego sezonu w `pk_price_history` / `pk_athletes_prices`
       oraz `engine_tier_*` BEZ naruszania `pk_clubs`, `pk_gameweeks`, `pk_score_ledger` i `esm_price_snapshots`.
    """
    if db is None:
        return {"status": "no_db", "season": season, "tiers": {}}

    clean_season = str(season or get_current_fis_season_code()).strip()
    normalized_tiers: List[str] = []
    for raw_t in tiers:
        t_up = str(raw_t or "").strip().upper()
        if t_up not in ENGINE_TIERS:
            raise ValueError(f"Nieobsługiwany cykl do replayu: {raw_t}")
        if t_up not in normalized_tiers:
            normalized_tiers.append(t_up)
    if not normalized_tiers:
        raise ValueError("Musisz wskazać co najmniej jeden cykl (COC, WC, FC).")

    default_seed_date, season_date_min, season_date_max = _season_window_bounds(clean_season)
    season_variants = _season_variants(clean_season)

    # Globalna lista aktywnych zawodników posiadających co najmniej 1 wynik w sesji IND/QUA
    all_history_info = await _fetch_active_athletes_with_history(db)
    active_by_fc: Dict[int, Dict[str, Any]] = all_history_info["active_by_fc"]
    eligible_codes: Set[int] = all_history_info["any_history_codes"]

    # Pobieramy po 15 ostatnich konkursów przedsezonowych per cykl do dynamicznego wyliczania debiutantów w trakcie sezonu
    tier_results: Dict[str, Any] = {}

    for tier in normalized_tiers:
        cats = _tier_categories_for(tier)
        raw_season_comps = (
            await db["sessions"]
            .find(
                {
                    "season": {"$in": season_variants},
                    "category_code": {"$in": cats},
                    "session_type": "COMPETITION",
                    "type": {"$ne": "TEAM"},
                    "gender": {"$ne": "W"},
                    "is_cancelled": {"$ne": True},
                    "results_data.is_cancelled": {"$ne": True},
                    "results_data.results.0": {"$exists": True},
                    "results_status": {"$ne": "PROVISIONAL"},
                },
                {
                    "_id": 1,
                    "season": 1,
                    "category_code": 1,
                    "session_type": 1,
                    "type": 1,
                    "gender": 1,
                    "title": 1,
                    "event_place": 1,
                    "date": 1,
                    "time": 1,
                    "is_cancelled": 1,
                    "results_status": 1,
                    "results_data.is_cancelled": 1,
                    "results_data.results.fis_code": 1,
                    "results_data.results.rank": 1,
                    "results_data.results.status": 1,
                },
            )
            .sort([("date", 1), ("time", 1), ("_id", 1)])
            .to_list(length=500)
        )
        season_comps = [s for s in raw_season_comps if _is_individual_session_doc(s)]
        season_comp_ids = {str(s.get("_id") or "") for s in season_comps if s.get("_id")}

        if season_comps:
            first_comp_date = str(season_comps[0].get("date") or "")[:10]
            try:
                seed_date_str = (
                    datetime.date.fromisoformat(first_comp_date) - datetime.timedelta(days=1)
                ).isoformat()
            except ValueError:
                seed_date_str = default_seed_date
                first_comp_date = default_seed_date
        else:
            seed_date_str = default_seed_date
            first_comp_date = None

        seed_dt = datetime.datetime.combine(
            datetime.date.fromisoformat(seed_date_str),
            datetime.time(12, 0),
            tzinfo=datetime.timezone.utc,
        )

        # Dane wyłącznie sprzed startu sezonu dla wyliczenia ceny otwarcia (`source="seed"`)
        pre_sessions_by_tier, pre_history_info = await asyncio.gather(
            _fetch_all_recent_tier_competitions(
                db,
                limit=_SEED_COMPETITIONS_LIMIT,
                before_date=first_comp_date,
                exclude_season=clean_season,
            ),
            _fetch_active_athletes_with_history(
                db,
                before_date=first_comp_date,
                exclude_season=clean_season,
            ),
        )

        pre_avg_map = _compute_cross_tier_weighted_avg(pre_sessions_by_tier, tier)
        pre_tier_codes: Set[int] = pre_history_info["tier_history_codes"][tier]
        pre_any_codes: Set[int] = pre_history_info["any_history_codes"]

        if tier == "COC":
            # Rynek Fantasy PK obejmuje aktywnych zawodników mających historię startów przed sezonem
            seed_candidates = (
                pre_tier_codes
                | pre_history_info["tier_history_codes"]["WC"]
                | pre_history_info["tier_history_codes"]["FC"]
                | set(pre_avg_map.keys())
            ) & eligible_codes & pre_any_codes
        else:
            # WC / FC wyłącznie dla zawodników, którzy faktycznie startowali w danym cyklu przed sezonem
            seed_candidates = pre_tier_codes & eligible_codes

        # Stan chronologicznej symulacji w pamięci
        state_by_fc: Dict[int, Dict[str, Any]] = {}
        for fc in sorted(seed_candidates):
            ath = active_by_fc.get(fc)
            if not ath:
                continue
            has_starts = fc in pre_avg_map
            avg_val = float(pre_avg_map.get(fc, 0.0))
            open_price = _compute_price_from_weighted_avg(avg_val, has_starts=has_starts)
            seed_entry: Dict[str, Any] = {
                "source": "seed",
                "season": clean_season,
                "session_id": None,
                "event_place": None,
                "date": seed_date_str,
                "price": open_price,
                "previous_price": open_price,
                "delta": 0.0,
                "actual_pts": None,
                "expected_pts": None,
                "updated_at": seed_dt,
            }
            if tier != "COC":
                seed_entry["tier"] = tier
            else:
                seed_entry["coc_points_avg"] = avg_val
                seed_entry["wc_bonus_flag"] = fc in pre_history_info["tier_history_codes"]["WC"]

            state_by_fc[fc] = {
                "fis_code": fc,
                "full_name": str(ath.get("full_name") or f"Athlete {fc}").strip(),
                "country_code": str(ath.get("country_code") or "").strip().upper(),
                "price": open_price,
                "previous_price": open_price,
                "price_delta": 0.0,
                "price_updated_at": seed_dt,
                "last_avg": avg_val,
                "wc_bonus_flag": fc in pre_history_info["tier_history_codes"]["WC"],
                "entries": [seed_entry],
            }

        # Bufor bieżących 15 ostatnich konkursów w trakcie replayu (do płynnego liczenia średniej i debiutantów)
        rolling_sessions: Dict[str, List[Dict[str, Any]]] = {
            k: list(v) for k, v in pre_sessions_by_tier.items()
        }
        # Jeśli dla innego cyklu (np. WC dla debiutu w COC) przed startem konkursu `c` w 2027 odbyły się już inne zawody w 2027,
        # możemy także uwzględnić wcześniejsze konkursy 2027 pozostałych cykli o dacie < date konkursu `c` przy debiucie!
        other_season_comps: Dict[str, List[Dict[str, Any]]] = {}
        if len(ENGINE_TIERS) > 1:
            other_raw = (
                await db["sessions"]
                .find(
                    {
                        "season": {"$in": season_variants},
                        "category_code": {"$nin": cats},
                        "session_type": "COMPETITION",
                        "type": {"$ne": "TEAM"},
                        "gender": {"$ne": "W"},
                        "is_cancelled": {"$ne": True},
                        "results_data.is_cancelled": {"$ne": True},
                        "results_data.results.0": {"$exists": True},
                        "results_status": {"$ne": "PROVISIONAL"},
                    },
                    {
                        "_id": 1,
                        "category_code": 1,
                        "type": 1,
                        "gender": 1,
                        "title": 1,
                        "date": 1,
                        "time": 1,
                        "is_cancelled": 1,
                        "results_data.is_cancelled": 1,
                        "results_data.results.fis_code": 1,
                        "results_data.results.rank": 1,
                        "results_data.results.status": 1,
                    },
                )
                .sort([("date", 1), ("time", 1), ("_id", 1)])
                .to_list(length=500)
            )
            for oc in other_raw:
                ot = _normalize_tier(oc.get("category_code"))
                if ot and ot != tier and _is_individual_session_doc(oc):
                    other_season_comps.setdefault(ot, []).append(oc)

        history_docs_to_insert: List[Dict[str, Any]] = []
        wc_season_starters: Set[int] = set(pre_history_info["tier_history_codes"]["WC"])
        season_participants: Set[int] = set()

        for comp in season_comps:
            sid = str(comp.get("_id") or "").strip()
            comp_date = str(comp.get("date") or "")[:10]
            place_label = str(comp.get("event_place") or "").strip()
            comp_dt = _extract_session_comp_dt(comp)

            # Budujemy stan sesji sprzed tego konkretnego konkursu (dla ewentualnych debiutantów w trakcie sezonu)
            sessions_before_comp: Dict[str, List[Dict[str, Any]]] = {
                tier: list(rolling_sessions.get(tier) or [])[:_SEED_COMPETITIONS_LIMIT]
            }
            for ot in ("COC", "WC", "FC"):
                if ot == tier:
                    continue
                prior_other = [
                    oc
                    for oc in (other_season_comps.get(ot) or [])
                    if _extract_session_comp_dt(oc) < comp_dt
                ]
                combined_other = list(reversed(prior_other)) + list(pre_sessions_by_tier.get(ot) or [])
                sessions_before_comp[ot] = combined_other[:_SEED_COMPETITIONS_LIMIT]
                if ot == "WC":
                    for oc in prior_other:
                        for r in (oc.get("results_data") or {}).get("results") or []:
                            if isinstance(r, dict):
                                r_fc = normalize_fis_code(r.get("fis_code"))
                                if r_fc is not None:
                                    wc_season_starters.add(r_fc)

            debut_avg_map = _compute_cross_tier_weighted_avg(sessions_before_comp, tier)

            # Dodaj bieżący konkurs do rolling window dla policzenia średniej po konkursie
            rolling_sessions[tier] = ([comp] + list(rolling_sessions.get(tier) or []))[:_SEED_COMPETITIONS_LIMIT]
            after_sessions = dict(sessions_before_comp)
            after_sessions[tier] = rolling_sessions[tier]
            after_avg_map = _compute_cross_tier_weighted_avg(after_sessions, tier)

            results = (comp.get("results_data") or {}).get("results") or []
            seen_participants: Set[int] = set()
            for row in results:
                if not isinstance(row, dict):
                    continue
                fc = normalize_fis_code(row.get("fis_code"))
                if fc is None or fc in seen_participants:
                    continue
                seen_participants.add(fc)

                if fc not in eligible_codes:
                    continue
                ath = active_by_fc.get(fc)
                if not ath:
                    continue

                if tier == "WC":
                    wc_season_starters.add(fc)
                season_participants.add(fc)

                st = state_by_fc.get(fc)
                if st is None:
                    open_avg = float(debut_avg_map.get(fc, 0.0))
                    old_price = _compute_price_from_weighted_avg(
                        open_avg,
                        has_starts=fc in debut_avg_map,
                    )
                    st = {
                        "fis_code": fc,
                        "full_name": str(ath.get("full_name") or row.get("name") or f"Athlete {fc}").strip(),
                        "country_code": str(ath.get("country_code") or row.get("country") or "").strip().upper(),
                        "price": old_price,
                        "previous_price": old_price,
                        "price_delta": 0.0,
                        "price_updated_at": comp_dt,
                        "last_avg": open_avg,
                        "wc_bonus_flag": fc in wc_season_starters,
                        "entries": [],
                    }
                    state_by_fc[fc] = st
                else:
                    old_price = round_pk_price(float(st["price"]))

                actual_pts = _extract_session_points(row)
                expected_pts = _expected_points_for_price(old_price)
                raw_delta = _delta_from_performance_diff(actual_pts - expected_pts, expected_pts=expected_pts)
                new_price = round_pk_price(old_price + raw_delta)
                actual_delta = round_pk_money(new_price - old_price)

                st["previous_price"] = old_price
                st["price"] = new_price
                st["price_delta"] = actual_delta
                st["price_updated_at"] = comp_dt
                st["last_avg"] = float(after_avg_map.get(fc, st["last_avg"]))
                if tier == "COC":
                    st["wc_bonus_flag"] = fc in wc_season_starters

                entry: Dict[str, Any] = {
                    "source": "competition",
                    "season": clean_season,
                    "session_id": sid,
                    "event_place": place_label,
                    "date": comp_date,
                    "price": new_price,
                    "previous_price": old_price,
                    "delta": actual_delta,
                    "actual_pts": actual_pts,
                    "expected_pts": round(expected_pts, 1),
                    "updated_at": comp_dt,
                }
                if tier != "COC":
                    entry["tier"] = tier
                st["entries"].append(entry)

                hist_doc: Dict[str, Any] = {
                    "session_id": sid,
                    "season": clean_season,
                    "fis_code": fc,
                    "full_name": st["full_name"],
                    "event_place": place_label,
                    "date": comp_date,
                    "price": new_price,
                    "previous_price": old_price,
                    "delta": actual_delta,
                    "actual_pts": actual_pts,
                    "expected_pts": round(expected_pts, 1),
                    "updated_at": comp_dt,
                }
                if tier != "COC":
                    hist_doc["tier"] = tier
                history_docs_to_insert.append(hist_doc)

        # Bezpieczne czyszczenie i zapis tylko dla kolekcji cenowych danego cyklu i sezonu
        if tier == "COC":
            clean_or: List[Dict[str, Any]] = [
                {"season": clean_season},
                {"date": {"$gte": season_date_min, "$lte": season_date_max}},
            ]
            if season_comp_ids:
                clean_or.append({"session_id": {"$in": list(season_comp_ids)}})
            await db["pk_price_history"].delete_many({"$or": clean_or})

            existing_docs = await db["pk_athletes_prices"].find(
                {},
                {"_id": 1, "price_history": 1},
            ).to_list(length=5000)
            existing_hist_by_fc = {d["_id"]: list(d.get("price_history") or []) for d in existing_docs}

            ops: List[Any] = []
            final_fcs = set(state_by_fc.keys())
            stale_fcs = [doc_id for doc_id in existing_hist_by_fc.keys() if doc_id not in final_fcs]
            if stale_fcs:
                ops.append(DeleteMany({"_id": {"$in": stale_fcs}}))

            for fc, st in state_by_fc.items():
                preserved = [
                    e
                    for e in existing_hist_by_fc.get(fc, [])
                    if isinstance(e, dict)
                    and not _entry_belongs_to_season(
                        e, clean_season, season_comp_ids, season_date_min, season_date_max
                    )
                ]
                combined_history = preserved + st["entries"]
                ops.append(
                    UpdateOne(
                        {"_id": fc},
                        {
                            "$set": {
                                "fis_code": fc,
                                "full_name": st["full_name"],
                                "country_code": st["country_code"],
                                "price": st["price"],
                                "previous_price": st["previous_price"],
                                "price_delta": st["price_delta"],
                                "price_updated_at": st["price_updated_at"],
                                "wc_bonus_flag": st["wc_bonus_flag"],
                                "last_coc_points_avg": st["last_avg"],
                                "price_history": combined_history,
                            }
                        },
                        upsert=True,
                    )
                )

            if ops:
                await db["pk_athletes_prices"].bulk_write(ops, ordered=False)
            if history_docs_to_insert:
                await db["pk_price_history"].insert_many(history_docs_to_insert, ordered=False)
        else:
            clean_or = [
                {"season": clean_season},
                {"date": {"$gte": season_date_min, "$lte": season_date_max}},
            ]
            if season_comp_ids:
                clean_or.append({"session_id": {"$in": list(season_comp_ids)}})
            await db["engine_tier_price_history"].delete_many({"tier": tier, "$or": clean_or})

            existing_docs = await db["engine_tier_prices"].find(
                {"tier": tier},
                {"_id": 1, "fis_code": 1, "full_name": 1, "country_code": 1, "last_points_avg": 1, "price_history": 1},
            ).to_list(length=5000)
            existing_by_id = {d["_id"]: d for d in existing_docs}

            # Dla WC i FC zapisujemy w danym sezonie wyłącznie zawodników, którzy faktycznie w nim wystartowali
            active_season_state = {
                fc: st for fc, st in state_by_fc.items() if fc in season_participants
            }
            ops = []
            handled_ids: Set[str] = set()

            for fc, st in active_season_state.items():
                doc_id = f"{tier}_{fc}"
                handled_ids.add(doc_id)
                existing_doc = existing_by_id.get(doc_id) or {}
                preserved = [
                    e
                    for e in list(existing_doc.get("price_history") or [])
                    if isinstance(e, dict)
                    and not _entry_belongs_to_season(
                        e, clean_season, season_comp_ids, season_date_min, season_date_max
                    )
                ]
                combined_history = preserved + st["entries"]
                ops.append(
                    UpdateOne(
                        {"_id": doc_id},
                        {
                            "$set": {
                                "tier": tier,
                                "fis_code": fc,
                                "full_name": st["full_name"],
                                "country_code": st["country_code"],
                                "price": st["price"],
                                "previous_price": st["previous_price"],
                                "price_delta": st["price_delta"],
                                "price_updated_at": st["price_updated_at"],
                                "last_points_avg": st["last_avg"],
                                "price_history": combined_history,
                            }
                        },
                        upsert=True,
                    )
                )

            stale_doc_ids: List[str] = []
            for doc_id, existing_doc in existing_by_id.items():
                if doc_id in handled_ids:
                    continue
                doc_fc = normalize_fis_code(existing_doc.get("fis_code"))
                preserved = [
                    e
                    for e in list(existing_doc.get("price_history") or [])
                    if isinstance(e, dict)
                    and not _entry_belongs_to_season(
                        e, clean_season, season_comp_ids, season_date_min, season_date_max
                    )
                ]
                if preserved and doc_fc in eligible_codes:
                    last_e = preserved[-1]
                    last_p = round_pk_price(float(last_e.get("price", PK_PRICE_MIN)))
                    last_prev = round_pk_price(float(last_e.get("previous_price", last_p)))
                    last_d = round_pk_money(float(last_e.get("delta", 0.0)))
                    ops.append(
                        UpdateOne(
                            {"_id": doc_id},
                            {
                                "$set": {
                                    "price": last_p,
                                    "previous_price": last_prev,
                                    "price_delta": last_d,
                                    "price_updated_at": last_e.get("updated_at") or seed_dt,
                                    "price_history": preserved,
                                }
                            },
                        )
                    )
                else:
                    stale_doc_ids.append(doc_id)

            if stale_doc_ids:
                ops.append(DeleteMany({"_id": {"$in": stale_doc_ids}}))

            if ops:
                await db["engine_tier_prices"].bulk_write(ops, ordered=False)
            if history_docs_to_insert:
                await db["engine_tier_price_history"].insert_many(history_docs_to_insert, ordered=False)

        tier_results[tier] = {
            "seed_date": seed_date_str,
            "competitions_replayed": len(season_comps),
            "athletes_count": len(state_by_fc) if tier == "COC" else len(season_participants),
            "history_points_written": len(history_docs_to_insert),
        }

    clear_cache("short")
    clear_cache("medium")
    return {
        "status": "replayed",
        "season": clean_season,
        "tiers": tier_results,
    }


async def replay_seasons_prices(
    db,
    seasons: Optional[Iterable[str]] = None,
    tiers: Iterable[str] = ENGINE_TIERS,
) -> Dict[str, Any]:
    """
    Odtwarza chronologicznie ceny dla listy sezonów (domyślnie poprzedni i bieżący sezon, np. ["2026", "2027"]).
    """
    if seasons is None:
        cur = get_current_fis_season_code()
        target_seasons = [str(int(cur) - 1), cur] if cur.isdigit() else [cur]
    else:
        target_seasons = []
        for s in seasons:
            clean = str(s or "").strip()
            if clean and clean not in target_seasons:
                target_seasons.append(clean)
        if not target_seasons:
            raise ValueError("Musisz wskazać co najmniej jeden sezon do replayu.")

    target_seasons.sort(key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    seasons_results: Dict[str, Any] = {}
    for s in target_seasons:
        res = await replay_season_prices(db, season=s, tiers=tiers)
        seasons_results[s] = res.get("tiers") or {}

    last_season = target_seasons[-1]
    return {
        "status": "replayed",
        "season": last_season,
        "seasons": target_seasons,
        "tiers": seasons_results.get(last_season, {}),
        "seasons_results": seasons_results,
    }


async def ensure_debutant_pk_prices(
    db,
    candidate_fis_codes: Iterable[Any],
    *,
    event_place: Optional[str] = None,
    event_date: Optional[str] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Bezpiecznik dla absolutnych debiutantów w COC (gdzie zazwyczaj nie ma kwalifikacji QUA):
    jeśli aktywny zawodnik (`status == "Active"`, `isDisabled != True`) bez wcześniejszej historii
    startów pojawi się na oficjalnej liście startowej lub w sesji treningowej/próbnej
    najbliższego weekendu COC, otrzymuje domyślną wycenę startową `0.1` mln (`PK_PRICE_MIN`).
    Nie nadpisuje istniejących wpisów w `pk_athletes_prices`.
    """
    if db is None:
        return {}

    norm_codes = sorted({
        fc
        for fc in (normalize_fis_code(raw) for raw in (candidate_fis_codes or []))
        if fc is not None
    })
    if not norm_codes:
        return {}

    existing_docs = await db["pk_athletes_prices"].find(
        {"_id": {"$in": norm_codes}},
        {"_id": 1},
    ).to_list(length=len(norm_codes) + 5)
    existing_ids = {normalize_fis_code(d.get("_id")) for d in existing_docs}
    missing_codes = [fc for fc in norm_codes if fc not in existing_ids]
    if not missing_codes:
        return {}

    active_athletes = await db["athletes"].find(
        {
            "fis_code": {"$in": missing_codes},
            "status": "Active",
            "isDisabled": {"$ne": True},
        },
        {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1},
    ).to_list(length=len(missing_codes) + 5)
    if not active_athletes:
        return {}

    now = utc_now()
    cur_season = get_current_fis_season_code()
    clean_place = str(event_place or "").strip() or None
    clean_date = str(event_date or "")[:10] or None

    ops: List[UpdateOne] = []
    created_by_fc: Dict[int, Dict[str, Any]] = {}

    for ath in active_athletes:
        fc = normalize_fis_code(ath.get("fis_code"))
        if fc is None or fc in created_by_fc:
            continue
        full_name = str(ath.get("full_name") or f"Athlete {fc}").strip()
        country_code = str(ath.get("country_code") or "").strip().upper()
        history_entry = {
            "source": "debut_startlist",
            "season": cur_season,
            "session_id": None,
            "event_place": clean_place,
            "date": clean_date,
            "price": PK_PRICE_MIN,
            "previous_price": PK_PRICE_MIN,
            "delta": 0.0,
            "actual_pts": None,
            "expected_pts": None,
            "updated_at": now,
        }
        doc_fields = {
            "fis_code": fc,
            "full_name": full_name,
            "country_code": country_code,
            "price": PK_PRICE_MIN,
            "previous_price": PK_PRICE_MIN,
            "price_delta": 0.0,
            "price_updated_at": now,
            "wc_bonus_flag": False,
            "last_coc_points_avg": 0.0,
            "price_history": [history_entry],
        }
        ops.append(
            UpdateOne(
                {"_id": fc},
                {"$set": doc_fields},
                upsert=True,
            )
        )
        created_by_fc[fc] = {"_id": fc, **doc_fields}

    if ops:
        await db["pk_athletes_prices"].bulk_write(ops, ordered=False)
        clear_cache("short")
        clear_cache("medium")

    return created_by_fc

