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
_SEED_TIME_DECAY = 0.92
_WC_QUA_SOFT_INCREMENT = 0.1
_PRIOR_WEIGHT = 2.5
_PRIOR_AVG_POINTS = 0.0
_PRICE_CURVE_SCALE_PTS = 60.0
_PRICE_CURVE_GAMMA = 0.85
_EMA_ALPHA = 0.14
_EMA_ABSENCE_DECAY = 0.10
_MIN_OWN_STARTS_BEFORE_CROSS_TIER = 5
_CROSS_TIER_SAMPLE_WEIGHT = 0.5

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
    """Przelicza ważoną średnią / EMA punktów na cenę [0.1..2.0] ze stopniem 0.1."""
    if has_starts:
        norm = max(0.0, float(weighted_avg)) / _PRICE_CURVE_SCALE_PTS
        base = 0.1 + 1.9 * (norm ** _PRICE_CURVE_GAMMA)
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
    expected = (ratio ** (1.0 / _PRICE_CURVE_GAMMA)) * _PRICE_CURVE_SCALE_PTS
    return min(_PRICE_CURVE_SCALE_PTS, max(0.0, expected))


def _advance_ema_on_participation(
    prev_ema: float,
    eff_starts: float,
    actual_pts: float,
) -> Tuple[float, float, float]:
    """
    Aktualizuje wykładniczą średnią kroczącą (EMA) po występie w oficjalnym konkursie
    docelowego cyklu i zwraca krotkę `(new_ema, new_eff_starts, new_price)`.
    Dla debiutantów płynnie przechodzi z bayesowskiego uśrednienia startów w stałe `_EMA_ALPHA`.
    """
    new_starts = max(0.0, float(eff_starts)) + 1.0
    alpha_eff = max(_EMA_ALPHA, 1.0 / (new_starts + _PRIOR_WEIGHT))
    new_ema = max(0.0, (1.0 - alpha_eff) * float(prev_ema) + alpha_eff * float(actual_pts))
    new_price = _compute_price_from_weighted_avg(new_ema, has_starts=True)
    return round(new_ema, 4), round(new_starts, 2), new_price


def _decay_ema_on_absence(
    prev_ema: float,
    eff_starts: float,
) -> Tuple[float, float]:
    """
    Łagodnie wygasza EMA przy absencji w kolejnym konkursie danego cyklu
    i przelicza wynikającą z tego cenę.
    """
    new_ema = max(0.0, (1.0 - _EMA_ABSENCE_DECAY) * float(prev_ema))
    has_hist = float(eff_starts) > 0.0 or new_ema > 0.0
    new_price = _compute_price_from_weighted_avg(new_ema, has_starts=has_hist)
    return round(new_ema, 4), new_price


def _delta_from_performance_diff(diff: float, expected_pts: Optional[float] = None) -> float:
    """Pomocniczy kalkulator dyskretnego kroku ceny względem wyniku vs oczekiwania."""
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


def _compute_cross_tier_weighted_avg_with_counts(
    sessions_by_tier: Dict[str, List[Dict[str, Any]]],
    target_tier: str,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Liczy ważoną średnią z ostatnich ok. 15 konkursów indywidualnych oraz efektywną liczbę startów.
    Priorytetem są konkursy docelowego cyklu (`target_tier`): gdy zawodnik ma w nim co najmniej
    `_MIN_OWN_STARTS_BEFORE_CROSS_TIER` startów, wycena opiera się wyłącznie na tym cyklu;
    poniżej tego progu wyniki z innych cykli pełnią rolę pomostową z przelicznikiem krzyżowym.
    """
    clean_target = str(target_tier or "").strip().upper()
    multipliers = CROSS_TIER_MULTIPLIERS.get(clean_target)
    if not multipliers:
        raise ValueError(f"Nieznany cykl docelowy: {target_tier}")

    own_w_sum: Dict[int, float] = {}
    own_w_tot: Dict[int, float] = {}
    own_count: Dict[int, int] = {}

    for idx, sess in enumerate((sessions_by_tier or {}).get(clean_target) or []):
        if idx >= _SEED_COMPETITIONS_LIMIT:
            break
        if not _is_individual_session_doc(sess):
            continue
        time_w = max(0.25, _SEED_TIME_DECAY ** idx)
        results = (sess.get("results_data") or {}).get("results") or []
        seen_in_session: Set[int] = set()
        for row in results:
            if not isinstance(row, dict):
                continue
            fc = normalize_fis_code(row.get("fis_code"))
            if fc is None or fc in seen_in_session:
                continue
            seen_in_session.add(fc)

            pts = float(_extract_session_points(row))
            own_w_sum[fc] = own_w_sum.get(fc, 0.0) + time_w * pts
            own_w_tot[fc] = own_w_tot.get(fc, 0.0) + time_w
            own_count[fc] = own_count.get(fc, 0) + 1

    cross_w_sum: Dict[int, float] = {}
    cross_w_tot: Dict[int, float] = {}
    cross_eff_n: Dict[int, float] = {}

    for raw_tier, sessions in (sessions_by_tier or {}).items():
        src_tier = str(raw_tier or "").strip().upper()
        if src_tier == clean_target:
            continue
        mult = multipliers.get(src_tier, 0.0)
        if mult <= 0.0 or not sessions:
            continue

        for idx, sess in enumerate(sessions[:_SEED_COMPETITIONS_LIMIT]):
            if not _is_individual_session_doc(sess):
                continue
            time_w = max(0.25, _SEED_TIME_DECAY ** idx)
            results = (sess.get("results_data") or {}).get("results") or []
            seen_in_session: Set[int] = set()
            for row in results:
                if not isinstance(row, dict):
                    continue
                fc = normalize_fis_code(row.get("fis_code"))
                if fc is None or fc in seen_in_session:
                    continue
                seen_in_session.add(fc)

                oc = own_count.get(fc, 0)
                if oc >= _MIN_OWN_STARTS_BEFORE_CROSS_TIER:
                    continue
                sample_w = 1.0 if oc == 0 else _CROSS_TIER_SAMPLE_WEIGHT
                eff_w = time_w * sample_w
                pts = float(_extract_session_points(row)) * mult
                cross_w_sum[fc] = cross_w_sum.get(fc, 0.0) + eff_w * pts
                cross_w_tot[fc] = cross_w_tot.get(fc, 0.0) + eff_w
                cross_eff_n[fc] = cross_eff_n.get(fc, 0.0) + sample_w

    all_codes = set(own_w_tot.keys()) | set(cross_w_tot.keys())
    averages: Dict[int, float] = {}
    eff_counts: Dict[int, float] = {}
    for fc in all_codes:
        oc = own_count.get(fc, 0)
        if oc >= _MIN_OWN_STARTS_BEFORE_CROSS_TIER:
            w_sum = own_w_sum.get(fc, 0.0)
            w_tot = own_w_tot.get(fc, 0.0)
            eff_n = float(oc)
        else:
            w_sum = own_w_sum.get(fc, 0.0) + cross_w_sum.get(fc, 0.0)
            w_tot = own_w_tot.get(fc, 0.0) + cross_w_tot.get(fc, 0.0)
            eff_n = min(float(_SEED_COMPETITIONS_LIMIT), float(oc) + cross_eff_n.get(fc, 0.0))
        if w_tot <= 0.0:
            continue
        averages[fc] = round(
            (w_sum + _PRIOR_WEIGHT * _PRIOR_AVG_POINTS) / (w_tot + _PRIOR_WEIGHT),
            2,
        )
        eff_counts[fc] = round(eff_n, 2)
    return averages, eff_counts


def _compute_cross_tier_weighted_avg(
    sessions_by_tier: Dict[str, List[Dict[str, Any]]],
    target_tier: str,
) -> Dict[int, float]:
    """
    Liczy ważoną średnią z ostatnich ok. 15 konkursów indywidualnych per cykl
    z priorytetem dla własnego cyklu i fallbackiem krzyżowym dla debiutantów.
    """
    averages, _ = _compute_cross_tier_weighted_avg_with_counts(sessions_by_tier, target_tier)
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
    (oraz lustrzanie w kanonicznej kolekcji `engine_tier_prices` dla `tier="COC"`)
    na podstawie krzyżowej ważonej średniej z ostatnich ~15 konkursów (COC, WC, FC).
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

    cross_avg_map, eff_counts_map = _compute_cross_tier_weighted_avg_with_counts(sessions_by_tier, "COC")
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
    tier_ops: List[Any] = []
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
        eff_starts = float(eff_counts_map.get(fc, 0.0))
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
                        "ema_starts": eff_starts,
                    },
                    "$push": {"price_history": history_entry},
                },
                upsert=True,
            )
        )
        tier_ops.append(
            UpdateOne(
                {"_id": f"COC_{fc}"},
                {
                    "$set": {
                        "tier": "COC",
                        "fis_code": fc,
                        "full_name": full_name,
                        "country_code": country_code,
                        "price": new_price,
                        "previous_price": prev_price,
                        "price_delta": delta,
                        "price_updated_at": now,
                        "last_points_avg": weighted_avg,
                        "ema_starts": eff_starts,
                    },
                    "$push": {"price_history": {**history_entry, "tier": "COC"}},
                },
                upsert=True,
            )
        )

    if ops:
        await db["pk_athletes_prices"].bulk_write(ops, ordered=False)
    if tier_ops:
        await db["engine_tier_prices"].bulk_write(tier_ops, ordered=False)
    if ops or tier_ops:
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
    cross_avg_map, cross_eff_map = _compute_cross_tier_weighted_avg_with_counts(sessions_by_tier, "COC")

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
            {},
            {"_id": 1, "price": 1, "full_name": 1, "country_code": 1, "last_coc_points_avg": 1, "ema_starts": 1},
        ).to_list(length=5000),
    )
    athletes_by_fc = {
        normalize_fis_code(a.get("fis_code")): a
        for a in ath_docs
        if normalize_fis_code(a.get("fis_code")) is not None
    }
    price_by_fc = {doc["_id"]: doc for doc in existing_price_docs}

    price_ops: List[UpdateOne] = []
    tier_price_ops: List[UpdateOne] = []
    history_docs: List[Dict[str, Any]] = []
    tier_history_docs: List[Dict[str, Any]] = []
    place_label = str(session_doc.get("event_place") or "").strip()
    changed_count = 0

    for fc, row in participant_rows.items():
        ath = athletes_by_fc.get(fc)
        # Wyceny tylko dla aktywnych, niewyłączonych zawodników
        if not ath or ath.get("status") != "Active" or ath.get("isDisabled") is True:
            continue

        existing = price_by_fc.get(fc)
        wc_flag = fc in wc_fis_codes

        if existing is not None:
            old_price = round_pk_price(float(existing.get("price", PK_PRICE_MIN)))
            prev_ema = float(existing.get("last_coc_points_avg") or 0.0)
            prev_starts = float(existing.get("ema_starts") or 0.0)
            full_name = str(ath.get("full_name") or existing.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
            country_code = str(ath.get("country_code") or existing.get("country_code") or row.get("country") or "").strip().upper()
        else:
            full_name = str(ath.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
            country_code = str(ath.get("country_code") or row.get("country") or "").strip().upper()
            prev_ema = float(cross_avg_map.get(fc, 0.0))
            prev_starts = float(cross_eff_map.get(fc, 0.0))
            old_price = _compute_price_from_weighted_avg(
                prev_ema,
                has_starts=fc in cross_avg_map,
                soft_wc_qua_bonus=wc_flag,
            )

        actual_pts = _extract_session_points(row)
        expected_pts = _expected_points_for_price(old_price)
        new_ema, new_starts, new_price = _advance_ema_on_participation(prev_ema, prev_starts, actual_pts)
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
                        "last_coc_points_avg": new_ema,
                        "ema_starts": new_starts,
                    },
                    "$push": {"price_history": history_entry},
                },
                upsert=True,
            )
        )
        tier_price_ops.append(
            UpdateOne(
                {"_id": f"COC_{fc}"},
                {
                    "$set": {
                        "tier": "COC",
                        "fis_code": fc,
                        "full_name": full_name,
                        "country_code": country_code,
                        "price": new_price,
                        "previous_price": old_price,
                        "price_delta": actual_delta,
                        "price_updated_at": now,
                        "last_points_avg": new_ema,
                        "ema_starts": new_starts,
                    },
                    "$push": {"price_history": {**history_entry, "tier": "COC"}},
                },
                upsert=True,
            )
        )
        hist_doc_base = {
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
        }
        history_docs.append(hist_doc_base)
        tier_history_docs.append({"tier": "COC", **hist_doc_base})

    # Łagodny spadek EMA dla zawodników z rynku PK, którzy opuścili ten konkurs
    for fc_doc_id, existing in price_by_fc.items():
        fc_norm = normalize_fis_code(fc_doc_id)
        if fc_norm is None or fc_norm in participant_rows:
            continue
        prev_ema = float(existing.get("last_coc_points_avg") or 0.0)
        if prev_ema <= 0.0:
            continue
        old_price = round_pk_price(float(existing.get("price", PK_PRICE_MIN)))
        prev_starts = float(existing.get("ema_starts") or 0.0)
        decayed_ema, decayed_price = _decay_ema_on_absence(prev_ema, prev_starts)
        if decayed_ema == prev_ema and decayed_price == old_price:
            continue
        decayed_delta = round_pk_money(decayed_price - old_price)
        price_ops.append(
            UpdateOne(
                {"_id": fc_doc_id},
                {
                    "$set": {
                        "price": decayed_price,
                        "previous_price": old_price,
                        "price_delta": decayed_delta,
                        "price_updated_at": now,
                        "wc_bonus_flag": fc_norm in wc_fis_codes,
                        "last_coc_points_avg": decayed_ema,
                    }
                },
            )
        )
        tier_price_ops.append(
            UpdateOne(
                {"_id": f"COC_{fc_norm}"},
                {
                    "$set": {
                        "price": decayed_price,
                        "previous_price": old_price,
                        "price_delta": decayed_delta,
                        "price_updated_at": now,
                        "last_points_avg": decayed_ema,
                    }
                },
            )
        )

    if price_ops:
        await db["pk_athletes_prices"].bulk_write(price_ops, ordered=False)
    if tier_price_ops:
        await db["engine_tier_prices"].bulk_write(tier_price_ops, ordered=False)
    if history_docs:
        try:
            await db["pk_price_history"].insert_many(history_docs, ordered=False)
        except DuplicateKeyError:
            pass
        except Exception as exc:
            logger.warning(f"[Fantasy PK] Błąd zapisu pk_price_history dla {clean_sid}: {exc}")
    if tier_history_docs:
        try:
            await db["engine_tier_price_history"].insert_many(tier_history_docs, ordered=False)
        except DuplicateKeyError:
            pass
        except Exception as exc:
            logger.warning(f"[FantaSKI Pricing] Błąd zapisu engine_tier_price_history (COC/{clean_sid}): {exc}")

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
            {"tier": tier},
            {"_id": 1, "fis_code": 1, "price": 1, "full_name": 1, "country_code": 1, "last_points_avg": 1, "ema_starts": 1},
        ).to_list(length=5000),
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

    cross_avg_before, eff_counts_before = _compute_cross_tier_weighted_avg_with_counts(sessions_by_tier, tier)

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
            prev_ema = float(existing.get("last_points_avg") or 0.0)
            prev_starts = float(existing.get("ema_starts") or 0.0)
        else:
            prev_ema = float(cross_avg_before.get(fc, 0.0))
            prev_starts = float(eff_counts_before.get(fc, 0.0))
            old_price = _compute_price_from_weighted_avg(
                prev_ema,
                has_starts=fc in cross_avg_before,
            )

        full_name = str(ath.get("full_name") or row.get("name") or f"Athlete {fc}").strip()
        country_code = str(ath.get("country_code") or row.get("country") or "").strip().upper()

        actual_pts = _extract_session_points(row)
        expected_pts = _expected_points_for_price(old_price)
        new_ema, new_starts, new_price = _advance_ema_on_participation(prev_ema, prev_starts, actual_pts)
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
                        "last_points_avg": new_ema,
                        "ema_starts": new_starts,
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

    # Łagodny spadek EMA dla śledzonych zawodników w cyklu, którzy nie startowali w tym konkursie
    for fc, existing in price_by_fc.items():
        if fc in participant_rows:
            continue
        prev_ema = float(existing.get("last_points_avg") or 0.0)
        if prev_ema <= 0.0:
            continue
        old_price = round_pk_price(float(existing.get("price", PK_PRICE_MIN)))
        prev_starts = float(existing.get("ema_starts") or 0.0)
        decayed_ema, decayed_price = _decay_ema_on_absence(prev_ema, prev_starts)
        if decayed_ema == prev_ema and decayed_price == old_price:
            continue
        doc_id = str(existing.get("_id") or f"{tier}_{fc}")
        price_ops.append(
            UpdateOne(
                {"_id": doc_id},
                {
                    "$set": {
                        "price": decayed_price,
                        "previous_price": old_price,
                        "price_delta": round_pk_money(decayed_price - old_price),
                        "price_updated_at": comp_dt,
                        "last_points_avg": decayed_ema,
                    }
                },
            )
        )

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

    return await _replay_season_prices_core(
        db,
        clean_season=clean_season,
        normalized_tiers=normalized_tiers,
        default_seed_date=default_seed_date,
        season_date_min=season_date_min,
        season_date_max=season_date_max,
        season_variants=season_variants,
        active_by_fc=active_by_fc,
        eligible_codes=eligible_codes,
    )


async def _replay_season_prices_core(
    db,
    *,
    clean_season: str,
    normalized_tiers: List[str],
    default_seed_date: str,
    season_date_min: str,
    season_date_max: str,
    season_variants: List[Any],
    active_by_fc: Dict[int, Dict[str, Any]],
    eligible_codes: Set[int],
    season_idx: int = 0,
    total_seasons: int = 1,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    tier_results: Dict[str, Any] = {}
    total_tiers = max(1, len(normalized_tiers))
    total_stages = max(1, total_seasons * total_tiers)

    for tier_idx, tier in enumerate(normalized_tiers):
        stage_index = season_idx * total_tiers + tier_idx + 1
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
        total_comps = len(season_comps)

        if progress_cb is not None:
            await progress_cb(
                current_season=clean_season,
                current_tier=tier,
                stage_index=stage_index,
                total_stages=total_stages,
                current_comp=0,
                total_comps=total_comps,
            )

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

        pre_avg_map, pre_eff_counts = _compute_cross_tier_weighted_avg_with_counts(pre_sessions_by_tier, tier)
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
            eff_n = float(pre_eff_counts.get(fc, 0.0))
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
                "ema_starts": eff_n,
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

        for comp_idx, comp in enumerate(season_comps, start=1):
            if progress_cb is not None and (comp_idx == 1 or comp_idx == total_comps or comp_idx % 4 == 0):
                await progress_cb(
                    current_season=clean_season,
                    current_tier=tier,
                    stage_index=stage_index,
                    total_stages=total_stages,
                    current_comp=comp_idx,
                    total_comps=total_comps,
                )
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

            debut_avg_map, debut_eff_map = _compute_cross_tier_weighted_avg_with_counts(sessions_before_comp, tier)

            # Dodaj bieżący konkurs do bufora dla kolejnych debiutantów w trakcie sezonu
            rolling_sessions[tier] = ([comp] + list(rolling_sessions.get(tier) or []))[:_SEED_COMPETITIONS_LIMIT]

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
                    open_starts = float(debut_eff_map.get(fc, 0.0))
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
                        "ema_starts": open_starts,
                        "wc_bonus_flag": fc in wc_season_starters,
                        "entries": [],
                    }
                    state_by_fc[fc] = st
                else:
                    old_price = round_pk_price(float(st["price"]))

                actual_pts = _extract_session_points(row)
                expected_pts = _expected_points_for_price(old_price)
                new_ema, new_starts, new_price = _advance_ema_on_participation(
                    st["last_avg"],
                    st["ema_starts"],
                    actual_pts,
                )
                actual_delta = round_pk_money(new_price - old_price)

                st["previous_price"] = old_price
                st["price"] = new_price
                st["price_delta"] = actual_delta
                st["price_updated_at"] = comp_dt
                st["last_avg"] = new_ema
                st["ema_starts"] = new_starts
                if tier == "COC":
                    st["wc_bonus_flag"] = fc in wc_season_starters

                entry: Dict[str, Any] = {
                    "tier": tier,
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
                st["entries"].append(entry)

                hist_doc: Dict[str, Any] = {
                    "tier": tier,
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
                history_docs_to_insert.append(hist_doc)

            # Wygaszanie EMA dla zawodników śledzonych w cyklu, którzy opuścili ten konkurs
            for abs_fc, st in state_by_fc.items():
                if abs_fc in seen_participants:
                    continue
                if st["last_avg"] <= 0.0:
                    continue
                prev_p = round_pk_price(float(st["price"]))
                decayed_ema, decayed_price = _decay_ema_on_absence(st["last_avg"], st["ema_starts"])
                st["last_avg"] = decayed_ema
                st["previous_price"] = prev_p
                st["price"] = decayed_price
                st["price_delta"] = round_pk_money(decayed_price - prev_p)
                st["price_updated_at"] = comp_dt

        # Bezpieczne czyszczenie i zapis wyłącznie kolekcji cenowych danego cyklu i sezonu
        clean_or: List[Dict[str, Any]] = [
            {"season": clean_season},
            {"date": {"$gte": season_date_min, "$lte": season_date_max}},
        ]
        if season_comp_ids:
            clean_or.append({"session_id": {"$in": list(season_comp_ids)}})

        if tier == "COC":
            await db["pk_price_history"].delete_many({"$or": clean_or})

            existing_pk_docs = await db["pk_athletes_prices"].find(
                {},
                {"_id": 1, "price_history": 1},
            ).to_list(length=5000)
            existing_hist_by_fc = {d["_id"]: list(d.get("price_history") or []) for d in existing_pk_docs}

            pk_ops: List[Any] = []
            final_fcs = set(state_by_fc.keys())
            stale_fcs = [doc_id for doc_id in existing_hist_by_fc.keys() if doc_id not in final_fcs]
            if stale_fcs:
                pk_ops.append(DeleteMany({"_id": {"$in": stale_fcs}}))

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
                pk_ops.append(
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
                                "ema_starts": st["ema_starts"],
                                "price_history": combined_history,
                            }
                        },
                        upsert=True,
                    )
                )

            if pk_ops:
                await db["pk_athletes_prices"].bulk_write(pk_ops, ordered=False)
            if history_docs_to_insert:
                pk_history_docs = [
                    {k: v for k, v in hd.items() if k != "tier"}
                    for hd in history_docs_to_insert
                ]
                await db["pk_price_history"].insert_many(pk_history_docs, ordered=False)

        # Kanoniczny zapis wielosezonowy dla wszystkich cykli (`COC`, `WC`, `FC`) w `engine_tier_*`
        await db["engine_tier_price_history"].delete_many({"tier": tier, "$or": clean_or})

        existing_docs = await db["engine_tier_prices"].find(
            {"tier": tier},
            {"_id": 1, "fis_code": 1, "full_name": 1, "country_code": 1, "last_points_avg": 1, "price_history": 1},
        ).to_list(length=5000)
        existing_by_id = {d["_id"]: d for d in existing_docs}

        # W kanonicznej kolekcji `engine_tier_prices` zapisujemy w danym sezonie uczestników tego cyklu
        active_season_state = {
            fc: st for fc, st in state_by_fc.items() if fc in season_participants
        }
        ops: List[Any] = []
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
                            "ema_starts": st["ema_starts"],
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


_REPLAY_LOCK_EVENT_ID = "engine_pricing_replay_state"
_REPLAY_LOCK_LEASE_SECONDS = 900


class PricingReplayBusyError(RuntimeError):
    """Wyjątek podnoszony, gdy w bazie danych trwa już przeliczanie cen."""


def _coerce_utc_dt(raw: Any) -> Optional[datetime.datetime]:
    if isinstance(raw, datetime.datetime):
        return raw.replace(tzinfo=datetime.timezone.utc) if raw.tzinfo is None else raw.astimezone(datetime.timezone.utc)
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            return dt.replace(tzinfo=datetime.timezone.utc) if dt.tzinfo is None else dt.astimezone(datetime.timezone.utc)
        except ValueError:
            return None
    return None


def _iso_or_none(raw: Any) -> Optional[str]:
    dt = _coerce_utc_dt(raw)
    return dt.isoformat() if dt is not None else None


def normalize_replay_seasons_and_tiers(
    seasons: Optional[Iterable[str]] = None,
    tiers: Iterable[str] = ENGINE_TIERS,
) -> Tuple[List[str], List[str]]:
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

    normalized_tiers: List[str] = []
    for raw_t in tiers:
        t_up = str(raw_t or "").strip().upper()
        if t_up not in ENGINE_TIERS:
            raise ValueError(f"Nieobsługiwany cykl do replayu: {raw_t}")
        if t_up not in normalized_tiers:
            normalized_tiers.append(t_up)
    if not normalized_tiers:
        raise ValueError("Musisz wskazać co najmniej jeden cykl (COC, WC, FC).")

    return target_seasons, normalized_tiers


async def acquire_pricing_replay_lock(
    db,
    *,
    owner: str,
    seasons: List[str],
    tiers: List[str],
) -> bool:
    """Atomowy lock w kolekcji `system_events` zapobiegający równoległemu przeliczaniu cen."""
    if db is None:
        return True
    col = db["system_events"]
    now = utc_now()
    lease_exp = now + datetime.timedelta(seconds=_REPLAY_LOCK_LEASE_SECONDS)
    total_stages = max(1, len(seasons) * len(tiers))

    existing = await col.find_one({"_id": _REPLAY_LOCK_EVENT_ID}, {"_id": 1})
    if existing is None:
        try:
            await col.insert_one({"_id": _REPLAY_LOCK_EVENT_ID, "is_running": False, "status": "idle"})
        except DuplicateKeyError:
            pass

    res = await col.update_one(
        {
            "_id": _REPLAY_LOCK_EVENT_ID,
            "$or": [
                {"is_running": {"$ne": True}},
                {"lease_expires_at": {"$lte": now}},
            ],
        },
        {
            "$set": {
                "is_running": True,
                "status": "running",
                "owner": str(owner or "admin"),
                "seasons": list(seasons),
                "tiers": list(tiers),
                "stage_index": 0,
                "total_stages": total_stages,
                "current_season": seasons[0] if seasons else None,
                "current_tier": tiers[0] if tiers else None,
                "current_comp": 0,
                "total_comps": 0,
                "percent": 0,
                "message": "Inicjalizacja...",
                "error": None,
                "result": None,
                "started_at": now,
                "updated_at": now,
                "finished_at": None,
                "lease_expires_at": lease_exp,
            }
        },
    )
    return bool(getattr(res, "modified_count", 0) == 1)


async def update_pricing_replay_progress(db, **fields: Any) -> None:
    if db is None:
        return
    now = utc_now()
    payload = dict(fields)
    payload["updated_at"] = now
    payload["lease_expires_at"] = now + datetime.timedelta(seconds=_REPLAY_LOCK_LEASE_SECONDS)
    await db["system_events"].update_one(
        {"_id": _REPLAY_LOCK_EVENT_ID, "is_running": True},
        {"$set": payload},
    )


async def release_pricing_replay_lock(
    db,
    *,
    status: str,
    message: str = "",
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    if db is None:
        return
    now = utc_now()
    update_fields: Dict[str, Any] = {
        "is_running": False,
        "status": status,
        "message": message,
        "error": error,
        "updated_at": now,
        "finished_at": now,
        "lease_expires_at": None,
    }
    if status == "completed":
        update_fields["percent"] = 100
    if result is not None:
        update_fields["result"] = result
    await db["system_events"].update_one(
        {"_id": _REPLAY_LOCK_EVENT_ID},
        {"$set": update_fields},
        upsert=True,
    )


async def get_pricing_replay_status(db) -> Dict[str, Any]:
    """Zwraca bieżący stan blokady DB oraz postępu przeliczania cen."""
    default_payload: Dict[str, Any] = {
        "is_running": False,
        "status": "idle",
        "owner": None,
        "seasons": [],
        "tiers": [],
        "stage_index": 0,
        "total_stages": 0,
        "current_season": None,
        "current_tier": None,
        "current_comp": 0,
        "total_comps": 0,
        "percent": 0,
        "message": "",
        "started_at": None,
        "updated_at": None,
        "finished_at": None,
        "result": None,
        "error": None,
    }
    if db is None:
        return default_payload

    doc = await db["system_events"].find_one({"_id": _REPLAY_LOCK_EVENT_ID})
    if not doc:
        return default_payload

    is_running = bool(doc.get("is_running", False))
    lease_dt = _coerce_utc_dt(doc.get("lease_expires_at"))
    now = utc_now()
    if is_running and lease_dt is not None and lease_dt <= now:
        await release_pricing_replay_lock(
            db,
            status="idle",
            message="Poprzednia blokada wygasła.",
        )
        is_running = False
        status_val = "idle"
    else:
        status_val = str(doc.get("status") or ("running" if is_running else "idle"))

    return {
        "is_running": is_running,
        "status": status_val,
        "owner": doc.get("owner"),
        "seasons": list(doc.get("seasons") or []),
        "tiers": list(doc.get("tiers") or []),
        "stage_index": int(doc.get("stage_index") or 0),
        "total_stages": int(doc.get("total_stages") or 0),
        "current_season": doc.get("current_season"),
        "current_tier": doc.get("current_tier"),
        "current_comp": int(doc.get("current_comp") or 0),
        "total_comps": int(doc.get("total_comps") or 0),
        "percent": int(doc.get("percent") or 0),
        "message": str(doc.get("message") or ""),
        "started_at": _iso_or_none(doc.get("started_at")),
        "updated_at": _iso_or_none(doc.get("updated_at")),
        "finished_at": _iso_or_none(doc.get("finished_at")),
        "result": doc.get("result"),
        "error": doc.get("error"),
    }


async def replay_seasons_prices(
    db,
    seasons: Optional[Iterable[str]] = None,
    tiers: Iterable[str] = ENGINE_TIERS,
    *,
    owner: str = "admin",
    _already_locked: bool = False,
) -> Dict[str, Any]:
    """
    Odtwarza chronologicznie ceny dla listy sezonów (domyślnie poprzedni i bieżący sezon, np. ["2026", "2027"])
    pod atomowym lockiem w bazie (`system_events`) i z aktualizacją postępu.
    """
    target_seasons, normalized_tiers = normalize_replay_seasons_and_tiers(seasons, tiers)

    if not _already_locked:
        acquired = await acquire_pricing_replay_lock(
            db,
            owner=owner,
            seasons=target_seasons,
            tiers=normalized_tiers,
        )
        if not acquired:
            raise PricingReplayBusyError("Przeliczanie cen jest już w toku.")

    async def _on_progress(
        *,
        current_season: str,
        current_tier: str,
        stage_index: int,
        total_stages: int,
        current_comp: int,
        total_comps: int,
    ) -> None:
        base_pct = (max(0, stage_index - 1) / max(1, total_stages)) * 100.0
        comp_frac = (current_comp / total_comps) if total_comps > 0 else 0.5
        pct = int(min(99, max(1, round(base_pct + (comp_frac / max(1, total_stages)) * 100.0))))
        msg = (
            f"{current_season} · {current_tier} ({current_comp}/{total_comps})"
            if total_comps > 0
            else f"{current_season} · {current_tier}"
        )
        await update_pricing_replay_progress(
            db,
            current_season=current_season,
            current_tier=current_tier,
            stage_index=stage_index,
            total_stages=total_stages,
            current_comp=current_comp,
            total_comps=total_comps,
            percent=pct,
            message=msg,
        )

    try:
        all_history_info = await _fetch_active_athletes_with_history(db)
        active_by_fc: Dict[int, Dict[str, Any]] = all_history_info["active_by_fc"]
        eligible_codes: Set[int] = all_history_info["any_history_codes"]

        seasons_results: Dict[str, Any] = {}
        total_seasons = len(target_seasons)
        for s_idx, s in enumerate(target_seasons):
            default_seed_date, season_date_min, season_date_max = _season_window_bounds(s)
            res = await _replay_season_prices_core(
                db,
                clean_season=s,
                normalized_tiers=normalized_tiers,
                default_seed_date=default_seed_date,
                season_date_min=season_date_min,
                season_date_max=season_date_max,
                season_variants=_season_variants(s),
                active_by_fc=active_by_fc,
                eligible_codes=eligible_codes,
                season_idx=s_idx,
                total_seasons=total_seasons,
                progress_cb=_on_progress,
            )
            seasons_results[s] = res.get("tiers") or {}

        last_season = target_seasons[-1]
        final_res = {
            "status": "replayed",
            "season": last_season,
            "seasons": target_seasons,
            "tiers": seasons_results.get(last_season, {}),
            "seasons_results": seasons_results,
        }
        await release_pricing_replay_lock(
            db,
            status="completed",
            message="Zakończono pomyślnie",
            result=final_res,
        )
        return final_res
    except Exception as exc:
        await release_pricing_replay_lock(
            db,
            status="failed",
            message=str(exc)[:300],
            error=str(exc)[:300],
        )
        raise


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
            "ema_starts": 0.0,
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


_BOOTSTRAP_LOCK = asyncio.Lock()


async def get_tier_prices_map(db, tier: str) -> Dict[int, Dict[str, Any]]:
    """
    Uniwersalny odczyt bieżących wycen wybranego cyklu (`WC`, `COC`, `FC`) z kanonicznej
    kolekcji `engine_tier_prices` (z fallbackiem do `pk_athletes_prices` dla `COC`),
    przygotowany pod rozdzielone moduły Fantasy PK (`COC`), przyszły Fantasy WC (`WC`)
    oraz łączony Fantasy.
    """
    if db is None:
        return {}
    clean_tier = str(tier or "").strip().upper()
    if clean_tier not in ENGINE_TIERS:
        raise ValueError(f"Nieobsługiwany cykl cenowy: {tier}")

    docs = await db["engine_tier_prices"].find(
        {"tier": clean_tier},
        {
            "_id": 0,
            "tier": 1,
            "fis_code": 1,
            "full_name": 1,
            "country_code": 1,
            "price": 1,
            "previous_price": 1,
            "price_delta": 1,
            "price_updated_at": 1,
            "last_points_avg": 1,
            "ema_starts": 1,
        },
    ).to_list(length=5000)

    out: Dict[int, Dict[str, Any]] = {}
    for doc in docs:
        fc = normalize_fis_code(doc.get("fis_code"))
        if fc is not None:
            out[fc] = doc

    if clean_tier == "COC" and not out:
        pk_docs = await db["pk_athletes_prices"].find(
            {},
            {
                "_id": 1,
                "fis_code": 1,
                "full_name": 1,
                "country_code": 1,
                "price": 1,
                "previous_price": 1,
                "price_delta": 1,
                "price_updated_at": 1,
                "last_coc_points_avg": 1,
                "ema_starts": 1,
            },
        ).to_list(length=5000)
        for doc in pk_docs:
            fc = normalize_fis_code(doc.get("fis_code") or doc.get("_id"))
            if fc is not None:
                out[fc] = {
                    "tier": "COC",
                    "fis_code": fc,
                    "full_name": doc.get("full_name"),
                    "country_code": doc.get("country_code"),
                    "price": doc.get("price"),
                    "previous_price": doc.get("previous_price"),
                    "price_delta": doc.get("price_delta"),
                    "price_updated_at": doc.get("price_updated_at"),
                    "last_points_avg": doc.get("last_coc_points_avg"),
                    "ema_starts": doc.get("ema_starts"),
                }
    return out


async def _find_missing_bootstrap_tiers(db) -> List[str]:
    missing_tiers: List[str] = []
    for t in ENGINE_TIERS:
        has_tier = await db["engine_tier_prices"].count_documents({"tier": t}, limit=1)
        if has_tier > 0:
            continue
        has_tier_sessions = await db["sessions"].count_documents(
            {
                "category_code": {"$in": _tier_categories_for(t)},
                "session_type": "COMPETITION",
            },
            limit=1,
        )
        if has_tier_sessions > 0:
            missing_tiers.append(t)
    if "COC" not in missing_tiers:
        has_pk = await db["pk_athletes_prices"].count_documents({}, limit=1)
        if has_pk == 0:
            has_any_sessions = await db["sessions"].count_documents(
                {"session_type": "COMPETITION"},
                limit=1,
            )
            if has_any_sessions > 0:
                missing_tiers.append("COC")
    return missing_tiers


async def ensure_engine_prices_bootstrapped(db) -> Dict[str, Any]:
    """
    Bezpieczny auto-bootstrap brakujących cykli (`COC`, `WC`, `FC`) w kanonicznej kolekcji
    `engine_tier_prices` (oraz `pk_athletes_prices`), wykonywany raz przy starcie lub pierwszym
    zapytaniu o historię cen bez naruszania klubów, kolejek, rozliczeń ani snapshotów ESM.
    """
    if db is None:
        return {"status": "no_db", "replayed_tiers": []}

    if not await _find_missing_bootstrap_tiers(db):
        return {"status": "already_ready", "replayed_tiers": []}

    async with _BOOTSTRAP_LOCK:
        missing_tiers = await _find_missing_bootstrap_tiers(db)
        if not missing_tiers:
            return {"status": "already_ready", "replayed_tiers": []}

        try:
            res = await replay_seasons_prices(
                db,
                seasons=None,
                tiers=missing_tiers,
                owner="auto_bootstrap",
            )
            return {
                "status": "bootstrapped",
                "replayed_tiers": missing_tiers,
                "seasons": res.get("seasons", []),
            }
        except PricingReplayBusyError:
            return {"status": "already_running", "replayed_tiers": []}

