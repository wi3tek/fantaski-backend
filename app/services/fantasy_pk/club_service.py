import asyncio
import datetime
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from pymongo.errors import DuplicateKeyError

from app.config import COMPETITION_POINTS
from app.infrastructure.cache import clear_cache, get_cached_value, set_cached_value
from app.services.draft_service import get_current_fis_season_code
from app.services.fantasy_pk.constants import (
    PK_ALLOWED_BONUSES,
    PK_BONUS_CAPTAIN,
    PK_BONUS_LIMITS,
    PK_BONUS_WILDCARD,
    PK_BUDGET_START,
    PK_CATEGORY_CODE,
    PK_CLUB_NAME_MAX_LEN,
    PK_CLUB_NAME_MIN_LEN,
    PK_FREE_TRANSFERS_PER_GW,
    PK_GAMEWEEK_LOCKED,
    PK_GAMEWEEK_SCORED,
    PK_GAMEWEEK_UPCOMING,
    PK_TRANSFER_PENALTY_PTS,
    normalize_fis_code,
    round_pk_money,
    utc_now,
)
from app.services.fantasy_pk.gameweek_service import get_editing_window_state, get_pk_gameweeks
from app.services.fantasy_pk.pricing_engine import ensure_debutant_pk_prices, seed_pk_prices
from app.services.fantasy_pk.settings_service import get_effective_pk_settings
from app.services.fantasy_pk.scoring_service import (
    compute_gameweek_points_by_fis,
    ensure_clubs_locked_for_gameweek,
    validate_squad_composition,
)
from app.services.prediction.start_list_service import detect_start_list_fis_codes_for_event
from app.services.recent_form import fetch_recent_form_map
from app.services.scrapers.schedule_window import parse_utc_datetime


def _serialize_dt(val: Any) -> Optional[str]:
    if isinstance(val, datetime.datetime):
        if val.tzinfo is None:
            val = val.replace(tzinfo=datetime.timezone.utc)
        return val.isoformat()
    if val is None:
        return None
    return str(val)


def _serialize_gw(gw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(gw["_id"]),
        "season": str(gw.get("season") or ""),
        "event_id": str(gw.get("event_id") or ""),
        "place": str(gw.get("place") or ""),
        "country": str(gw.get("country") or ""),
        "start_date": str(gw.get("start_date") or ""),
        "deadline_utc": _serialize_dt(gw.get("deadline_utc")),
        "deadline_basis_applied": gw.get("deadline_basis_applied"),
        "deadline_offset_minutes": gw.get("deadline_offset_minutes"),
        "status": str(gw.get("status") or PK_GAMEWEEK_UPCOMING),
        "session_ids": list(gw.get("session_ids") or []),
        "processed_at": _serialize_dt(gw.get("processed_at")),
    }


async def _ensure_locked_gameweeks_processed(db, gameweeks: List[Dict[str, Any]]) -> None:
    for gw in gameweeks:
        if gw.get("status") == PK_GAMEWEEK_LOCKED:
            await ensure_clubs_locked_for_gameweek(db, gw)


async def _collect_weekend_training_fis_codes(db, target_gw: Dict[str, Any]) -> set[int]:
    """Zbiera kody FIS zawodników z sesji treningowych / próbnych danego weekendu COC (gdy brak QUA)."""
    if db is None or not target_gw:
        return set()
    place = str(target_gw.get("place") or "").strip()
    start_date = str(target_gw.get("start_date") or "")[:10]
    event_id = str(target_gw.get("event_id") or "").strip()
    if not start_date and not event_id:
        return set()

    date_filters: List[str] = []
    if start_date:
        try:
            base_dt = datetime.date.fromisoformat(start_date)
            date_filters = [(base_dt + datetime.timedelta(days=off)).isoformat() for off in (-2, -1, 0, 1, 2)]
        except ValueError:
            date_filters = [start_date]

    query: Dict[str, Any] = {
        "category_code": PK_CATEGORY_CODE,
        "session_type": {"$in": ["TRAINING", "TRIAL"]},
        "gender": {"$ne": "W"},
        "is_cancelled": {"$ne": True},
        "results_data.results.0": {"$exists": True},
    }
    if event_id:
        query["event_id"] = event_id
    elif place and date_filters:
        query["event_place"] = place
        query["date"] = {"$in": date_filters}
    else:
        return set()

    docs = await db["sessions"].find(
        query,
        {"_id": 0, "results_data.results.fis_code": 1},
    ).to_list(length=20)
    codes: set[int] = set()
    for doc in docs:
        for row in (doc.get("results_data") or {}).get("results") or []:
            if not isinstance(row, dict):
                continue
            fc = normalize_fis_code(row.get("fis_code"))
            if fc is not None:
                codes.add(fc)
    return codes


async def _detect_active_coc_start_list(db, gameweeks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Sprawdza oficjalną listę startową PDF dla najbliższego/aktywnego weekendu COC."""
    target_gw = next(
        (g for g in gameweeks if g.get("status") == PK_GAMEWEEK_LOCKED),
        None,
    ) or next(
        (g for g in gameweeks if g.get("status") == PK_GAMEWEEK_UPCOMING),
        None,
    )
    if not target_gw:
        return {
            "found": False,
            "source_label": "",
            "codes": set(),
            "training_codes": set(),
            "gameweek_id": None,
            "event_place": None,
            "start_date": None,
        }

    place = str(target_gw.get("place") or "").strip()
    start_date = str(target_gw.get("start_date") or "").strip()
    if not place or not start_date:
        return {
            "found": False,
            "source_label": "",
            "codes": set(),
            "training_codes": set(),
            "gameweek_id": str(target_gw["_id"]),
            "event_place": place or None,
            "start_date": start_date or None,
        }

    # Konkurs w weekendzie może być od start_date do start_date + 3 dni
    try:
        base_dt = datetime.date.fromisoformat(start_date[:10])
        target_end = (base_dt + datetime.timedelta(days=2)).isoformat()
    except ValueError:
        target_end = start_date

    codes, label = await detect_start_list_fis_codes_for_event(
        db,
        hill_place=place,
        target_date_str=target_end,
        competition_type=PK_CATEGORY_CODE,
    )
    if not codes and target_end != start_date:
        codes, label = await detect_start_list_fis_codes_for_event(
            db,
            hill_place=place,
            target_date_str=start_date,
            competition_type=PK_CATEGORY_CODE,
        )
    training_codes = await _collect_weekend_training_fis_codes(db, target_gw)

    return {
        "found": bool(codes),
        "source_label": label or "",
        "codes": {int(c) for c in codes if normalize_fis_code(c) is not None},
        "training_codes": training_codes,
        "gameweek_id": str(target_gw["_id"]),
        "event_place": place,
        "start_date": start_date[:10],
    }


async def _fetch_coc_season_points_map(db, season: str) -> Dict[int, int]:
    """Sumuje punkty klasyfikacji generalnej PK (COC IND) w podanym sezonie dla każdego skoczka."""
    s_clean = str(season or "").strip()
    if not s_clean:
        return {}
    variants = [s_clean]
    if s_clean.isdigit() and len(s_clean) == 4:
        yr = int(s_clean)
        variants.extend([f"{yr - 1}/{s_clean}", f"{yr - 1}/{s_clean[-2:]}"])
    cursor = db["sessions"].find(
        {
            "season": {"$in": variants},
            "category_code": PK_CATEGORY_CODE,
            "session_type": "COMPETITION",
            "gender": {"$ne": "W"},
            "is_cancelled": {"$ne": True},
            "results_data.is_cancelled": {"$ne": True},
            "results_data.results.0": {"$exists": True},
        },
        {"_id": 1, "type": 1, "title": 1, "results_data.results": 1},
    )
    docs = await cursor.to_list(length=200)
    totals: Dict[int, int] = {}
    for doc in docs:
        t_up = str(doc.get("type") or "").strip().upper()
        title_low = str(doc.get("title") or "").strip().lower()
        if t_up and t_up != "IND":
            continue
        if "team" in title_low or "super team" in title_low or "duet" in title_low:
            continue
        for row in (doc.get("results_data") or {}).get("results") or []:
            if not isinstance(row, dict):
                continue
            fc = normalize_fis_code(row.get("fis_code"))
            if fc is None:
                continue
            pts_raw = row.get("competition_points")
            pts = 0
            if pts_raw is not None:
                try:
                    pts = int(float(pts_raw))
                except (TypeError, ValueError):
                    pts = 0
            else:
                rk_raw = row.get("rank")
                st_up = str(row.get("status") or "").strip().upper()
                if st_up in {"", "CLASSIFIED"} and rk_raw is not None:
                    try:
                        pts = int(COMPETITION_POINTS.get(int(str(rk_raw).strip().rstrip(".")), 0))
                    except (TypeError, ValueError):
                        pts = 0
            if pts > 0:
                totals[fc] = totals.get(fc, 0) + pts
    return totals


def _serialize_recent_price_history(raw_history: Any, limit: int = 6) -> List[Dict[str, Any]]:
    """Buduje lekką tablicę ostatnich zmian ceny PK do natychmiastowego wyświetlenia w modalu."""
    if not isinstance(raw_history, list) or not raw_history:
        return []
    out: List[Dict[str, Any]] = []
    for entry in raw_history[-max(1, int(limit)):]:
        if not isinstance(entry, dict):
            continue
        price_raw = entry.get("price")
        if price_raw is None:
            continue
        try:
            price_val = round_pk_money(float(price_raw))
        except (TypeError, ValueError):
            continue
        delta_raw = entry.get("delta")
        try:
            delta_val = round_pk_money(float(delta_raw)) if delta_raw is not None else 0.0
        except (TypeError, ValueError):
            delta_val = 0.0

        date_val = str(entry.get("date") or "")[:10]
        if not date_val:
            dt_iso = _serialize_dt(entry.get("updated_at"))
            date_val = dt_iso[:10] if dt_iso else ""

        actual_pts_raw = entry.get("actual_pts")
        actual_pts: Optional[int] = None
        if actual_pts_raw is not None:
            try:
                actual_pts = int(actual_pts_raw)
            except (TypeError, ValueError):
                actual_pts = None

        out.append({
            "event_place": entry.get("event_place") or None,
            "date": date_val or None,
            "price": price_val,
            "delta": delta_val,
            "actual_pts": actual_pts,
            "source": str(entry.get("source") or "seed"),
        })
    return out


async def _compute_ownership_stats(db) -> tuple[int, Dict[int, int]]:
    """Zlicza łączną liczbę klubów PK oraz w ilu klubach występuje każdy skoczek (TSB %)."""
    if db is None:
        return 0, {}
    try:
        clubs_col = db["pk_clubs"]
    except KeyError:
        return 0, {}
    clubs = await clubs_col.find({}, {"_id": 0, "starters": 1, "bench": 1}).to_list(length=10000)
    total_clubs = len(clubs)
    counts: Dict[int, int] = {}
    for club in clubs:
        unique_8 = {
            fc
            for fc in (
                normalize_fis_code(x)
                for x in (list(club.get("starters") or []) + list(club.get("bench") or []))
            )
            if fc is not None
        }
        for fc in unique_8:
            counts[fc] = counts.get(fc, 0) + 1
    return total_clubs, counts


async def _fetch_last_gw_points_and_meta(
    db,
    gameweeks: List[Dict[str, Any]],
) -> tuple[Optional[Dict[str, Any]], Dict[int, int]]:
    """Zwraca metadane oraz mapę punktów zawodników z ostatniej zakończonej kolejki PK z wynikami."""
    _min_dt = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
    candidates = [
        g
        for g in gameweeks
        if g.get("status") in (PK_GAMEWEEK_SCORED, PK_GAMEWEEK_LOCKED)
        and g.get("session_ids")
    ]
    candidates.sort(
        key=lambda g: (
            str(g.get("start_date") or ""),
            parse_utc_datetime(g.get("deadline_utc")) or _min_dt,
        ),
        reverse=True,
    )
    if not candidates:
        return None, {}

    recent_candidates = candidates[:8]
    all_sids = list(
        {
            str(sid)
            for g in recent_candidates
            for sid in (g.get("session_ids") or [])
            if sid
        }
    )
    if not all_sids:
        return None, {}

    sessions = await db["sessions"].find(
        {"_id": {"$in": all_sids}},
        {"_id": 1, "is_cancelled": 1, "results_status": 1, "results_data": 1},
    ).to_list(length=len(all_sids) + 5)
    sess_by_id = {str(s["_id"]): s for s in sessions}

    for gw in recent_candidates:
        gw_sids = [str(s) for s in (gw.get("session_ids") or []) if s]
        gw_sessions = [sess_by_id[sid] for sid in gw_sids if sid in sess_by_id]
        pts_map = compute_gameweek_points_by_fis(gw_sessions)
        has_any_results = any(
            isinstance((s.get("results_data") or {}).get("results"), list)
            and len((s.get("results_data") or {}).get("results") or []) > 0
            and s.get("is_cancelled") is not True
            and (s.get("results_data") or {}).get("is_cancelled") is not True
            for s in gw_sessions
        )
        if has_any_results:
            meta = {
                "id": str(gw["_id"]),
                "place": str(gw.get("place") or ""),
                "country": str(gw.get("country") or ""),
                "start_date": str(gw.get("start_date") or ""),
            }
            return meta, pts_map

    return None, {}


def _build_upcoming_fixtures(gameweeks: List[Dict[str, Any]], limit: int = 3) -> List[Dict[str, Any]]:
    """Zwraca najbliższe 3 konkursy/skocznie z kalendarza PK o statusie UPCOMING."""
    _max_dt = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)
    upcoming = [g for g in gameweeks if g.get("status") == PK_GAMEWEEK_UPCOMING]
    upcoming.sort(
        key=lambda g: (
            str(g.get("start_date") or ""),
            parse_utc_datetime(g.get("deadline_utc")) or _max_dt,
        )
    )
    out: List[Dict[str, Any]] = []
    for gw in upcoming[: max(1, int(limit))]:
        out.append({
            "id": str(gw["_id"]),
            "place": str(gw.get("place") or ""),
            "country": str(gw.get("country") or ""),
            "start_date": str(gw.get("start_date") or ""),
            "deadline_utc": _serialize_dt(gw.get("deadline_utc")),
        })
    return out


async def get_transfer_market(db) -> Dict[str, Any]:
    """
    Zwraca listę skoczków Fantasy PK z cenami PK, formą z `COC`/`WC`/`FC`,
    procentem posiadania w grze (`ownership_pct` / TSB %), punktami z ostatniej kolejki PK,
    najbliższymi 3 skoczniami kalendarza PK, ostatnią mini-historią zmian cen PK,
    punktami generalnymi PK z bieżącego i poprzedniego sezonu oraz flagą listy startowej PDF.
    """
    cached = get_cached_value("short", "pk_transfer_market_v5")
    if cached is not None:
        return cached

    if await db["pk_athletes_prices"].count_documents({}, limit=1) == 0:
        await seed_pk_prices(db)

    cur_season = get_current_fis_season_code()
    prev_season = str(int(cur_season) - 1) if cur_season.isdigit() else cur_season
    prev2_season = str(int(cur_season) - 2) if cur_season.isdigit() else cur_season

    price_docs, gameweeks, coc_pts_curr_map, coc_pts_prev_map, coc_pts_prev2_map, ownership_stats = await asyncio.gather(
        db["pk_athletes_prices"]
        .find({}, {"price_history": {"$slice": -6}})
        .sort([("price", -1), ("full_name", 1)])
        .to_list(length=1000),
        get_pk_gameweeks(db),
        _fetch_coc_season_points_map(db, cur_season),
        _fetch_coc_season_points_map(db, prev_season),
        _fetch_coc_season_points_map(db, prev2_season),
        _compute_ownership_stats(db),
    )

    total_clubs_count, ownership_count_by_fis = ownership_stats

    existing_price_ids = {
        fc for fc in (normalize_fis_code(d.get("_id") or d.get("fis_code")) for d in price_docs) if fc is not None
    }
    start_list_info, last_gw_info = await asyncio.gather(
        _detect_active_coc_start_list(db, gameweeks),
        _fetch_last_gw_points_and_meta(db, gameweeks),
    )
    last_gw_meta, last_gw_pts_map = last_gw_info
    upcoming_fixtures = _build_upcoming_fixtures(gameweeks, limit=3)

    debut_candidates = start_list_info["codes"] | set(start_list_info.get("training_codes") or set())
    missing_debuts = debut_candidates - existing_price_ids
    if missing_debuts:
        created_debuts = await ensure_debutant_pk_prices(
            db,
            missing_debuts,
            event_place=start_list_info.get("event_place"),
            event_date=start_list_info.get("start_date"),
        )
        if created_debuts:
            price_docs.extend(created_debuts.values())
            price_docs.sort(key=lambda d: (-float(d.get("price", 0.1)), str(d.get("full_name") or "")))

    fis_codes = [d["fis_code"] for d in price_docs if d.get("fis_code") is not None]
    recent_form_map, active_ath_docs = await asyncio.gather(
        fetch_recent_form_map(
            db,
            fis_codes=fis_codes,
            categories=[PK_CATEGORY_CODE],
            include_tiers=("COC", "WC", "FC"),
        ),
        db["athletes"]
        .find({"fis_code": {"$in": fis_codes}, "status": "Active", "isDisabled": {"$ne": True}}, {"_id": 0, "fis_code": 1})
        .to_list(length=len(fis_codes) + 10),
    )
    active_fis_set = {normalize_fis_code(d.get("fis_code")) for d in active_ath_docs}

    start_codes = start_list_info["codes"]
    athletes: List[Dict[str, Any]] = []
    for doc in price_docs:
        fc = normalize_fis_code(doc.get("_id") or doc.get("fis_code"))
        if fc is None:
            continue
        # Nigdy nie proponuj skoczków, którzy zakończyli karierę lub są wyłączeni
        if active_fis_set and fc not in active_fis_set:
            continue
        form = recent_form_map.get(str(fc)) or {}
        own_cnt = ownership_count_by_fis.get(fc, 0)
        ownership_pct = round((own_cnt / total_clubs_count) * 100.0, 1) if total_clubs_count > 0 else 0.0
        athletes.append({
            "fis_code": fc,
            "full_name": str(doc.get("full_name") or ""),
            "country_code": str(doc.get("country_code") or ""),
            "price": round_pk_money(float(doc.get("price", 0.1))),
            "previous_price": round_pk_money(float(doc.get("previous_price", doc.get("price", 0.1)))),
            "price_delta": round_pk_money(float(doc.get("price_delta", 0.0))),
            "price_updated_at": _serialize_dt(doc.get("price_updated_at")),
            "wc_bonus_flag": bool(doc.get("wc_bonus_flag", False)),
            "last_coc_points_avg": float(doc.get("last_coc_points_avg") or 0.0),
            "coc_pts_current": int(coc_pts_curr_map.get(fc, 0)),
            "coc_pts_prev": int(coc_pts_prev_map.get(fc, 0)),
            "coc_pts_prev2": int(coc_pts_prev2_map.get(fc, 0)),
            "ownership_pct": ownership_pct,
            "last_gw_pts": int(last_gw_pts_map.get(fc, 0)) if last_gw_meta is not None else None,
            "recent_ranks": form.get("recent_ranks") or [],
            "recent_form": form.get("recent_form") or [],
            "recent_ranks_wc": form.get("recent_ranks_wc") or [],
            "recent_form_wc": form.get("recent_form_wc") or [],
            "recent_ranks_fc": form.get("recent_ranks_fc") or [],
            "recent_form_fc": form.get("recent_form_fc") or [],
            "recent_price_history": _serialize_recent_price_history(doc.get("price_history"), limit=6),
            "on_start_list": fc in start_codes if start_list_info["found"] else False,
        })

    payload = {
        "season_current": cur_season,
        "season_prev": prev_season,
        "season_prev2": prev2_season,
        "total_clubs": total_clubs_count,
        "last_gw_meta": last_gw_meta,
        "upcoming_fixtures": upcoming_fixtures,
        "start_list": {
            "found": start_list_info["found"],
            "source_label": start_list_info["source_label"],
            "count": len(start_codes),
            "gameweek_id": start_list_info["gameweek_id"],
        },
        "athletes": athletes,
    }
    set_cached_value("short", "pk_transfer_market_v5", payload)
    return payload


def _can_edit_for_next_gw_during_lock(
    window: Dict[str, Any],
    club: Optional[Dict[str, Any]],
    requested_gameweek_id: Optional[str] = None,
) -> bool:
    """
    Pozwala nowym graczom (lub klubom założonym już po deadlinie trwającej kolejki)
    zbudować/edytować skład od razu — będzie aktywny dopiero od `next_upcoming_gw`.
    Jednocześnie blokuje transfery dla klubów uczestniczących w trwającej kolejce `LOCKED`
    aż do jej rozliczenia i przeliczenia cen PK.
    """
    if not window.get("found", True):
        return False
    next_gw = window.get("next_upcoming_gw")
    if next_gw is None:
        return False
    req_gw_id = str(requested_gameweek_id).strip() if requested_gameweek_id is not None else ""
    if req_gw_id and req_gw_id != str(next_gw["_id"]):
        return False
    if not window.get("is_locked"):
        return True
    active_locked_gw = window.get("active_locked_gw")
    if active_locked_gw is None:
        return False
    if club is None:
        return True
    if club.get("locked_snapshot_by_gw"):
        return False
    locked_dl = parse_utc_datetime(active_locked_gw.get("deadline_utc"))
    club_created = parse_utc_datetime(club.get("created_at"))
    if locked_dl is not None and club_created is not None and club_created > locked_dl:
        return True
    return False


async def _are_prices_pending_for_gw(db, gw_doc: Optional[Dict[str, Any]]) -> bool:
    """Zwraca True, gdy dla zablokowanej kolejki nie zostały jeszcze przeliczone ceny PK."""
    if db is None or not gw_doc:
        return False
    session_ids = [str(s) for s in (gw_doc.get("session_ids") or []) if s]
    if not session_ids:
        return False
    sessions = await db["sessions"].find(
        {"_id": {"$in": session_ids}},
        {"_id": 1, "is_cancelled": 1, "results_data.is_cancelled": 1},
    ).to_list(length=20)
    if sessions:
        active_sids = [
            str(s["_id"])
            for s in sessions
            if s.get("is_cancelled") is not True
            and (s.get("results_data") or {}).get("is_cancelled") is not True
        ]
    else:
        active_sids = session_ids
    if not active_sids:
        return False
    priced_docs = await db["pk_price_history"].find(
        {"session_id": {"$in": active_sids}},
        {"session_id": 1},
    ).to_list(length=500)
    priced_sids = {str(d.get("session_id")) for d in priced_docs if d.get("session_id")}
    return any(sid not in priced_sids for sid in active_sids)


async def get_my_club_details(db, current_user: Dict[str, Any]) -> Dict[str, Any]:
    """Zwraca szczegóły klubu zalogowanego użytkownika (lub has_club=False)."""
    uid = str(current_user["_id"])
    window = await get_editing_window_state(db)
    await _ensure_locked_gameweeks_processed(db, window["gameweeks"])

    club = await db["pk_clubs"].find_one({"user_id": uid})
    pk_settings = await get_effective_pk_settings(db)
    dyn_bonus_limits = dict(pk_settings["bonus_limits"])
    next_gw = window.get("next_upcoming_gw")
    active_locked_gw = window.get("active_locked_gw")
    can_create_club = (club is None) and (next_gw is not None)
    can_edit_club = _can_edit_for_next_gw_during_lock(window, club)
    prices_pending_for_locked_gw = await _are_prices_pending_for_gw(db, active_locked_gw)

    if not club:
        return {
            "has_club": False,
            "club": None,
            "is_locked": window["is_locked"],
            "can_create_club": can_create_club,
            "can_edit_club": can_edit_club,
            "lock_reason": window["reason"],
            "next_gameweek": _serialize_gw(next_gw) if next_gw else None,
            "active_locked_gameweek": _serialize_gw(active_locked_gw) if active_locked_gw else None,
            "prices_pending_for_locked_gw": prices_pending_for_locked_gw,
            "bonus_limits": dyn_bonus_limits,
            "transfer_policy": pk_settings["transfer_policy"],
            "free_transfers_per_gw": pk_settings["free_transfers_per_gw"],
            "max_banked_transfers": pk_settings["max_banked_transfers"],
            "bank_enabled": pk_settings["bank_enabled"],
            "transfer_penalty_pts": int(pk_settings.get("transfer_penalty_pts", PK_TRANSFER_PENALTY_PTS)),
            "deadline_basis": pk_settings["deadline_basis"],
            "deadline_offset_minutes": pk_settings["deadline_offset_minutes"],
            "max_per_country": pk_settings["max_per_country"],
        }

    starters = [fc for fc in (normalize_fis_code(x) for x in (club.get("starters") or [])) if fc is not None]
    bench = [fc for fc in (normalize_fis_code(x) for x in (club.get("bench") or [])) if fc is not None]
    all_8 = starters + bench

    price_docs = await db["pk_athletes_prices"].find(
        {"_id": {"$in": all_8}},
        {"price_history": {"$slice": -6}},
    ).to_list(length=16)
    price_by_fc = {int(d["_id"]): d for d in price_docs}

    recent_form_map, start_list_info, ledger_docs = await asyncio.gather(
        fetch_recent_form_map(
            db,
            fis_codes=all_8,
            categories=[PK_CATEGORY_CODE],
            include_tiers=("COC", "WC", "FC"),
        ),
        _detect_active_coc_start_list(db, window["gameweeks"]),
        db["pk_score_ledger"]
        .find({"club_id": str(club["_id"])}, {"_id": 0})
        .sort("scored_at", -1)
        .to_list(length=100),
    )

    start_codes = start_list_info["codes"]

    def _enrich_player(fc: int) -> Dict[str, Any]:
        doc = price_by_fc.get(fc) or {}
        form = recent_form_map.get(str(fc)) or {}
        return {
            "fis_code": fc,
            "full_name": str(doc.get("full_name") or f"Athlete {fc}"),
            "country_code": str(doc.get("country_code") or ""),
            "price": round_pk_money(float(doc.get("price", 0.1))),
            "previous_price": round_pk_money(float(doc.get("previous_price", doc.get("price", 0.1)))),
            "price_delta": round_pk_money(float(doc.get("price_delta", 0.0))),
            "wc_bonus_flag": bool(doc.get("wc_bonus_flag", False)),
            "recent_ranks": form.get("recent_ranks") or [],
            "recent_form": form.get("recent_form") or [],
            "recent_ranks_wc": form.get("recent_ranks_wc") or [],
            "recent_form_wc": form.get("recent_form_wc") or [],
            "recent_ranks_fc": form.get("recent_ranks_fc") or [],
            "recent_form_fc": form.get("recent_form_fc") or [],
            "recent_price_history": _serialize_recent_price_history(doc.get("price_history"), limit=6),
            "on_start_list": fc in start_codes if start_list_info["found"] else False,
        }

    enriched_starters = [_enrich_player(fc) for fc in starters]
    enriched_bench = [_enrich_player(fc) for fc in bench]
    squad_value = round_pk_money(sum(p["price"] for p in enriched_starters + enriched_bench))
    bank_balance = round_pk_money(float(club.get("bank_balance", max(0.0, PK_BUDGET_START - squad_value))))
    total_budget = round_pk_money(bank_balance + squad_value)

    bonuses_used = {
        key: int((club.get("bonuses_used") or {}).get(key, 0))
        for key in PK_ALLOWED_BONUSES
    }
    bonuses_remaining = {
        key: max(0, dyn_bonus_limits[key] - bonuses_used[key])
        for key in PK_ALLOWED_BONUSES
    }

    has_played_gw = bool(club.get("locked_snapshot_by_gw"))
    target_gw_id = str(next_gw["_id"]) if next_gw else None
    gw_start_squad = (
        list((club.get("gw_start_squad_by_gw") or {}).get(target_gw_id) or [])
        if target_gw_id
        else []
    )
    transfers_used_this_gw = len(set(all_8) - set(gw_start_squad)) if gw_start_squad else 0
    dyn_per_gw = int(pk_settings["free_transfers_per_gw"])
    dyn_max_bank = int(pk_settings["max_banked_transfers"])
    dyn_bank_enabled = bool(pk_settings["bank_enabled"])
    transfer_penalty_pts = int(pk_settings.get("transfer_penalty_pts", PK_TRANSFER_PENALTY_PTS))

    if not has_played_gw:
        free_transfers_budget_this_gw = dyn_per_gw
    elif target_gw_id and target_gw_id in (club.get("gw_free_transfers_start_by_gw") or {}):
        raw_budget = int((club.get("gw_free_transfers_start_by_gw") or {}).get(target_gw_id, dyn_per_gw))
        free_transfers_budget_this_gw = (
            min(dyn_max_bank, max(dyn_per_gw, raw_budget)) if dyn_bank_enabled else dyn_per_gw
        )
    else:
        raw_ft = int(club.get("free_transfers_available", dyn_per_gw))
        free_transfers_budget_this_gw = (
            min(dyn_max_bank, max(dyn_per_gw, raw_ft)) if dyn_bank_enabled else dyn_per_gw
        )

    history = [
        {
            "gameweek_id": str(item.get("gameweek_id") or ""),
            "raw_starters_pts": int(item.get("raw_starters_pts") or 0),
            "auto_subs": list(item.get("auto_subs") or []),
            "captain_bonus_pts": int(item.get("captain_bonus_pts") or 0),
            "bench_pts_counted": int(item.get("bench_pts_counted") or 0),
            "gross_pts": int(
                item.get("gross_pts")
                if item.get("gross_pts") is not None
                else int(item.get("final_pts") or 0) + int(item.get("transfer_penalty") or 0)
            ),
            "transfer_penalty": int(item.get("transfer_penalty") or 0),
            "extra_transfers": int(item.get("extra_transfers") or 0),
            "bonus_applied": item.get("bonus_applied"),
            "final_pts": int(item.get("final_pts") or 0),
            "scored_at": _serialize_dt(item.get("scored_at")),
        }
        for item in ledger_docs
    ]

    return {
        "has_club": True,
        "club": {
            "id": str(club["_id"]),
            "user_id": uid,
            "name": str(club.get("name") or ""),
            "starters": starters,
            "bench": bench,
            "starters_details": enriched_starters,
            "bench_details": enriched_bench,
            "captain_fis_code": normalize_fis_code(club.get("captain_fis_code")),
            "active_bonus": club.get("active_bonus"),
            "bonuses_used": bonuses_used,
            "bonuses_remaining": bonuses_remaining,
            "free_transfers_available": int(club.get("free_transfers_available", pk_settings["free_transfers_per_gw"])),
            "free_transfers_budget_this_gw": free_transfers_budget_this_gw,
            "pending_transfer_penalty": int(club.get("pending_transfer_penalty") or 0),
            "pending_extra_transfers": int(club.get("pending_extra_transfers") or 0),
            "unlimited_transfers": not has_played_gw,
            "transfers_used_this_gw": transfers_used_this_gw,
            "gw_start_squad": gw_start_squad or all_8,
            "bank_balance": bank_balance,
            "squad_value": squad_value,
            "total_budget": total_budget,
            "total_points": int(club.get("total_points") or 0),
            "best_gameweek_points": int(club.get("best_gameweek_points") or 0),
            "effective_from_gameweek": club.get("effective_from_gameweek")
            or (str(next_gw["_id"]) if (not has_played_gw and next_gw) else None),
            "created_at": _serialize_dt(club.get("created_at")),
            "updated_at": _serialize_dt(club.get("updated_at")),
        },
        "history": history,
        "is_locked": window["is_locked"],
        "can_create_club": can_create_club,
        "can_edit_club": can_edit_club,
        "lock_reason": window["reason"],
        "next_gameweek": _serialize_gw(next_gw) if next_gw else None,
        "active_locked_gameweek": _serialize_gw(active_locked_gw) if active_locked_gw else None,
        "prices_pending_for_locked_gw": prices_pending_for_locked_gw,
        "start_list": {
            "found": start_list_info["found"],
            "source_label": start_list_info["source_label"],
            "count": len(start_codes),
        },
        "bonus_limits": dyn_bonus_limits,
        "transfer_policy": pk_settings["transfer_policy"],
        "free_transfers_per_gw": pk_settings["free_transfers_per_gw"],
        "max_banked_transfers": pk_settings["max_banked_transfers"],
        "bank_enabled": pk_settings["bank_enabled"],
        "transfer_penalty_pts": transfer_penalty_pts,
        "deadline_basis": pk_settings["deadline_basis"],
        "deadline_offset_minutes": pk_settings["deadline_offset_minutes"],
        "max_per_country": pk_settings["max_per_country"],
    }


async def save_my_club(
    db,
    current_user: Dict[str, Any],
    *,
    name: str,
    starters: List[int],
    bench: List[int],
    captain_fis_code: Optional[int] = None,
    active_bonus: Optional[str] = None,
    gameweek_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Tworzy lub aktualizuje klub Fantasy PK przed deadlinem kolejki:
    - Po deadlinie / w trakcie zablokowanej kolejki zwraca HTTP 409.
    - Pilnuje limitu 8 skoczków (4+4), dynamicznego limitu na kraj (1–3), budżetu, limitu transferów i bonusów.
    """
    uid = str(current_user["_id"])
    window = await get_editing_window_state(db, requested_gameweek_id=gameweek_id)
    await _ensure_locked_gameweeks_processed(db, window["gameweeks"])
    pk_settings = await get_effective_pk_settings(db)

    existing = await db["pk_clubs"].find_one({"user_id": uid})
    can_edit_club = _can_edit_for_next_gw_during_lock(
        window, existing, requested_gameweek_id=gameweek_id
    )
    if not can_edit_club:
        raise HTTPException(
            status_code=409,
            detail=window["reason"] or "Nie można zapisać składu dla wskazanej kolejki PK.",
        )

    clean_name = " ".join(str(name or "").strip().split())
    if len(clean_name) < PK_CLUB_NAME_MIN_LEN or len(clean_name) > PK_CLUB_NAME_MAX_LEN:
        raise HTTPException(
            status_code=400,
            detail=f"Nazwa klubu musi mieć od {PK_CLUB_NAME_MIN_LEN} do {PK_CLUB_NAME_MAX_LEN} znaków.",
        )

    clean_bonus: Optional[str] = str(active_bonus).strip().upper() if active_bonus else None
    if clean_bonus == "":
        clean_bonus = None
    if clean_bonus is not None and clean_bonus not in PK_ALLOWED_BONUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Nieznany bonus. Dozwolone: {', '.join(PK_ALLOWED_BONUSES)}.",
        )

    if await db["pk_athletes_prices"].count_documents({}, limit=1) == 0:
        await seed_pk_prices(db)

    old_8: List[int] = []
    if existing:
        old_8 = [
            fc
            for fc in (normalize_fis_code(x) for x in (list(existing.get("starters") or []) + list(existing.get("bench") or [])))
            if fc is not None
        ]

    requested_8 = [fc for fc in (normalize_fis_code(x) for x in (list(starters) + list(bench))) if fc is not None]
    lookup_codes = list(set(requested_8) | set(old_8))

    price_docs = await db["pk_athletes_prices"].find(
        {"_id": {"$in": lookup_codes}},
        {"_id": 1, "price": 1, "country_code": 1},
    ).to_list(length=len(lookup_codes) + 5)
    price_map = {int(d["_id"]): round_pk_money(float(d.get("price", 0.1))) for d in price_docs}
    country_map = {int(d["_id"]): str(d.get("country_code") or "").strip().upper() for d in price_docs}

    missing_requested = [fc for fc in requested_8 if fc not in price_map]
    if missing_requested:
        start_info = await _detect_active_coc_start_list(db, window["gameweeks"])
        debut_candidates = start_info["codes"] | set(start_info.get("training_codes") or set())
        eligible_missing = [fc for fc in missing_requested if fc in debut_candidates]
        if eligible_missing:
            created_debuts = await ensure_debutant_pk_prices(
                db,
                eligible_missing,
                event_place=start_info.get("event_place"),
                event_date=start_info.get("start_date"),
            )
            for fc, d_doc in created_debuts.items():
                price_map[fc] = round_pk_money(float(d_doc.get("price", 0.1)))
                country_map[fc] = str(d_doc.get("country_code") or "").strip().upper()

    try:
        norm_starters, norm_bench = validate_squad_composition(
            starters,
            bench,
            country_map,
            max_per_country=int(pk_settings["max_per_country"]),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    all_8 = norm_starters + norm_bench
    missing_priced = [fc for fc in all_8 if fc not in price_map]
    if missing_priced:
        raise HTTPException(
            status_code=400,
            detail=f"Wybrani skoczkowie nie są dostępni na rynku Fantasy PK: {missing_priced}.",
        )

    norm_captain = normalize_fis_code(captain_fis_code)
    if norm_captain is not None and norm_captain not in norm_starters:
        raise HTTPException(
            status_code=400,
            detail="Kapitan musi znajdować się w podstawowej 4-ce składu.",
        )
    if clean_bonus == PK_BONUS_CAPTAIN and norm_captain is None:
        raise HTTPException(
            status_code=400,
            detail="Aktywacja bonusu Kapitan wymaga wskazania kapitana z podstawowego składu.",
        )
    if norm_captain is None:
        norm_captain = norm_starters[0]

    now = utc_now()
    pk_settings = await get_effective_pk_settings(db)
    dyn_bonus_limits = dict(pk_settings["bonus_limits"])
    dyn_per_gw = int(pk_settings["free_transfers_per_gw"])
    dyn_max_bank = int(pk_settings["max_banked_transfers"])
    dyn_bank_enabled = bool(pk_settings["bank_enabled"])
    next_gw = window["next_upcoming_gw"]
    target_gw_id = str(next_gw["_id"])

    if existing:
        bonuses_used = {
            key: int((existing.get("bonuses_used") or {}).get(key, 0))
            for key in PK_ALLOWED_BONUSES
        }
        if clean_bonus is not None and bonuses_used[clean_bonus] >= dyn_bonus_limits[clean_bonus]:
            raise HTTPException(
                status_code=400,
                detail=f"Wykorzystano już wszystkie użycia bonusu {clean_bonus} ({bonuses_used[clean_bonus]}/{dyn_bonus_limits[clean_bonus]}).",
            )

        has_played_gw = bool(existing.get("locked_snapshot_by_gw"))
        new_cost = round_pk_money(sum(price_map[fc] for fc in all_8))

        if not has_played_gw:
            if new_cost > PK_BUDGET_START:
                raise HTTPException(
                    status_code=400,
                    detail=f"Koszt składu ({new_cost:.1f} mln) przekracza budżet startowy {PK_BUDGET_START:.1f} mln.",
                )
            bank_balance = round_pk_money(PK_BUDGET_START - new_cost)
            free_transfers = dyn_per_gw
            pending_extra_transfers = 0
            pending_transfer_penalty = 0
            gw_start_map = dict(existing.get("gw_start_squad_by_gw") or {})
            gw_ft_start_map = dict(existing.get("gw_free_transfers_start_by_gw") or {})
        else:
            old_bank = round_pk_money(float(existing.get("bank_balance", 0.0)))
            old_value = round_pk_money(sum(price_map.get(fc, 0.1) for fc in old_8))
            available_funds = round_pk_money(old_bank + old_value)
            if new_cost > available_funds:
                raise HTTPException(
                    status_code=400,
                    detail=f"Koszt nowego składu ({new_cost:.1f} mln) przekracza dostępny budżet ({available_funds:.1f} mln).",
                )
            bank_balance = round_pk_money(available_funds - new_cost)

            gw_start_map = dict(existing.get("gw_start_squad_by_gw") or {})
            gw_ft_start_map = dict(existing.get("gw_free_transfers_start_by_gw") or {})
            if target_gw_id not in gw_start_map:
                gw_start_map[target_gw_id] = list(old_8)
            if target_gw_id not in gw_ft_start_map:
                raw_start_ft = int(existing.get("free_transfers_available", dyn_per_gw))
                gw_ft_start_map[target_gw_id] = (
                    min(dyn_max_bank, max(dyn_per_gw, raw_start_ft)) if dyn_bank_enabled else dyn_per_gw
                )

            allowed_for_gw = (
                min(dyn_max_bank, max(dyn_per_gw, int(gw_ft_start_map[target_gw_id])))
                if dyn_bank_enabled
                else dyn_per_gw
            )
            baseline_8 = [
                fc for fc in (normalize_fis_code(x) for x in gw_start_map[target_gw_id]) if fc is not None
            ]
            transfers_used = len(set(all_8) - set(baseline_8))
            penalty_per_extra = int(pk_settings.get("transfer_penalty_pts", PK_TRANSFER_PENALTY_PTS))
            if clean_bonus == PK_BONUS_WILDCARD:
                pending_extra_transfers = 0
                pending_transfer_penalty = 0
                free_transfers = allowed_for_gw
            else:
                pending_extra_transfers = max(0, transfers_used - allowed_for_gw)
                pending_transfer_penalty = pending_extra_transfers * penalty_per_extra
                free_transfers = max(0, allowed_for_gw - transfers_used)

        update_set: Dict[str, Any] = {
            "name": clean_name,
            "starters": norm_starters,
            "bench": norm_bench,
            "captain_fis_code": norm_captain,
            "active_bonus": clean_bonus,
            "free_transfers_available": free_transfers,
            "pending_extra_transfers": pending_extra_transfers,
            "pending_transfer_penalty": pending_transfer_penalty,
            "bank_balance": bank_balance,
            "gw_start_squad_by_gw": gw_start_map,
            "gw_free_transfers_start_by_gw": gw_ft_start_map,
            "updated_at": now,
        }
        if not has_played_gw:
            update_set["effective_from_gameweek"] = target_gw_id

        await db["pk_clubs"].update_one(
            {"_id": existing["_id"]},
            {"$set": update_set},
        )
    else:
        new_cost = round_pk_money(sum(price_map[fc] for fc in all_8))
        if new_cost > PK_BUDGET_START:
            raise HTTPException(
                status_code=400,
                detail=f"Koszt składu ({new_cost:.1f} mln) przekracza budżet startowy {PK_BUDGET_START:.1f} mln.",
            )
        bank_balance = round_pk_money(PK_BUDGET_START - new_cost)
        doc = {
            "user_id": uid,
            "name": clean_name,
            "starters": norm_starters,
            "bench": norm_bench,
            "captain_fis_code": norm_captain,
            "active_bonus": clean_bonus,
            "bonuses_used": {key: 0 for key in PK_ALLOWED_BONUSES},
            "free_transfers_available": dyn_per_gw,
            "pending_extra_transfers": 0,
            "pending_transfer_penalty": 0,
            "bank_balance": bank_balance,
            "total_points": 0,
            "best_gameweek_points": 0,
            "effective_from_gameweek": target_gw_id,
            "created_at": now,
            "updated_at": now,
            "locked_snapshot_by_gw": {},
            "gw_start_squad_by_gw": {},
            "gw_free_transfers_start_by_gw": {},
        }
        try:
            await db["pk_clubs"].insert_one(doc)
        except DuplicateKeyError:
            raise HTTPException(status_code=409, detail="Twój klub Fantasy PK został już utworzony.")

    clear_cache("short")
    return await get_my_club_details(db, current_user)


async def get_general_standings(
    db,
    *,
    limit: int = 50,
    skip: int = 0,
    current_user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Zwraca klasyfikację generalną Fantasy PK z tie-breakerem:
    suma pkt (desc) -> najwyższy wynik w pojedynczej kolejce (desc) -> wcześniejsza data założenia klubu (asc).
    """
    safe_limit = max(1, min(100, int(limit)))
    safe_skip = max(0, int(skip))
    sort_spec = [("total_points", -1), ("best_gameweek_points", -1), ("created_at", 1)]

    total_clubs = await db["pk_clubs"].count_documents({})
    clubs = await (
        db["pk_clubs"]
        .find(
            {},
            {
                "_id": 1,
                "user_id": 1,
                "name": 1,
                "total_points": 1,
                "best_gameweek_points": 1,
                "created_at": 1,
            },
        )
        .sort(sort_spec)
        .skip(safe_skip)
        .limit(safe_limit)
        .to_list(length=safe_limit)
    )

    from bson import ObjectId

    user_oids = []
    for c in clubs:
        try:
            user_oids.append(ObjectId(str(c["user_id"])))
        except Exception:
            pass
    users = (
        await db["users"].find({"_id": {"$in": user_oids}}, {"_id": 1, "name": 1}).to_list(length=len(user_oids))
        if user_oids
        else []
    )
    user_name_by_id = {str(u["_id"]): str(u.get("name") or "Gracz") for u in users}

    items = []
    for idx, c in enumerate(clubs):
        uid = str(c.get("user_id") or "")
        items.append({
            "rank": safe_skip + idx + 1,
            "club_id": str(c["_id"]),
            "user_id": uid,
            "club_name": str(c.get("name") or ""),
            "owner_name": user_name_by_id.get(uid, "Gracz"),
            "total_points": int(c.get("total_points") or 0),
            "best_gameweek_points": int(c.get("best_gameweek_points") or 0),
            "created_at": _serialize_dt(c.get("created_at")),
        })

    my_standing = None
    if current_user_id:
        my_club = await db["pk_clubs"].find_one({"user_id": str(current_user_id)})
        if my_club:
            my_total = int(my_club.get("total_points") or 0)
            my_best = int(my_club.get("best_gameweek_points") or 0)
            my_created = my_club.get("created_at")
            better_count = await db["pk_clubs"].count_documents({
                "$or": [
                    {"total_points": {"$gt": my_total}},
                    {"total_points": my_total, "best_gameweek_points": {"$gt": my_best}},
                    {
                        "total_points": my_total,
                        "best_gameweek_points": my_best,
                        "created_at": {"$lt": my_created},
                    },
                ]
            })
            my_standing = {
                "rank": int(better_count) + 1,
                "club_id": str(my_club["_id"]),
                "club_name": str(my_club.get("name") or ""),
                "total_points": my_total,
                "best_gameweek_points": my_best,
            }

    return {
        "total_clubs": total_clubs,
        "items": items,
        "my_standing": my_standing,
    }


async def get_club_snapshot(
    db,
    club_id: str,
    *,
    gameweek_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Zwraca zablokowany snapshot składu 4+4, kapitana i użytego bonusu wybranego klubu
    wyłącznie dla kolejki o statusie LOCKED lub SCORED (nigdy nie zwraca niewysłanego draftu
    na nadchodzącą kolejkę przed deadlinem).
    """
    from bson import ObjectId

    clean_club_id = str(club_id or "").strip()
    try:
        oid = ObjectId(clean_club_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Nieprawidłowy identyfikator klubu.")

    club = await db["pk_clubs"].find_one({"_id": oid})
    if not club:
        raise HTTPException(status_code=404, detail="Nie znaleziono klubu Fantasy PK.")

    gameweeks = await get_pk_gameweeks(db)
    await _ensure_locked_gameweeks_processed(db, gameweeks)

    # Odśwież klub po ewentualnym zablokowaniu kolejki powyżej
    club = await db["pk_clubs"].find_one({"_id": oid}) or club
    locked_map = dict(club.get("locked_snapshot_by_gw") or {})

    eligible_gws = [
        g
        for g in gameweeks
        if g.get("status") in (PK_GAMEWEEK_LOCKED, PK_GAMEWEEK_SCORED)
        and (not g.get("historical_skipped") or str(g["_id"]) in locked_map)
    ]
    # Najnowsza zablokowana/rozliczona kolejka pierwsza
    _min_dt = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
    eligible_gws.sort(
        key=lambda g: (
            str(g.get("start_date") or ""),
            parse_utc_datetime(g.get("deadline_utc")) or _min_dt,
        ),
        reverse=True,
    )

    upcoming_gws = [g for g in gameweeks if g.get("status") == PK_GAMEWEEK_UPCOMING]
    _max_dt = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)
    upcoming_gws.sort(
        key=lambda g: (
            str(g.get("start_date") or ""),
            parse_utc_datetime(g.get("deadline_utc")) or _max_dt,
        )
    )
    next_upcoming_gw = upcoming_gws[0] if upcoming_gws else None
    eff_gw_id = str(club.get("effective_from_gameweek") or "").strip()
    starts_from_gw = next((g for g in upcoming_gws if str(g["_id"]) == eff_gw_id), None) or next_upcoming_gw

    owner_name = "Gracz"
    try:
        user_doc = await db["users"].find_one({"_id": ObjectId(str(club.get("user_id") or ""))}, {"name": 1})
        if user_doc and user_doc.get("name"):
            owner_name = str(user_doc["name"])
    except Exception:
        pass

    available_gameweeks = [
        {
            "id": str(g["_id"]),
            "place": str(g.get("place") or ""),
            "country": str(g.get("country") or ""),
            "start_date": str(g.get("start_date") or ""),
            "status": str(g.get("status") or ""),
        }
        for g in eligible_gws
        if str(g["_id"]) in locked_map
    ]

    target_gw: Optional[Dict[str, Any]] = None
    if gameweek_id:
        req_id = str(gameweek_id).strip()
        matched = next((g for g in gameweeks if str(g["_id"]) == req_id), None)
        if not matched:
            raise HTTPException(status_code=404, detail=f"Nie znaleziono kolejki PK: {req_id}")
        if matched.get("status") not in (PK_GAMEWEEK_LOCKED, PK_GAMEWEEK_SCORED):
            raise HTTPException(
                status_code=403,
                detail="Skład rywala będzie dostępny dopiero po deadlinie kolejki.",
            )
        target_gw = matched
    else:
        target_gw = next((g for g in eligible_gws if str(g["_id"]) in locked_map), None)
        if target_gw is None and eligible_gws:
            target_gw = eligible_gws[0]

    base_meta = {
        "club_id": str(club["_id"]),
        "club_name": str(club.get("name") or ""),
        "owner_name": owner_name,
        "total_points": int(club.get("total_points") or 0),
        "best_gameweek_points": int(club.get("best_gameweek_points") or 0),
        "available_gameweeks": available_gameweeks,
        "starts_from_gameweek": _serialize_gw(starts_from_gw) if (not locked_map and starts_from_gw) else None,
    }

    if not target_gw:
        return {
            **base_meta,
            "has_snapshot": False,
            "reason": "no_locked_gameweek",
            "gameweek": None,
            "snapshot": None,
            "score": None,
            "gw_stats": None,
        }

    target_gw_id = str(target_gw["_id"])
    raw_snap = locked_map.get(target_gw_id)
    if not isinstance(raw_snap, dict):
        return {
            **base_meta,
            "has_snapshot": False,
            "reason": "club_joined_after_deadline",
            "gameweek": _serialize_gw(target_gw),
            "snapshot": None,
            "score": None,
            "gw_stats": None,
        }

    starters = [fc for fc in (normalize_fis_code(x) for x in (raw_snap.get("starters") or [])) if fc is not None]
    bench = [fc for fc in (normalize_fis_code(x) for x in (raw_snap.get("bench") or [])) if fc is not None]
    all_8 = starters + bench

    gw_session_ids = [str(s) for s in (target_gw.get("session_ids") or []) if s]
    price_docs, gw_sessions, gw_ledger_docs = await asyncio.gather(
        db["pk_athletes_prices"]
        .find({"_id": {"$in": all_8}}, {"_id": 1, "full_name": 1, "country_code": 1, "price": 1})
        .to_list(length=16)
        if all_8
        else asyncio.sleep(0, result=[]),
        db["sessions"]
        .find(
            {"_id": {"$in": gw_session_ids}},
            {"_id": 1, "is_cancelled": 1, "results_status": 1, "results_data": 1},
        )
        .to_list(length=20)
        if gw_session_ids
        else asyncio.sleep(0, result=[]),
        db["pk_score_ledger"]
        .find({"gameweek_id": target_gw_id}, {"_id": 0, "final_pts": 1})
        .to_list(length=5000),
    )
    price_by_fc = {int(d["_id"]): d for d in price_docs}
    points_by_fis = compute_gameweek_points_by_fis(gw_sessions)

    gw_scores = [int(d.get("final_pts") or 0) for d in gw_ledger_docs]
    gw_stats = {
        "clubs_count": len(gw_scores),
        "avg_pts": round(sum(gw_scores) / len(gw_scores), 1) if gw_scores else None,
        "max_pts": max(gw_scores) if gw_scores else None,
    }

    def _serialize_snap_athlete(fc: int) -> Dict[str, Any]:
        doc = price_by_fc.get(fc) or {}
        return {
            "fis_code": fc,
            "full_name": str(doc.get("full_name") or f"Athlete {fc}"),
            "country_code": str(doc.get("country_code") or ""),
            "price": round_pk_money(float(doc.get("price", 0.1))),
            "gw_points": int(points_by_fis.get(fc, 0)),
        }

    ledger_doc = await db["pk_score_ledger"].find_one(
        {"club_id": str(club["_id"]), "gameweek_id": target_gw_id},
        {"_id": 0},
    )
    snap_penalty = (
        0
        if raw_snap.get("active_bonus") == PK_BONUS_WILDCARD
        else max(0, int(raw_snap.get("transfer_penalty") or 0))
    )
    snap_extra = (
        0
        if raw_snap.get("active_bonus") == PK_BONUS_WILDCARD
        else max(0, int(raw_snap.get("extra_transfers") or 0))
    )
    score_summary = None
    if ledger_doc:
        ledger_penalty = int(ledger_doc.get("transfer_penalty") or snap_penalty)
        ledger_extra = int(ledger_doc.get("extra_transfers") or snap_extra)
        final_pts_val = int(ledger_doc.get("final_pts") or 0)
        gross_pts_val = (
            int(ledger_doc["gross_pts"])
            if ledger_doc.get("gross_pts") is not None
            else final_pts_val + ledger_penalty
        )
        score_summary = {
            "raw_starters_pts": int(ledger_doc.get("raw_starters_pts") or 0),
            "auto_subs": list(ledger_doc.get("auto_subs") or []),
            "captain_bonus_pts": int(ledger_doc.get("captain_bonus_pts") or 0),
            "bench_pts_counted": int(ledger_doc.get("bench_pts_counted") or 0),
            "gross_pts": gross_pts_val,
            "transfer_penalty": ledger_penalty,
            "extra_transfers": ledger_extra,
            "bonus_applied": ledger_doc.get("bonus_applied"),
            "final_pts": final_pts_val,
            "scored_at": _serialize_dt(ledger_doc.get("scored_at")),
        }

    return {
        **base_meta,
        "has_snapshot": True,
        "reason": None,
        "gameweek": _serialize_gw(target_gw),
        "snapshot": {
            "starters": [_serialize_snap_athlete(fc) for fc in starters],
            "bench": [_serialize_snap_athlete(fc) for fc in bench],
            "captain_fis_code": normalize_fis_code(raw_snap.get("captain_fis_code")),
            "active_bonus": raw_snap.get("active_bonus"),
            "transfer_penalty": snap_penalty,
            "extra_transfers": snap_extra,
            "locked_at": _serialize_dt(raw_snap.get("locked_at")),
        },
        "score": score_summary,
        "gw_stats": gw_stats,
    }
