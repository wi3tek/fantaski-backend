import datetime
import logging
import re
from typing import Any, Dict, List, Optional

from pymongo import UpdateOne

from app.config import settings
from app.services.fantasy_pk.constants import (
    PK_CATEGORY_CODE,
    PK_GAMEWEEK_LOCKED,
    PK_GAMEWEEK_SCORED,
    PK_GAMEWEEK_UPCOMING,
    utc_now,
)
from app.services.scrapers.event_scraper import WARSAW_TZ
from app.services.scrapers.schedule_window import (
    TRAINING_SESSION_ID_SUFFIX_REGEX,
    parse_session_start_dt,
    parse_utc_datetime,
)
from app.services.season_utils import get_current_fis_season_code

logger = logging.getLogger(__name__)
_TRAINING_SUFFIX_RE = re.compile(TRAINING_SESSION_ID_SUFFIX_REGEX, re.IGNORECASE)


def _season_variants(season: str) -> List[Any]:
    vals: List[Any] = [str(season)]
    if str(season).isdigit():
        vals.append(int(str(season)))
    return vals


def _is_individual_session(sess: Dict[str, Any]) -> bool:
    if str(sess.get("type") or "").strip().upper() == "TEAM":
        return False
    title = str(sess.get("title") or "").strip().lower()
    if title.startswith("team") or title.startswith("super team"):
        return False
    return True


def _session_deadline_utc(sess: Dict[str, Any]) -> Optional[datetime.datetime]:
    start_pl = parse_session_start_dt(sess)
    if start_pl is None:
        return None
    return start_pl.astimezone(datetime.timezone.utc)


def _is_session_finished_for_scoring(sess: Dict[str, Any]) -> bool:
    res = (sess.get("results_data") or {}).get("results")
    has_results = isinstance(res, list) and len(res) > 0
    if not has_results:
        return False
    raw_status = str(sess.get("results_status") or "").strip().upper()
    if raw_status == "PROVISIONAL":
        return False
    return True


def _get_pk_season_start_utc(
    season_start_utc: Optional[datetime.datetime] = None,
) -> Optional[datetime.datetime]:
    if season_start_utc is not None:
        return parse_utc_datetime(season_start_utc)
    raw = str(getattr(settings, "PK_SEASON_START_UTC", "") or "").strip()
    if not raw:
        return None
    return parse_utc_datetime(raw)


async def sync_pk_gameweeks_from_sessions(
    db,
    season: Optional[str] = None,
    season_start_utc: Optional[datetime.datetime] = None,
) -> List[Dict[str, Any]]:
    """
    Synchronizuje kolekcję `pk_gameweeks` na podstawie sesji `COC` z kolekcji `sessions`.
    Każdy weekend PK (grupowany po `event_id`) tworzy jedną kolejkę z `deadline_utc`
    równym startowi pierwszej serii QUA/COMPETITION danego weekendu.
    """
    if db is None:
        return []

    cur_season = str(season or get_current_fis_season_code()).strip()
    sessions = await (
        db["sessions"]
        .find(
            {
                "season": {"$in": _season_variants(cur_season)},
                "category_code": PK_CATEGORY_CODE,
                "session_type": {"$in": ["QUA", "COMPETITION"]},
                "gender": {"$ne": "W"},
                "is_cancelled": {"$ne": True},
                "results_data.is_cancelled": {"$ne": True},
                "_id": {"$not": {"$regex": TRAINING_SESSION_ID_SUFFIX_REGEX, "$options": "i"}},
            },
            {
                "_id": 1,
                "event_id": 1,
                "event_place": 1,
                "event_country": 1,
                "season": 1,
                "date": 1,
                "time": 1,
                "session_type": 1,
                "type": 1,
                "title": 1,
                "results_status": 1,
                "results_data.results": 1,
            },
        )
        .sort([("date", 1), ("time", 1), ("_id", 1)])
        .to_list(length=500)
    )

    grouped: Dict[str, Dict[str, Any]] = {}
    qua_by_event_date: Dict[tuple[str, str], List[datetime.datetime]] = {}
    qua_by_event: Dict[str, List[datetime.datetime]] = {}

    for sess in sessions:
        sid = str(sess.get("_id") or "")
        if not sid or _TRAINING_SUFFIX_RE.search(sid):
            continue
        if not _is_individual_session(sess):
            continue
        stype = str(sess.get("session_type") or "").strip().upper()
        event_id = str(sess.get("event_id") or "").strip()
        if not event_id:
            place = str(sess.get("event_place") or "UNKNOWN").strip().lower()
            date_str = str(sess.get("date") or "")[:7]
            event_id = f"{place}_{date_str}"
        date_key = str(sess.get("date") or "")[:10]
        dl = _session_deadline_utc(sess)
        if stype == "QUA":
            if dl is not None:
                qua_by_event_date.setdefault((event_id, date_key), []).append(dl)
                qua_by_event.setdefault(event_id, []).append(dl)
            continue
        if stype == "COMPETITION":
            grouped[sid] = {"comp": sess, "event_id": event_id, "date_key": date_key}

    if not grouped:
        return []

    from app.services.fantasy_pk.settings_service import get_effective_pk_settings

    pk_settings = await get_effective_pk_settings(db)
    deadline_basis = str(pk_settings.get("deadline_basis") or "COMPETITION").strip().upper()
    offset_minutes = int(pk_settings.get("deadline_offset_minutes") or 0)

    existing_gws = await db["pk_gameweeks"].find({"season": cur_season}).to_list(length=300)
    existing_by_id = {str(g["_id"]): g for g in existing_gws}
    now = utc_now()
    cutoff_utc = _get_pk_season_start_utc(season_start_utc)
    earliest_club = await db["pk_clubs"].find_one(
        {"created_at": {"$exists": True, "$ne": None}},
        {"created_at": 1},
        sort=[("created_at", 1)],
    )
    earliest_club_created_at = (
        parse_utc_datetime(earliest_club.get("created_at")) if earliest_club else None
    )

    # Sortuj konkursy chronologicznie po czasie startu, aby poprawnie przypisywać QUA z dnia poprzedniego w ramach eventu
    sorted_grouped = sorted(
        grouped.items(),
        key=lambda item: (
            _session_deadline_utc(item[1]["comp"]) or datetime.datetime.max.replace(tzinfo=datetime.timezone.utc),
            item[0],
        ),
    )

    ops: List[UpdateOne] = []
    valid_gw_ids: set[str] = set()
    prev_comp_dl_by_event: Dict[str, datetime.datetime] = {}
    for comp_sid, meta in sorted_grouped:
        comp_sess = meta["comp"]
        event_id = meta["event_id"]
        date_key = meta["date_key"]

        # 1 konkurs indywidualny = 1 kolejka PK
        gw_id = f"{cur_season}_{comp_sid}"
        valid_gw_ids.add(gw_id)

        comp_dl = _session_deadline_utc(comp_sess)
        if comp_dl is None:
            continue

        if deadline_basis == "QUA":
            same_day_quas = [dt for dt in qua_by_event_date.get((event_id, date_key), []) if dt <= comp_dl]
            if same_day_quas:
                base_dl = min(same_day_quas)
                deadline_source = "QUA"
            else:
                prev_dl = prev_comp_dl_by_event.get(event_id)
                event_quas = [
                    dt
                    for dt in qua_by_event.get(event_id, [])
                    if dt <= comp_dl and (prev_dl is None or dt > prev_dl)
                ]
                if event_quas:
                    base_dl = min(event_quas)
                    deadline_source = "QUA"
                else:
                    base_dl = comp_dl
                    deadline_source = "COMPETITION_FALLBACK"
        else:
            base_dl = comp_dl
            deadline_source = "COMPETITION"

        prev_comp_dl_by_event[event_id] = comp_dl
        deadline_utc = base_dl - datetime.timedelta(minutes=offset_minutes)

        start_date = date_key or deadline_utc.date().isoformat()
        place = str(comp_sess.get("event_place") or "UNKNOWN").strip()
        country = str(comp_sess.get("event_country") or "").strip()
        comp_ids = [comp_sid]

        existing = existing_by_id.get(gw_id)
        existing_status = str(existing.get("status") or "").upper() if existing else ""
        processed_at = existing.get("processed_at") if existing else None

        all_comp_finished = _is_session_finished_for_scoring(comp_sess)
        has_eligible_clubs = (
            earliest_club_created_at is not None and earliest_club_created_at <= deadline_utc
        )
        is_before_season_start = cutoff_utc is not None and deadline_utc < cutoff_utc
        historical_skipped = bool(existing.get("historical_skipped")) if existing else False

        if existing_status == PK_GAMEWEEK_SCORED and set(comp_ids) <= set(existing.get("session_ids") or []):
            status = PK_GAMEWEEK_SCORED
        elif now >= deadline_utc and not has_eligible_clubs and (all_comp_finished or is_before_season_start):
            # Historyczny konkurs sprzed startu modułu (brak uprawnionych klubów) — nie blokuje okna gry.
            status = PK_GAMEWEEK_SCORED
            historical_skipped = True
            processed_at = processed_at or now
        elif now >= deadline_utc:
            status = PK_GAMEWEEK_LOCKED
        else:
            status = PK_GAMEWEEK_UPCOMING

        ops.append(
            UpdateOne(
                {"_id": gw_id},
                {
                    "$set": {
                        "season": cur_season,
                        "event_id": event_id,
                        "place": place,
                        "country": country,
                        "start_date": start_date,
                        "deadline_utc": deadline_utc,
                        "deadline_basis_applied": deadline_source,
                        "deadline_offset_minutes": offset_minutes,
                        "status": status,
                        "session_ids": comp_ids,
                        "competition_mode": "per_competition",
                        "all_competitions_finished": all_comp_finished,
                        "historical_skipped": historical_skipped,
                        "processed_at": processed_at,
                    }
                },
                upsert=True,
            )
        )

    if ops:
        await db["pk_gameweeks"].bulk_write(ops, ordered=False)

    # Usuń wyłącznie przestarzałe weekendowe rekordy bez trybu per_competition, jeśli nie mają wpisów w ledgerze
    obsolete_ids = [
        str(g["_id"])
        for g in existing_gws
        if str(g["_id"]) not in valid_gw_ids and g.get("competition_mode") != "per_competition"
    ]
    if obsolete_ids:
        used_in_ledger = set(
            await db["pk_score_ledger"].distinct("gameweek_id", {"gameweek_id": {"$in": obsolete_ids}})
        )
        safe_delete_ids = [gid for gid in obsolete_ids if gid not in used_in_ledger]
        if safe_delete_ids:
            await db["pk_gameweeks"].delete_many({"_id": {"$in": safe_delete_ids}})

    return await db["pk_gameweeks"].find(
        {"season": cur_season, "competition_mode": "per_competition"}
    ).sort([("start_date", 1), ("deadline_utc", 1)]).to_list(length=300)


async def ensure_coc_calendar_seeded_if_empty(db, season: Optional[str] = None) -> None:
    """
    Upewnia się, że w bazie znajduje się aktualny/zimowy kalendarz COC dla bieżącego sezonu.
    Nie zatrzymuje się na samych starych letnich sesjach — jeśli brak jakiegokolwiek przyszłego
    konkursu COC (date >= dziś), pobiera brakujące weekendy z kalendarza FIS (z cooldownem 30 min).
    """
    if db is None:
        return
    cur_season = str(season or get_current_fis_season_code()).strip()
    today_iso = datetime.datetime.now(WARSAW_TZ).date().isoformat()
    upcoming_cnt = await db["sessions"].count_documents(
        {
            "season": {"$in": _season_variants(cur_season)},
            "category_code": PK_CATEGORY_CODE,
            "session_type": "COMPETITION",
            "gender": {"$ne": "W"},
            "is_cancelled": {"$ne": True},
            "date": {"$gte": today_iso},
        },
        limit=1,
    )
    if upcoming_cnt > 0:
        return

    marker_id = f"pk_coc_calendar_bootstrap_{cur_season}"
    marker = await db["system_events"].find_one({"_id": marker_id}, {"last_attempt_at": 1})
    if marker:
        last_try = parse_utc_datetime(marker.get("last_attempt_at"))
        if last_try is not None and (utc_now() - last_try) < datetime.timedelta(minutes=30):
            return

    await db["system_events"].update_one(
        {"_id": marker_id},
        {"$set": {"last_attempt_at": utc_now()}},
        upsert=True,
    )
    try:
        from app.services.scrapers.session_auto_refresher import sync_season_calendar_metadata

        await sync_season_calendar_metadata(db, season=cur_season, categories=[PK_CATEGORY_CODE])
    except Exception as exc:
        logger.warning(f"[Fantasy PK] Nie udało się pobrać początkowego kalendarza COC: {exc}")


async def get_pk_gameweeks(db, season: Optional[str] = None) -> List[Dict[str, Any]]:
    """Zwraca listę kolejek Fantasy PK posortowaną chronologicznie."""
    cur_season = str(season or get_current_fis_season_code()).strip()
    await ensure_coc_calendar_seeded_if_empty(db, season=cur_season)
    gws = await sync_pk_gameweeks_from_sessions(db, season=cur_season)
    if not gws:
        gws = (
            await db["pk_gameweeks"]
            .find({"season": cur_season})
            .sort([("start_date", 1), ("deadline_utc", 1)])
            .to_list(length=200)
        )
    return gws


async def get_editing_window_state(
    db,
    season: Optional[str] = None,
    requested_gameweek_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Określa aktualne okno edycji składu/transferów/bonusów:
    - Jeśli wskazano `requested_gameweek_id` i minął jego `deadline_utc` (lub status != UPCOMING) -> `is_locked = True` (HTTP 409).
    - Jeśli trwa obecnie kolejka w stanie `LOCKED` (po deadlinie, przed rozliczeniem weekendu) -> `is_locked = True` (HTTP 409).
    - Jeśli brak już kolejek `UPCOMING` w sezonie -> `is_locked = True` (HTTP 409).
    """
    gws = await get_pk_gameweeks(db, season=season)
    now = utc_now()

    if requested_gameweek_id:
        target = next((g for g in gws if str(g["_id"]) == str(requested_gameweek_id).strip()), None)
        if target is None:
            return {
                "found": False,
                "is_locked": True,
                "reason": "Nie znaleziono wskazanej kolejki PK.",
                "target_gw": None,
                "next_upcoming_gw": None,
                "active_locked_gw": None,
                "gameweeks": gws,
            }
        dl = parse_utc_datetime(target.get("deadline_utc"))
        if target.get("status") != PK_GAMEWEEK_UPCOMING or (dl is not None and now >= dl):
            return {
                "found": True,
                "is_locked": True,
                "reason": "Minął deadline dla wybranej kolejki PK.",
                "target_gw": target,
                "next_upcoming_gw": None,
                "active_locked_gw": target,
                "gameweeks": gws,
            }

    locked_gws = [g for g in gws if g.get("status") == PK_GAMEWEEK_LOCKED]
    upcoming_gws = [
        g
        for g in gws
        if g.get("status") == PK_GAMEWEEK_UPCOMING
        and (parse_utc_datetime(g.get("deadline_utc")) or now) > now
    ]
    active_locked_gw = locked_gws[-1] if locked_gws else None
    next_upcoming_gw = upcoming_gws[0] if upcoming_gws else None

    if active_locked_gw is not None:
        if active_locked_gw.get("all_competitions_finished"):
            lock_reason = (
                f"Konkurs {active_locked_gw.get('place')} ({active_locked_gw.get('start_date')}) jest zakończony — "
                "trwa rozliczanie punktów i przeliczanie cen PK. Transfery odblokują się po aktualizacji cen."
            )
        else:
            lock_reason = (
                f"Trwa kolejka {active_locked_gw.get('place')} ({active_locked_gw.get('start_date')}) — "
                "transfery dla obecnych klubów są zablokowane do rozliczenia konkursu i przeliczenia cen PK."
            )
        return {
            "found": True,
            "is_locked": True,
            "reason": lock_reason,
            "target_gw": active_locked_gw,
            "next_upcoming_gw": next_upcoming_gw,
            "active_locked_gw": active_locked_gw,
            "gameweeks": gws,
        }

    if next_upcoming_gw is None:
        return {
            "found": True,
            "is_locked": True,
            "reason": "Brak nadchodzących kolejek PK w bieżącym sezonie — okno transferowe jest zamknięte.",
            "target_gw": None,
            "next_upcoming_gw": None,
            "active_locked_gw": None,
            "gameweeks": gws,
        }

    return {
        "found": True,
        "is_locked": False,
        "reason": "",
        "target_gw": next_upcoming_gw,
        "next_upcoming_gw": next_upcoming_gw,
        "active_locked_gw": None,
        "gameweeks": gws,
    }
