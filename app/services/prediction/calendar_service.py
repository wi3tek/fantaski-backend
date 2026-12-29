# app/services/prediction/calendar_service.py
import asyncio
import datetime
import logging
import re
import time
from typing import Any, Dict, Optional

from app.infrastructure.cache import register_cache_clear_hook
from app.services.competition_metadata import (
    detect_tournament_info,
    is_generic_tour_place,
    is_missing_event_country,
    resolve_hill_from_db,
)
from app.services.hill_service import normalize_hill_type, normalize_place_name
from app.services.scrapers.event_scraper import fetch_event_details
from app.services.scrapers.schedule_window import WARSAW_TZ, parse_session_start_dt
from app.services.scrapers.scraper import fetch_fis_calendar

logger = logging.getLogger(__name__)

# Pamięć podręczna RAM na wynik najbliższych zawodów (TTL: 15 minut)
_NEXT_COMPETITION_CACHE: Dict[str, Any] = {}
_CACHE_TIMESTAMP: float = 0.0
_CACHE_TTL_SECONDS: float = 900.0  # 15 minut


def _clear_next_competition_cache_hook(cache_tier: Optional[str] = None) -> None:
    global _CACHE_TIMESTAMP
    if cache_tier is None or cache_tier in {"short", "medium"}:
        _NEXT_COMPETITION_CACHE.clear()
        _CACHE_TIMESTAMP = 0.0


register_cache_clear_hook(_clear_next_competition_cache_hook)


def parse_date_range_end(date_str: str, default_year: int) -> datetime.date:
    """
    Parsuje napis daty FIS np. '27-29 Nov 2026', '20-22 Nov' lub '31 Dec-01 Jan 2027'.
    Zwraca końcową datę weekendu jako datetime.date.
    """
    months = {
        'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6,
        'JUL': 7, 'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
    }
    date_str_clean = date_str.strip().upper()

    # Format przełomu roku: "29 DEC-01 JAN 2027" lub "31 DEC - 01 JAN 2027"
    m_cross = re.search(r'\d{1,2}\s+[A-Z]{3}\s*-\s*(\d{1,2})\s+([A-Z]{3})\s+(\d{4})', date_str_clean)
    if m_cross:
        day = int(m_cross.group(1))
        mon = months.get(m_cross.group(2), 1)
        yr = int(m_cross.group(3))
        return datetime.date(yr, mon, day)

    # Format: "27-29 NOV 2026"
    m1 = re.search(r'\d{1,2}\s*-\s*(\d{1,2})\s+([A-Z]{3})\s+(\d{4})', date_str_clean)
    if m1:
        day = int(m1.group(1))
        mon = months.get(m1.group(2), 11)
        yr = int(m1.group(3))
        return datetime.date(yr, mon, day)

    # Format: "20-22 NOV"
    m2 = re.search(r'\d{1,2}\s*-\s*(\d{1,2})\s+([A-Z]{3})', date_str_clean)
    if m2:
        day = int(m2.group(1))
        mon = months.get(m2.group(2), 11)
        return datetime.date(default_year, mon, day)

    # Format: "28 NOV 2026"
    m3 = re.search(r'(\d{1,2})\s+([A-Z]{3})\s+(\d{4})', date_str_clean)
    if m3:
        day = int(m3.group(1))
        mon = months.get(m3.group(2), 11)
        yr = int(m3.group(3))
        return datetime.date(yr, mon, day)

    # Format: "28 NOV"
    m4 = re.search(r'(\d{1,2})\s+([A-Z]{3})', date_str_clean)
    if m4:
        day = int(m4.group(1))
        mon = months.get(m4.group(2), 11)
        return datetime.date(default_year, mon, day)

    return datetime.date(default_year, 12, 31)


def parse_date_range_start(date_str: str, default_year: int) -> datetime.date:
    """
    Parsuje napis daty FIS np. '27-29 Nov 2026', '20-22 Nov' lub '31 Dec-01 Jan 2027'.
    Zwraca początkową datę weekendu jako datetime.date.
    """
    months = {
        'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6,
        'JUL': 7, 'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
    }
    date_str_clean = date_str.strip().upper()

    # Format przełomu roku: "29 DEC-01 JAN 2027"
    m_cross = re.search(r'(\d{1,2})\s+([A-Z]{3})\s*-\s*\d{1,2}\s+([A-Z]{3})\s+(\d{4})', date_str_clean)
    if m_cross:
        day = int(m_cross.group(1))
        mon_s = months.get(m_cross.group(2), 12)
        mon_e = months.get(m_cross.group(3), 1)
        yr_e = int(m_cross.group(4))
        yr_s = yr_e - 1 if mon_s > mon_e else yr_e
        return datetime.date(yr_s, mon_s, day)

    # Format: "27-29 NOV 2026"
    m1 = re.search(r'(\d{1,2})\s*-\s*\d{1,2}\s+([A-Z]{3})\s+(\d{4})', date_str_clean)
    if m1:
        day = int(m1.group(1))
        mon = months.get(m1.group(2), 11)
        yr = int(m1.group(3))
        return datetime.date(yr, mon, day)

    # Format: "20-22 NOV"
    m2 = re.search(r'(\d{1,2})\s*-\s*\d{1,2}\s+([A-Z]{3})', date_str_clean)
    if m2:
        day = int(m2.group(1))
        mon = months.get(m2.group(2), 11)
        return datetime.date(default_year, mon, day)

    # Format: "28 NOV 2026"
    m3 = re.search(r'(\d{1,2})\s+([A-Z]{3})\s+(\d{4})', date_str_clean)
    if m3:
        day = int(m3.group(1))
        mon = months.get(m3.group(2), 11)
        yr = int(m3.group(3))
        return datetime.date(yr, mon, day)

    # Format: "28 NOV"
    m4 = re.search(r'(\d{1,2})\s+([A-Z]{3})', date_str_clean)
    if m4:
        day = int(m4.group(1))
        mon = months.get(m4.group(2), 11)
        return datetime.date(default_year, mon, day)

    return datetime.date(default_year, 11, 1)


def _is_db_session_done(doc: Dict[str, Any], now_pl: datetime.datetime) -> bool:
    if doc.get("is_cancelled") is True or (doc.get("results_data") or {}).get("is_cancelled") is True:
        return True
    if doc.get("live_finished_at"):
        return True
    if str(doc.get("results_status") or "").strip().upper() == "OFFICIAL":
        return True
    if (doc.get("results_data") or {}).get("results"):
        return True
    start_dt = parse_session_start_dt(doc)
    if start_dt is not None and (start_dt + datetime.timedelta(hours=3)) <= now_pl:
        return True
    return False


async def get_next_upcoming_competition(
    db,
    target_category: str = "WC",
    gender: str = "M",
    force_refresh: bool = False
) -> Dict[str, Any]:
    """
    Identyfikuje najbliższe nadchodzące zawody w kalendarzu FIS (np. Oberstdorf, Ruka, Wisła).
    1. Sprawdza czy w bazie sessions istnieją niezakończone zaplanowane sesje na przyszłość.
    2. Jeśli nie, pobiera oficjalny kalendarz FIS z aktualnego sezonu (eventselection='actual'),
       pomijając zbiorcze nagłówki typu 'FIS Four Hills Tournament'.
    3. Dopasowuje skocznię z bazy hills (dokładny HS) oraz rozpoznaje turniej (np. TCS 2027).
    """
    global _NEXT_COMPETITION_CACHE, _CACHE_TIMESTAMP

    cache_key = f"{target_category}_{gender}"
    now_ts = time.time()

    if not force_refresh and (now_ts - _CACHE_TIMESTAMP < _CACHE_TTL_SECONDS) and cache_key in _NEXT_COMPETITION_CACHE:
        return _NEXT_COMPETITION_CACHE[cache_key]

    now_pl = datetime.datetime.now(WARSAW_TZ)
    today_pl = now_pl.date()
    today_str = today_pl.isoformat()
    min_date_str = (today_pl - datetime.timedelta(days=1)).isoformat()

    # --- KROK 1: Sprawdzenie sesji w bazie MongoDB ---
    target_cat = (target_category or "WC").upper().strip()
    if db is not None:
        try:
            future_query: Dict[str, Any] = {
                "date": {"$gte": min_date_str},
                "session_type": {"$in": ["COMPETITION", "QUA", "QUALIFICATION"]},
                "category_code": target_cat,
                "is_cancelled": {"$ne": True},
            }
            candidates = await (
                db["sessions"]
                .find(
                    future_query,
                    {
                        "_id": 1,
                        "event_id": 1,
                        "event_place": 1,
                        "event_country": 1,
                        "category_code": 1,
                        "session_type": 1,
                        "type": 1,
                        "title": 1,
                        "date": 1,
                        "time": 1,
                        "hillSize": 1,
                        "hillType": 1,
                        "season": 1,
                        "gender": 1,
                        "is_cancelled": 1,
                        "live_finished_at": 1,
                        "results_status": 1,
                        "results_data.is_cancelled": 1,
                        "results_data.results": {"$slice": 1},
                    },
                )
                .sort([("date", 1), ("time", 1)])
                .to_list(length=50)
            )

            upcoming_candidates = []
            for doc in candidates:
                if _is_db_session_done(doc, now_pl):
                    continue
                doc_gender = str(doc.get("gender") or "").strip().upper()
                if gender and doc_gender and doc_gender != gender.upper():
                    continue
                if is_generic_tour_place(doc.get("event_place")) or is_missing_event_country(doc.get("event_country")):
                    continue
                start_dt = parse_session_start_dt(doc)
                if start_dt is None:
                    continue
                upcoming_candidates.append((start_dt, doc))

            if upcoming_candidates:
                upcoming_candidates.sort(key=lambda item: item[0])
                comp_candidates = [
                    (dt, d)
                    for dt, d in upcoming_candidates
                    if str(d.get("session_type") or "").upper() == "COMPETITION"
                ]
                chosen_dt, future_session = (comp_candidates[0] if comp_candidates else upcoming_candidates[0])

                raw_place = future_session.get("event_place")
                raw_country = str(future_session.get("event_country") or "").strip().upper()
                place_name = normalize_place_name(raw_place, raw_country)
                raw_hs = int(future_session["hillSize"]) if future_session.get("hillSize") else None
                raw_type = future_session.get("hillType") or None
                title_raw = str(future_session.get("title") or "").strip()

                hill = await resolve_hill_from_db(
                    db,
                    place_name,
                    preferred_size=raw_hs,
                    preferred_type=raw_type,
                    title=title_raw,
                )
                resolved_size = int(hill["size"]) if (hill and hill.get("size")) else (raw_hs or 130)
                resolved_type = normalize_hill_type(
                    hill.get("type") if hill else raw_type,
                    resolved_size,
                )
                country_code = raw_country
                if is_missing_event_country(country_code) and hill and hill.get("country_code"):
                    country_code = str(hill["country_code"]).strip().upper()

                sess_date = str(future_session.get("date") or "")[:10]
                sess_time = str(future_session.get("time") or "").strip() or "16:00"
                sess_season = str(future_session.get("season") or "").strip()
                t_tag, t_season = detect_tournament_info(place_name, sess_date, target_cat, sess_season)

                # Dopasuj kwalifikacje (QUA) powiązane z tym konkursem w bazie
                qual_info = None
                if str(future_session.get("session_type") or "").upper() == "COMPETITION":
                    ev_id = str(future_session.get("event_id") or "").strip()
                    qua_q: Dict[str, Any] = {
                        "session_type": {"$in": ["QUA", "QUALIFICATION"]},
                        "category_code": target_cat,
                        "is_cancelled": {"$ne": True},
                    }
                    if ev_id:
                        qua_q["event_id"] = ev_id
                    elif sess_date:
                        d_comp = datetime.date.fromisoformat(sess_date)
                        qua_q["event_place"] = {"$regex": f"^{re.escape(place_name)}$", "$options": "i"}
                        qua_q["date"] = {
                            "$gte": (d_comp - datetime.timedelta(days=2)).isoformat(),
                            "$lte": sess_date,
                        }
                    qua_doc = await db["sessions"].find_one(
                        qua_q,
                        {"date": 1, "time": 1, "title": 1},
                        sort=[("date", 1), ("time", 1)],
                    )
                    if qua_doc and qua_doc.get("date"):
                        qual_info = {
                            "date": str(qua_doc.get("date"))[:10],
                            "time": str(qua_doc.get("time") or "").strip() or None,
                            "title": qua_doc.get("title") or None,
                        }

                sess_type_norm = str(future_session.get("session_type") or "COMPETITION").upper()
                if sess_type_norm == "QUALIFICATION":
                    sess_type_norm = "QUA"
                comp_mode = str(future_session.get("type") or "").strip().upper()
                if not comp_mode:
                    comp_mode = "TEAM" if "team" in title_raw.lower() else "IND"

                res = {
                    "found": True,
                    "source": "database",
                    "place": place_name,
                    "country": country_code,
                    "country_code": country_code,
                    "hill_id": hill["_id"] if hill else f"{place_name.upper()}_HS{resolved_size}",
                    "hill_size": resolved_size,
                    "hill_type": resolved_type,
                    "date": sess_date,
                    "time": sess_time,
                    "competition_type": future_session.get("category_code") or target_cat,
                    "session_type": sess_type_norm,
                    "type": comp_mode,
                    "season": sess_season or t_season,
                    "tournament_tag": t_tag,
                    "tournament_season": t_season,
                    "event_id": str(future_session.get("event_id") or "") or None,
                    "event_name": f"{place_name} ({country_code})" if country_code else place_name,
                    "session_title": title_raw or "Konkurs Indywidualny",
                    "qualification": qual_info,
                }
                _NEXT_COMPETITION_CACHE[cache_key] = res
                _CACHE_TIMESTAMP = now_ts
                return res
        except Exception as e:
            logger.warning(f"Błąd podczas szukania przyszłych sesji w bazie: {e}")

    # --- KROK 2: Sprawdzenie kalendarza FIS ---
    year = today_pl.year
    season = str(year + 1 if today_pl.month >= 10 else year)

    try:
        cal = await asyncio.to_thread(
            fetch_fis_calendar,
            seasoncode=season,
            categorycode=target_category,
            gendercode=gender,
            seasonmonth="",
            eventselection="actual"
        )

        filtered_cal = [
            ev
            for ev in (cal or [])
            if not is_generic_tour_place(ev.get("place")) and not is_missing_event_country(ev.get("country"))
        ]

        upcoming_event = None
        for ev in filtered_cal:
            d_str = ev.get("date", "")
            end_date = parse_date_range_end(d_str, year)
            if end_date >= today_pl:
                upcoming_event = ev
                break

        if not upcoming_event:
            upcoming_event = filtered_cal[0] if filtered_cal else None

        if not upcoming_event:
            return {"found": False, "message": "Brak nadchodzących zawodów w kalendarzu FIS"}

        event_id = upcoming_event.get("id")
        races = await asyncio.to_thread(
            fetch_event_details,
            sectorcode="JP",
            eventid=event_id,
            seasoncode=season,
            categorycode=target_category,
            filter_gender=gender
        )

        comp_race = None
        qua_race = None
        for r in races:
            if r.get("session_type") == "COMPETITION" and not comp_race:
                comp_race = r
            elif r.get("session_type") == "QUA" and not qua_race:
                qua_race = r

        target_race = comp_race or qua_race or (races[0] if races else {})
        raw_country = str(upcoming_event.get("country") or "").strip().upper()
        place_name = normalize_place_name(upcoming_event.get("place"), raw_country)
        target_title = str(target_race.get("title") or "").strip()

        hill = await resolve_hill_from_db(db, place_name, title=target_title)
        default_size = 142 if "ruka" in place_name.lower() else (hill.get("size", 130) if hill else 130)
        resolved_size = int(hill.get("size", default_size)) if hill else int(default_size)
        default_type = normalize_hill_type(hill.get("type") if hill else None, resolved_size)
        country_code = raw_country
        if is_missing_event_country(country_code) and hill and hill.get("country_code"):
            country_code = str(hill["country_code"]).strip().upper()

        race_date = str(target_race.get("date") or today_str)[:10]
        race_time = str(target_race.get("time") or "").strip() or "16:00"
        t_tag, t_season = detect_tournament_info(place_name, race_date, target_cat, season)
        sess_type_norm = str(target_race.get("session_type") or "COMPETITION").upper()
        comp_mode = str(target_race.get("type") or "").strip().upper() or (
            "TEAM" if "team" in target_title.lower() else "IND"
        )

        res = {
            "found": True,
            "source": "calendar",
            "place": place_name,
            "country": country_code,
            "country_code": country_code,
            "hill_id": hill["_id"] if hill else f"{place_name.upper()}_HS{resolved_size}",
            "hill_size": resolved_size,
            "hill_type": default_type,
            "date": race_date,
            "time": race_time,
            "competition_type": target_category,
            "session_type": sess_type_norm,
            "type": comp_mode,
            "season": season,
            "tournament_tag": t_tag,
            "tournament_season": t_season,
            "event_id": event_id,
            "event_name": f"{place_name} ({country_code})" if country_code else place_name,
            "session_title": target_title or "Konkurs Indywidualny",
            "qualification": {
                "date": qua_race.get("date") if qua_race else None,
                "time": qua_race.get("time") if qua_race else None,
                "title": qua_race.get("title") if qua_race else None
            } if qua_race else None
        }

        _NEXT_COMPETITION_CACHE[cache_key] = res
        _CACHE_TIMESTAMP = now_ts
        return res

    except Exception as e:
        logger.error(f"Błąd podczas pobierania najbliższych zawodów z kalendarza FIS: {e}")
        return {
            "found": False,
            "error": str(e)
        }
