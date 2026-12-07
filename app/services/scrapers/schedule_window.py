import datetime
import re
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

WARSAW_TZ = ZoneInfo("Europe/Warsaw")

DEFAULT_SESSION_POLL_INTERVAL_MINUTES = 20
DEFAULT_TRAINING_LOOKBACK_HOURS = 28
DEFAULT_TRAINING_POLL_INTERVAL_MINUTES = 60
DEFAULT_IDLE_MAX_SLEEP_MINUTES = 720


def parse_session_start_dt(session_doc: Dict[str, Any]) -> Optional[datetime.datetime]:
    """Parsuje datę i godzinę startu sesji jako datetime w strefie Europe/Warsaw."""
    date_str = str(session_doc.get("date") or "").strip()[:10]
    if not date_str:
        return None
    try:
        s_date = datetime.date.fromisoformat(date_str)
    except ValueError:
        return None

    hh, mm = 12, 0
    time_str = str(session_doc.get("time") or "").strip()
    m = re.match(r"^(\d{1,2}):(\d{2})", time_str)
    if m:
        parsed_h, parsed_m = int(m.group(1)), int(m.group(2))
        if 0 <= parsed_h <= 23 and 0 <= parsed_m <= 59:
            hh, mm = parsed_h, parsed_m

    return datetime.datetime.combine(s_date, datetime.time(hh, mm), tzinfo=WARSAW_TZ)


def evaluate_schedule_window(
    now_pl: datetime.datetime,
    pending_sessions: Optional[List[Dict[str, Any]]] = None,
    pending_trainings_count: int = 0,
    *,
    session_interval_minutes: int = DEFAULT_SESSION_POLL_INTERVAL_MINUTES,
    training_lookback_hours: int = DEFAULT_TRAINING_LOOKBACK_HOURS,
    training_interval_minutes: int = DEFAULT_TRAINING_POLL_INTERVAL_MINUTES,
    idle_max_sleep_minutes: int = DEFAULT_IDLE_MAX_SLEEP_MINUTES,
) -> Dict[str, Any]:
    """
    Określa, czy w bieżącym momencie (niezależnie od kontynentu i strefy czasowej zawodów)
    trwa okno sesji / okno treningowe (X - 1), oraz wyznacza optymalny czas snu schedulera:
    - Okno aktywnej sesji [start + 30m, start + 4h] lub tuż przed startem [start - 6h, start + 30m]:
      sprawdzanie co `session_interval_minutes` (domyślnie 20 min).
    - Okno przedweekendowe / dzień treningów (X - 1): [start - 28h, start - 6h]:
      sprawdzanie co `training_interval_minutes` (domyślnie 60 min), aby wykryć PDF treningów.
    - Poza oknami: brak automatycznego scrapingu; sen aż do początku kolejnego okna
      (maksymalnie `idle_max_sleep_minutes`, domyślnie 12h).
    """
    session_step_sec = max(15, int(session_interval_minutes)) * 60
    training_step_sec = max(20, int(training_interval_minutes)) * 60
    max_idle_sec = max(300, int(idle_max_sleep_minutes)) * 60

    in_session_active = False
    in_pre_session_20m = False
    in_training_day_60m = False
    next_window_starts: List[datetime.datetime] = []

    for s in pending_sessions or []:
        start_dt = parse_session_start_dt(s)
        if start_dt is None:
            continue

        pre_28h = start_dt - datetime.timedelta(hours=max(1, int(training_lookback_hours)))
        pre_6h = start_dt - datetime.timedelta(hours=6)
        post_30m = start_dt + datetime.timedelta(minutes=30)
        post_4h = start_dt + datetime.timedelta(hours=4)

        if post_30m <= now_pl <= post_4h:
            in_session_active = True
        elif pre_6h <= now_pl < post_30m:
            in_pre_session_20m = True
        elif pre_28h <= now_pl < pre_6h:
            in_training_day_60m = True
        elif now_pl < pre_28h:
            next_window_starts.append(pre_28h)

    if in_session_active:
        return {
            "should_run_now": True,
            "mode": "session_active_20m",
            "delay_seconds": session_step_sec,
            "reason": "Trwa aktywne okno sesji ([start+30m, start+4h]).",
        }

    if pending_trainings_count > 0:
        return {
            "should_run_now": True,
            "mode": "pending_training_pdfs",
            "delay_seconds": session_step_sec,
            "reason": f"Wykryto {pending_trainings_count} nieprzetworzonych sesji z PDF treningowymi.",
        }

    if in_pre_session_20m:
        return {
            "should_run_now": True,
            "mode": "pre_session_20m",
            "delay_seconds": session_step_sec,
            "reason": "Zbliża się start sesji ([start-6h, start+30m]) — sprawdzanie treningów/list startowych.",
        }

    if in_training_day_60m:
        return {
            "should_run_now": True,
            "mode": "training_day_60m",
            "delay_seconds": training_step_sec,
            "reason": "Okno przedkonkursowe (dzień X-1 / treningi) — sprawdzanie publikacji PDF.",
        }

    if next_window_starts:
        earliest_next = min(next_window_starts)
        seconds_until = int((earliest_next - now_pl).total_seconds())
        delay = max(300, min(max_idle_sec, seconds_until))
        return {
            "should_run_now": False,
            "mode": "idle_until_next_window",
            "delay_seconds": delay,
            "reason": f"Poza oknem sesji; następne okno od {earliest_next.strftime('%Y-%m-%d %H:%M %Z')}.",
        }

    return {
        "should_run_now": False,
        "mode": "idle_no_sessions",
        "delay_seconds": max_idle_sec,
        "reason": "Brak zaplanowanych sesji w najbliższych dniach (tryb uśpienia / na żądanie).",
    }
