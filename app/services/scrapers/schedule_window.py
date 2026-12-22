import datetime
import re
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

WARSAW_TZ = ZoneInfo("Europe/Warsaw")

SCHEDULER_START_DELAY_MINUTES = 90
SCHEDULER_SESSION_POLL_INTERVAL_MINUTES = 10
SCHEDULER_POST_WINDOW_HOURS = 8
SCHEDULER_OFFICIAL_RECHECK_MINUTES = 60
SCHEDULER_TRAINING_LOOKBACK_HOURS = 28
SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES = 60
DEFAULT_IDLE_MAX_SLEEP_MINUTES = 720

# Backwards-compatible aliases
DEFAULT_SESSION_POLL_INTERVAL_MINUTES = SCHEDULER_SESSION_POLL_INTERVAL_MINUTES
DEFAULT_TRAINING_LOOKBACK_HOURS = SCHEDULER_TRAINING_LOOKBACK_HOURS
DEFAULT_TRAINING_POLL_INTERVAL_MINUTES = SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES


def parse_utc_datetime(value: Any) -> Optional[datetime.datetime]:
    """Parsuje timestamp UTC (datetime lub ISO string) jako timezone-aware datetime w UTC."""
    if value is None:
        return None
    if isinstance(value, datetime.datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=datetime.timezone.utc)
        return value.astimezone(datetime.timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            parsed = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=datetime.timezone.utc)
        return parsed.astimezone(datetime.timezone.utc)
    return None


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
    start_delay_minutes: int = SCHEDULER_START_DELAY_MINUTES,
    session_interval_minutes: int = SCHEDULER_SESSION_POLL_INTERVAL_MINUTES,
    post_window_hours: int = SCHEDULER_POST_WINDOW_HOURS,
    official_recheck_minutes: int = SCHEDULER_OFFICIAL_RECHECK_MINUTES,
    training_lookback_hours: int = SCHEDULER_TRAINING_LOOKBACK_HOURS,
    training_interval_minutes: int = SCHEDULER_TRAINING_POLL_INTERVAL_MINUTES,
    idle_max_sleep_minutes: int = DEFAULT_IDLE_MAX_SLEEP_MINUTES,
) -> Dict[str, Any]:
    """
    Określa, czy w bieżącym momencie (niezależnie od kontynentu i strefy czasowej zawodów)
    trwa okno sesji, weryfikacji PROVISIONAL -> OFFICIAL lub okno treningowe (X - 1):
    - Sesja PROVISIONAL: 1 ponowne sprawdzenie po `official_recheck_minutes` (domyślnie 60 min).
    - Okno aktywnej sesji [start + start_delay_minutes, start + post_window_hours] (domyślnie [start+90m, start+8h])
      lub tuż przed startem [start - 6h, start + start_delay_minutes]:
      sprawdzanie co `session_interval_minutes` (domyślnie 10 min).
    - Okno przedweekendowe / dzień treningów (X - 1): [start - 28h, start - 6h]:
      sprawdzanie co `training_interval_minutes` (domyślnie 60 min), aby wykryć PDF treningów.
    - Poza oknami: brak automatycznego scrapingu; sen aż do początku kolejnego okna
      (maksymalnie `idle_max_sleep_minutes`, domyślnie 12h).
    """
    start_delay_min = max(0, int(start_delay_minutes))
    post_window_h = max(1, int(post_window_hours))
    recheck_min = max(1, int(official_recheck_minutes))
    session_step_sec = max(5, int(session_interval_minutes)) * 60
    training_step_sec = max(20, int(training_interval_minutes)) * 60
    max_idle_sec = max(300, int(idle_max_sleep_minutes)) * 60

    now_utc = now_pl.astimezone(datetime.timezone.utc)
    in_official_recheck = False
    in_session_active = False
    in_pre_session = False
    in_training_day_60m = False
    next_window_starts: List[datetime.datetime] = []

    for s in pending_sessions or []:
        raw_status = str(s.get("results_status") or "").strip().upper()
        if raw_status == "OFFICIAL":
            continue
        if raw_status == "PROVISIONAL":
            first_seen_utc = parse_utc_datetime(s.get("results_first_seen_at"))
            if first_seen_utc is None:
                in_official_recheck = True
                continue
            recheck_at_utc = first_seen_utc + datetime.timedelta(minutes=recheck_min)
            if now_utc >= recheck_at_utc:
                in_official_recheck = True
            else:
                next_window_starts.append(recheck_at_utc.astimezone(WARSAW_TZ))
            continue

        start_dt = parse_session_start_dt(s)
        if start_dt is None:
            continue

        pre_lookback = start_dt - datetime.timedelta(hours=max(1, int(training_lookback_hours)))
        pre_6h = start_dt - datetime.timedelta(hours=6)
        check_from = start_dt + datetime.timedelta(minutes=start_delay_min)
        check_until = start_dt + datetime.timedelta(hours=post_window_h)

        if check_from <= now_pl <= check_until:
            in_session_active = True
        elif pre_6h <= now_pl < check_from:
            in_pre_session = True
        elif pre_lookback <= now_pl < pre_6h:
            in_training_day_60m = True
        elif now_pl < pre_lookback:
            next_window_starts.append(pre_lookback)

    if in_official_recheck:
        return {
            "should_run_now": True,
            "mode": "official_recheck",
            "delay_seconds": session_step_sec,
            "reason": f"Minęło >= {recheck_min} min od pobrania wyników PROVISIONAL — weryfikacja OFFICIAL.",
        }

    if in_session_active:
        return {
            "should_run_now": True,
            "mode": "session_active_10m",
            "delay_seconds": session_step_sec,
            "reason": f"Trwa aktywne okno sesji ([start+{start_delay_min}m, start+{post_window_h}h]).",
        }

    if pending_trainings_count > 0:
        return {
            "should_run_now": True,
            "mode": "pending_training_pdfs",
            "delay_seconds": session_step_sec,
            "reason": f"Wykryto {pending_trainings_count} nieprzetworzonych sesji z PDF treningowymi.",
        }

    if in_pre_session:
        return {
            "should_run_now": True,
            "mode": "pre_session_10m",
            "delay_seconds": session_step_sec,
            "reason": f"Zbliża się start sesji ([start-6h, start+{start_delay_min}m]) — sprawdzanie treningów/list startowych.",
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
