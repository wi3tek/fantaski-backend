import datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

from app.services.season_utils import get_current_fis_season_code

PK_CATEGORY_CODE = "COC"
PK_BUDGET_START = 4.0
PK_PRICE_MIN = 0.1
PK_PRICE_MAX = 2.0
PK_PRICE_STEP = 0.1

PK_SQUAD_SIZE = 8
PK_STARTERS_COUNT = 4
PK_BENCH_COUNT = 4
PK_MAX_PER_COUNTRY = 3
PK_ALLOWED_MAX_PER_COUNTRY = (1, 2, 3)

PK_FREE_TRANSFERS_PER_GW = 2
PK_TRANSFER_PENALTY_PTS = 20
PK_TRANSFER_PENALTY_MIN = 0
PK_TRANSFER_PENALTY_MAX = 50
PK_MAX_PRIVATE_LEAGUES_PER_USER = 3
PK_CLUB_NAME_MIN_LEN = 3
PK_CLUB_NAME_MAX_LEN = 40
PK_LEAGUE_NAME_MIN_LEN = 3
PK_LEAGUE_NAME_MAX_LEN = 50

PK_BONUS_FULL_SQUAD = "FULL_SQUAD"
PK_BONUS_CAPTAIN = "CAPTAIN"
PK_BONUS_WILDCARD = "WILDCARD"
PK_ALLOWED_BONUSES = (PK_BONUS_FULL_SQUAD, PK_BONUS_CAPTAIN, PK_BONUS_WILDCARD)

# Limity użyć bonusów na sezon (łatwo konfigurowalne w jednym miejscu)
PK_BONUS_LIMITS: dict[str, int] = {
    PK_BONUS_FULL_SQUAD: 4,
    PK_BONUS_CAPTAIN: 4,
    PK_BONUS_WILDCARD: 2,
}

PK_GAMEWEEK_UPCOMING = "UPCOMING"
PK_GAMEWEEK_LOCKED = "LOCKED"
PK_GAMEWEEK_SCORED = "SCORED"

PK_DEFAULT_SEASON = get_current_fis_season_code()
_ONE_TENTH = Decimal("0.1")


def utc_now() -> datetime.datetime:
    """Zwraca bieżący czas UTC (timezone-aware)."""
    return datetime.datetime.now(datetime.timezone.utc)


def round_pk_money(value: float) -> float:
    """Zaokrągla kwotę PK dokładnie do 0.1 mln bez błędów zmiennoprzecinkowych."""
    dec = Decimal(str(float(value))).quantize(_ONE_TENTH, rounding=ROUND_HALF_UP)
    return float(dec)


def round_pk_price(value: float) -> float:
    """Zaokrągla cenę zawodnika PK do 0.1 mln w przedziale [0.1, 2.0]."""
    clamped = max(PK_PRICE_MIN, min(PK_PRICE_MAX, float(value)))
    return round_pk_money(clamped)


def normalize_fis_code(raw: Any) -> Optional[int]:
    """Normalizuje kod FIS do int lub zwraca None dla pustych/błędnych wartości."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    text = str(raw).strip()
    if not text or not text.isdigit():
        return None
    val = int(text)
    return val if val > 0 else None
