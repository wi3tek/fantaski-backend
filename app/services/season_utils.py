import datetime
from typing import Optional


def get_current_fis_season_code(today: Optional[datetime.date] = None) -> str:
    """
    Zwraca kod bieżącego sezonu PŚ FIS (spójnie z frontendem):
    - lipiec–grudzień (month >= 7) -> year + 1 (np. 2026-12-28 -> "2027")
    - styczeń–czerwiec (month < 7) -> year (np. 2027-02-15 -> "2027", 2027-07-01 -> "2028")
    """
    ref = today or datetime.date.today()
    return str(ref.year + (1 if ref.month >= 7 else 0))
