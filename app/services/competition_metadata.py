import datetime
import re
from typing import Any, Dict, Optional, Tuple

from app.services.hill_service import normalize_hill_type, normalize_place_name

TCS_VENUES = {"oberstdorf", "garmisch-partenkirchen", "garmisch partenkirchen", "innsbruck", "bischofshofen"}
RAW_AIR_VENUES = {"oslo", "lillehammer", "trondheim", "vikersund"}
PLANICA_7_VENUES = {"planica"}

GENERIC_TOUR_PLACE_TOKENS = (
    "four hills",
    "czterech skoczni",
    "vierschanzentournee",
    "raw air",
    "planica 7",
    "polski turniej",
    "world cup",
    "continental cup",
)


def is_generic_tour_place(place: Optional[str]) -> bool:
    low = str(place or "").strip().lower()
    if not low:
        return True
    return any(tok in low for tok in GENERIC_TOUR_PLACE_TOKENS)


def is_missing_event_country(country: Any) -> bool:
    code = str(country or "").strip().upper()
    return code in {"", "FIS", "UNKNOWN", "UNK"}


def derive_fis_season_from_date(date_str: Optional[str], explicit_season: Optional[str] = None) -> Optional[str]:
    s_clean = str(explicit_season or "").strip()
    if s_clean.isdigit() and len(s_clean) == 4:
        return s_clean
    d_clean = str(date_str or "").strip()[:10]
    if len(d_clean) == 10:
        try:
            dt = datetime.date.fromisoformat(d_clean)
            return str(dt.year + (1 if dt.month >= 10 else 0))
        except ValueError:
            pass
    return None


def detect_tournament_info(
    place: Optional[str],
    date_str: Optional[str],
    category_code: Optional[str] = None,
    season: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Rozpoznaje turniej specjalny (TCS / RAW_AIR / PLANICA_7) oraz rok sezonu turnieju
    na podstawie kanonicznej miejscowości, daty zawodów i kategorii (WC).
    """
    cat = str(category_code or "WC").strip().upper()
    if cat not in {"", "WC"}:
        return None, None

    norm_place = normalize_place_name(place) if place else ""
    p_low = norm_place.strip().lower()
    if not p_low:
        return None, None

    resolved_season = derive_fis_season_from_date(date_str, season)
    if not resolved_season:
        return None, None

    yr = int(resolved_season)
    d_iso = str(date_str or "").strip()[:10]

    if p_low in TCS_VENUES:
        w_from, w_to = f"{yr - 1}-12-27", f"{yr}-01-08"
        if not d_iso or (w_from <= d_iso <= w_to):
            return "TCS", str(yr)

    if p_low in RAW_AIR_VENUES:
        w_from, w_to = f"{yr}-03-01", f"{yr}-03-26"
        if not d_iso or (w_from <= d_iso <= w_to):
            return "RAW_AIR", str(yr)

    if p_low in PLANICA_7_VENUES:
        w_from, w_to = f"{yr}-03-15", f"{yr}-04-05"
        if not d_iso or (w_from <= d_iso <= w_to):
            return "PLANICA_7", str(yr)

    return None, None


def infer_hill_type_from_title(title: Optional[str]) -> Optional[str]:
    t_low = str(title or "").strip().lower()
    if not t_low:
        return None
    if "flying" in t_low or "mamuc" in t_low or "skifliegen" in t_low:
        return "FLYING"
    if "normal" in t_low:
        return "NORMAL"
    if "large" in t_low or "duż" in t_low or "groß" in t_low:
        return "LARGE"
    return None


async def resolve_hill_from_db(
    db,
    place: Optional[str],
    *,
    preferred_size: Optional[int] = None,
    preferred_type: Optional[str] = None,
    title: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Bezpiecznie wyszukuje najtrafniejszy obiekt skoczni z kolekcji `hills` dla podanej miejscowości.
    Uwzględnia preferowany rozmiar HS, typ skoczni lub podpowiedź z tytułu konkursu
    (np. Oberstdorf HS 137 LARGE vs HS 235 FLYING).
    """
    if db is None or not place or is_generic_tour_place(place):
        return None

    clean_place = normalize_place_name(place)
    if not clean_place:
        return None

    try:
        hills_col = db["hills"]
    except Exception:
        return None
    if hills_col is None:
        return None

    try:
        candidates = await hills_col.find(
            {"place": {"$regex": f"^{re.escape(clean_place)}$", "$options": "i"}},
            {"_id": 1, "place": 1, "country_code": 1, "size": 1, "type": 1, "is_current": 1},
        ).to_list(length=20)
    except Exception:
        return None

    if not candidates:
        return None

    target_type = (
        str(preferred_type).strip().upper()
        if preferred_type
        else infer_hill_type_from_title(title)
    )
    if target_type and target_type not in {"FLYING", "LARGE", "NORMAL", "SMALL"}:
        target_type = None

    if preferred_size and int(preferred_size) > 0:
        sz = int(preferred_size)
        exact = [h for h in candidates if int(h.get("size") or 0) == sz]
        if exact:
            exact.sort(key=lambda h: 1 if h.get("is_current") else 0, reverse=True)
            return exact[0]

    def _score_hill(h: Dict[str, Any]) -> tuple:
        h_size = int(h.get("size") or 0)
        h_type = normalize_hill_type(h.get("type"), h_size if h_size > 0 else None)
        type_match = 1 if (target_type and h_type == target_type) else 0
        # Domyślnie dla standardowych zawodów bez wskazania typu preferuj LARGE przed FLYING/NORMAL
        default_large = 1 if (not target_type and h_type == "LARGE") else 0
        is_curr = 1 if h.get("is_current") else 0
        return (type_match, default_large, is_curr, h_size)

    candidates.sort(key=_score_hill, reverse=True)
    return candidates[0]
