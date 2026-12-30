import re
import unicodedata
from typing import Optional

_EXTRA_LATIN_MAP = str.maketrans({
    "ł": "l",
    "Ł": "L",
    "ø": "o",
    "Ø": "O",
    "ß": "ss",
    "æ": "ae",
    "Æ": "AE",
    "đ": "d",
    "Đ": "D",
})


def strip_diacritics(value: Optional[str]) -> str:
    """Usuwa znaki diakrytyczne i transliteruje wybrane litery specjalne do ASCII."""
    txt = str(value or "").strip()
    if not txt:
        return ""
    txt = txt.translate(_EXTRA_LATIN_MAP)
    decomposed = unicodedata.normalize("NFKD", txt)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_search_text(value: Optional[str]) -> str:
    """Normalizuje tekst do porównań (lowercase, ASCII, pojedyncze spacje)."""
    return re.sub(r"\s+", " ", strip_diacritics(value).lower()).strip()


def normalize_ascii_upper(value: Optional[str]) -> str:
    """Normalizuje tekst do porównań wielkimi literami bez znaków diakrytycznych."""
    return strip_diacritics(value).upper()


def normalize_tokens_text(value: Optional[str], *, keep_hyphen: bool = True) -> str:
    """Czyści tekst do znaków alfanumerycznych (opcjonalnie z myślnikiem) w lowercase."""
    ascii_txt = strip_diacritics(value).encode("ASCII", "ignore").decode("utf-8")
    pattern = r"[^a-zA-Z0-9\s-]" if keep_hyphen else r"[^a-zA-Z0-9\s]"
    cleaned = re.sub(pattern, " ", ascii_txt)
    return re.sub(r"\s+", " ", cleaned).strip().lower()
