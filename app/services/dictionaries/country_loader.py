import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_CODES_CSV_PATH = Path(__file__).resolve().parents[2] / "dictionaries" / "codes.csv"


def load_countries_dict() -> dict:
    """Ładuje słownik krajów (IOC -> {ioc, iso2, pl, eng}) z codes.csv bez importowania FastAPI."""
    countries: dict = {}
    if not _CODES_CSV_PATH.exists():
        logger.warning(f"Nie znaleziono pliku słownika krajów pod ścieżką: {_CODES_CSV_PATH}")
        return countries

    with open(_CODES_CSV_PATH, mode="r", encoding="windows-1250") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            ioc = row.get("IOC", "").strip().upper()
            iso2 = row.get("ISO-2", "").strip()
            name_pl = row.get("PL", "").strip()
            name_eng = row.get("NAME_ENG", "").strip()

            if ioc:
                countries[ioc] = {
                    "ioc": ioc,
                    "iso2": iso2,
                    "pl": name_pl,
                    "eng": name_eng,
                }
    return countries
