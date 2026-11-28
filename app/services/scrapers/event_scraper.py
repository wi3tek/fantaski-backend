import datetime
import httpx
from bs4 import BeautifulSoup
from urllib.parse import urlparse, parse_qs
import re
from zoneinfo import ZoneInfo
from app import config
from app.services.scrapers.http_client import safe_get

WARSAW_TZ = ZoneInfo("Europe/Warsaw")


def parse_fis_datetime_to_warsaw(date_div, time_div):
    """
    Przelicza datę i godzinę ze strony FIS (lokalna strefa czasowa skoczni lub data-iso-date)
    na aktualny czas polski (Europe/Warsaw).
    """
    raw_date = date_div["data-date"] if date_div and date_div.has_attr("data-date") else None
    raw_time = time_div["data-time"] if time_div and time_div.has_attr("data-time") else None

    iso_str = None
    if time_div and time_div.has_attr("data-iso-date"):
        iso_str = time_div["data-iso-date"]
    elif date_div and date_div.has_attr("data-iso-date"):
        iso_str = date_div["data-iso-date"]

    tz_name = None
    if time_div and time_div.has_attr("data-timezone"):
        tz_name = time_div["data-timezone"]
    elif date_div and date_div.has_attr("data-timezone"):
        tz_name = date_div["data-timezone"]

    try:
        if iso_str:
            dt = datetime.datetime.fromisoformat(str(iso_str).strip())
            if dt.tzinfo is None:
                src_tz = ZoneInfo(tz_name) if tz_name else WARSAW_TZ
                dt = dt.replace(tzinfo=src_tz)
            dt_pl = dt.astimezone(WARSAW_TZ)
            return dt_pl.date().isoformat(), dt_pl.strftime("%H:%M")

        if raw_date and raw_time and tz_name:
            dt_naive = datetime.datetime.strptime(f"{raw_date} {raw_time}", "%Y-%m-%d %H:%M")
            dt_src = dt_naive.replace(tzinfo=ZoneInfo(tz_name))
            dt_pl = dt_src.astimezone(WARSAW_TZ)
            return dt_pl.date().isoformat(), dt_pl.strftime("%H:%M")
    except Exception:
        pass

    return raw_date, raw_time


def is_session_in_future_warsaw(date_str, time_str=None, grace_hours: int = 3) -> bool:
    """
    Zwraca True, jeśli termin sesji jeszcze nie minął w strefie Europe/Warsaw
    (wliczając bufor czasowy na zakończenie zawodów w dniu konkursu).
    """
    if not date_str:
        return False
    try:
        s_date = datetime.date.fromisoformat(str(date_str).strip()[:10])
    except ValueError:
        return False

    now_pl = datetime.datetime.now(WARSAW_TZ)
    if s_date > now_pl.date():
        return True
    if s_date < now_pl.date():
        return False

    if time_str:
        m = re.match(r"^(\d{1,2}):(\d{2})", str(time_str).strip())
        if m:
            hh, mm = int(m.group(1)), int(m.group(2))
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                start_dt = datetime.datetime.combine(s_date, datetime.time(hh, mm), tzinfo=WARSAW_TZ)
                return now_pl < (start_dt + datetime.timedelta(hours=grace_hours))
    return True

def fetch_event_details(sectorcode="JP", eventid="", seasoncode="", filter_gender=None, mode="IND", categorycode=None,
                        **kwargs):
    endpoint = "general/event-details.html"
    url = config.FIS_BASE_URL.rstrip("/") + "/" + endpoint

    params = {
        "sectorcode": sectorcode,
        "eventid": eventid,
        "seasoncode": seasoncode
    }
    params.update(kwargs)

    try:
        print(f"Pobieranie szczegółów eventu (ID: {eventid})...")
        response = safe_get(url, params=params, timeout=25.0)
        if not response:
            return []

        soup = BeautifulSoup(response.text, 'html.parser')
        rows = soup.find_all('div', class_='table-row')

        results = []

        for row in rows:
            race_data = {}

            # --- PŁEĆ WYŚCIGU ---
            gender_div = row.find('div', class_='gender__item')
            race_gender = gender_div.text.strip() if gender_div else None

            if filter_gender in ['M', 'W']:
                if race_gender != filter_gender:
                    continue
            race_data['gender'] = race_gender

            # --- KATEGORIA WYŚCIGU ---
            race_category = None
            category_tag_desktop = row.find('a', class_='g-lg-2 g-xs-2 justify-center hidden-sm-down')
            if category_tag_desktop:
                race_category = category_tag_desktop.text.strip()
            else:
                category_tag_mobile = row.find('div', class_='g-xs-12 justify-left')
                if category_tag_mobile:
                    race_category = category_tag_mobile.text.strip()
            race_data['session_type'] = 'QUA' if race_category == 'QUA' else 'COMPETITION'
            race_data['race_category'] = race_category

            if race_category != 'QUA' and race_category != categorycode:
                continue

            race_data['type'] = mode

            # --- NAZWA WYDARZENIA I FILTROWANIE ---
            title_div = row.find('div', class_='clip')
            title = title_div.text.strip() if title_div else ""

            # 1. Globalne wykluczenia (np. Overall Standings)
            if any(title.startswith(prefix) for prefix in config.EXCLUDED_TITLES_GLOBAL):
                continue

            # 2. Sprawdzamy, czy są to zawody drużynowe
            is_team_comp = any(title.startswith(prefix) for prefix in config.TEAM_COMPETITION_PREFIXES)

            # 3. Filtrujemy na podstawie wybranego trybu
            if mode == "IND" and is_team_comp:
                continue
            if mode == "TEAM" and not is_team_comp:
                continue

            race_data['title'] = title

            # --- WYCIĄGANIE RACE ID (Przesunięte wyżej, by url był dostępny do sprawdzenia HS) ---
            first_link = row.find('a', href=True)
            if first_link:
                parsed_url = urlparse(first_link['href'])
                query_params = parse_qs(parsed_url.query)
                race_id = query_params.get('raceid', [None])[0]
                race_data['raceId'] = race_id
                race_data[
                    'raceUrl'] = f"{config.FIS_BASE_URL}general/results.html?sectorcode={sectorcode}&raceid={race_id}"
            else:
                race_data['raceId'] = None
                race_data['raceUrl'] = None

            # --- DATA I CZAS (przeliczone na czas polski Europe/Warsaw) ---
            date_div = row.find('div', class_='timezone-date')
            time_div = row.find('div', class_='timezone-time')
            pl_date, pl_time = parse_fis_datetime_to_warsaw(date_div, time_div)
            race_data['date'] = pl_date
            race_data['time'] = pl_time

            # --- DOKUMENTY (PDFy i ich statystyki) ---
            documents = []
            documents_section = row.find_all('div', class_='drop-btn__item')

            main_codex = None
            for doc_item in documents_section:
                doc_link = doc_item.find('a', href=True)

                if doc_link:
                    doc_gender = doc_link.get('data-ga-gender')
                    if filter_gender in ['M', 'W']:
                        if doc_gender and doc_gender != filter_gender:
                            continue

                    doc_span = doc_item.find('span')
                    doc_name_full = doc_span.text.strip() if doc_span else "Brak nazwy"
                    doc_codex = doc_link.get('data-ga-codex')

                    if not main_codex and doc_codex:
                        main_codex = doc_codex

                    doc_url = doc_link['href']
                    if "/competition-attachment/" in doc_url and not doc_url.lower().endswith(".pdf"):
                        doc_url = f"{doc_url}.pdf"

                    documents.append({
                        "filename_and_size": doc_name_full,
                        "url": doc_url,
                        "codex": doc_codex,
                        "type": doc_link.get('data-ga-download'),
                        "gender": doc_gender
                    })

            race_data['codex'] = main_codex
            race_data['documents'] = documents

            if race_data.get('raceId') or race_data.get('title'):
                results.append(race_data)

        return results

    except Exception as e:
        print(f"Błąd sieci podczas pobierania szczegółów eventu: {e}")
        return []


# --- TESTOWANIE ---
if __name__ == "__main__":
    print("--- TEST: TRYB TEAM ---")
    data_team = fetch_event_details(sectorcode="JP", eventid="55900", seasoncode="2025", filter_gender="M", mode="TEAM")
    for d in data_team:
        print(f"[TEAM] Znaleziono: {d.get('title')} - HS: {d.get('hillSize')}")

    print("\n--- TEST: TRYB IND ---")
    data_ind = fetch_event_details(sectorcode="JP", eventid="55900", seasoncode="2025", filter_gender="M", mode="IND")
    for d in data_ind:
        print(f"[IND] Znaleziono: {d.get('title')} - HS: {d.get('hillSize')}")