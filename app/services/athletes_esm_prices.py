import httpx
import urllib.parse
import unicodedata
import re
import logging
from datetime import datetime, timezone
from bs4 import BeautifulSoup
import asyncio
from pymongo import UpdateOne
from app import config
from app.services.scrapers.http_client import safe_get

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
}

POLISH_MAP = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")

def normalize_text(text: str) -> str:
    text = text.translate(POLISH_MAP)
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = nfkd.encode("ASCII", "ignore").decode("utf-8")
    clean = re.sub(r"[^a-zA-Z0-9\s-]", " ", ascii_text)
    return clean.strip().lower()

def extract_significant_tokens(text: str) -> list[str]:
    tokens = re.split(r"[\s-]+", normalize_text(text))
    return [t for t in tokens if len(t) > 1]

def get_esm_token() -> str:
    if not config.ESM_AUTH_URL or not config.CONFIG_EMAIL or not config.CONFIG_PASS:
        raise ValueError("Brak konfiguracji ESM_AUTH_URL / CONFIG_EMAIL / CONFIG_PASS w zmiennych środowiskowych.")
    print("[DEBUG] Pobieranie tokena ESM...")
    payload = {"email": config.CONFIG_EMAIL, "password": config.CONFIG_PASS, "from": "/joinTeam"}
    response = httpx.post(config.ESM_AUTH_URL, json=payload, timeout=15)
    response.raise_for_status()
    return response.text.strip()

def get_players_data(token: str) -> list:
    if not config.ESM_DATA_URL:
        raise ValueError("Brak konfiguracji ESM_DATA_URL w zmiennych środowiskowych.")
    print("[DEBUG] Pobieranie listy zawodników z ESM...")
    response = httpx.get(config.ESM_DATA_URL, headers={"x-auth-token": token}, timeout=15)
    response.raise_for_status()
    return response.json()

def get_ioc_code(team_name_eng: str, countries_dict: dict) -> str:
    for code, names in countries_dict.items():
        if names.get("eng", "").lower() == team_name_eng.lower():
            return code
    return ""

def scrape_fis_code(name: str, surname: str, ioc_code: str) -> str:
    safe_name = urllib.parse.quote(name.strip())
    safe_surname = urllib.parse.quote(surname.strip())
    safe_ioc = ioc_code.strip()

    search_url = (
        f"https://www.fis-ski.com/DB/ski-jumping/biographies.html"
        f"?lastname={safe_surname}&firstname={safe_name}&sectorcode=JP"
        f"&gendercode=M&birthyear=&skiclub=&skis=&nationcode={safe_ioc}&fiscode=&status=O&search=true"
    )

    response = safe_get(search_url, timeout=15.0)
    if not response or response.status_code != 200:
        return None

    soup = BeautifulSoup(response.text, 'html.parser')
    table_body = soup.find('div', id='athletes-search')
    if not table_body:
        return None

    rows = table_body.find_all('a', class_='table-row')

    if len(rows) > 1:
        raise ValueError("DUPLICATE_IN_FIS")

    if not rows:
        return None

    first_row = rows[0]
    g_row = first_row.find('div', class_='g-row')
    col_divs = g_row.find_all('div', recursive=False)
    inner_divs = col_divs[0].find_all('div', recursive=False)
    fis_code = inner_divs[1].text.strip()

    if fis_code.isdigit():
        return fis_code

    return None

def find_athlete_in_pool(player: dict, ioc_code: str, athletes_by_ioc: dict) -> dict:
    """Dopasowuje zawodnika z ESM do skoczka w bazie danych bez odpytywania zewnętrznego serwisu FIS."""
    name = player.get("name", "").strip()
    surname = player.get("surname", "").strip()

    surname_tokens = extract_significant_tokens(surname)
    name_tokens = extract_significant_tokens(name)

    pool = athletes_by_ioc.get(ioc_code, [])
    candidates = []

    if not surname_tokens or not name_tokens:
        return None

    for cand in pool:
        cand_tokens = cand.get("tokens")
        if cand_tokens is None:
            cand_tokens = {t for t in re.split(r"[\s-]+", cand.get("norm", "")) if t}
        if all(st in cand_tokens for st in surname_tokens):
            if any(nt in cand_tokens for nt in name_tokens):
                candidates.append(cand)

    if len(candidates) > 1:
        active_cands = [c for c in candidates if c.get("status") == "Active"]
        if len(active_cands) == 1:
            candidates = active_cands

    if len(candidates) > 1:
        player_full_tokens = set(surname_tokens) | set(name_tokens)
        exact_cands = [
            c
            for c in candidates
            if (
                c.get("tokens")
                if c.get("tokens") is not None
                else {t for t in re.split(r"[\s-]+", c.get("norm", "")) if t}
            )
            == player_full_tokens
        ]
        if len(exact_cands) == 1:
            candidates = exact_cands

    if len(candidates) == 1:
        return candidates[0]["raw"]
    elif len(candidates) > 1:
        return {"_error": "DUPLICATE_IN_DB", "candidates": candidates}
    return None

async def update_esm_prices(
    db,
    countries_dict: dict,
    dry_run: bool = False,
    session_id: str | None = None,
):
    if not (config.ESM_AUTH_URL and config.ESM_DATA_URL and config.CONFIG_EMAIL and config.CONFIG_PASS):
        logger.warning(
            "[ESM] Brak konfiguracji ESM_AUTH_URL / ESM_DATA_URL / CONFIG_EMAIL / CONFIG_PASS — pomijam aktualizację cen."
        )
        return {
            "status": "skipped_no_config",
            "summary": {
                "total_esm_players": 0,
                "filtered_active_players": 0,
                "successfully_saved_to_db": 0,
                "changed_count": 0,
                "not_found_in_db_count": 0,
                "duplicate_in_fis_count": 0,
                "not_scraped_count": 0,
                "no_ioc_code_count": 0,
            },
            "details": {
                "updated_and_saved": [],
                "esm_updates": {},
                "not_found_in_db": [],
                "duplicate_in_fis_error": [],
                "not_scraped_error": [],
                "no_ioc_code_error": [],
            },
        }

    try:
        token = await asyncio.to_thread(get_esm_token)
        all_players = await asyncio.to_thread(get_players_data, token)
    except Exception as e:
        raise Exception(f"Błąd podczas łączenia z API ESM: {e}")

    active_players = [p for p in all_players if p.get("isDisabled") is False]

    # Pobieramy wszystkich skoczków z bazy do szybkiego matchowania lokalnego (brak zapytań HTTP do FIS)
    athletes_cursor = db["athletes"].find(
        {},
        {
            "fis_code": 1,
            "full_name": 1,
            "country_code": 1,
            "status": 1,
            "price": 1,
            "isDisabled": 1,
            "isInjured": 1,
        },
    )
    db_athletes = await athletes_cursor.to_list(length=None)

    athletes_by_ioc = {}
    for a in db_athletes:
        ioc = a.get("country_code", "")
        if ioc not in athletes_by_ioc:
            athletes_by_ioc[ioc] = []

        fn_norm = normalize_text(a.get("full_name", ""))
        fn_tokens = {t for t in re.split(r"[\s-]+", fn_norm) if t}
        athletes_by_ioc[ioc].append({
            "raw": a,
            "norm": fn_norm,
            "tokens": fn_tokens,
            "status": a.get("status"),
        })

    now_utc = datetime.now(timezone.utc)
    iso_utc = now_utc.isoformat().replace("+00:00", "Z")

    bulk_operations = []
    esm_updates = {}
    updated_athletes = []
    not_found_in_db_athletes = []
    not_scraped_athletes = []
    no_ioc_code_athletes = []
    duplicate_in_fis_athletes = []
    changed_count = 0

    for player in all_players:
        name = player.get("name", "")
        surname = player.get("surname", "")
        team_eng = player.get("team", "")
        full_name = f"{name} {surname}".strip()
        is_disabled = bool(player.get("isDisabled", False))
        is_injured = bool(player.get("isInjured", False))

        ioc_code = get_ioc_code(team_eng, countries_dict)
        if not ioc_code:
            if not is_disabled:
                no_ioc_code_athletes.append(full_name)
            continue

        matched_db_athlete = find_athlete_in_pool(player, ioc_code, athletes_by_ioc)

        if isinstance(matched_db_athlete, dict) and matched_db_athlete.get("_error") == "DUPLICATE_IN_DB":
            if not is_disabled:
                duplicate_in_fis_athletes.append(full_name)
            continue

        if not matched_db_athlete:
            if not is_disabled:
                not_found_in_db_athletes.append(full_name)
            continue

        fis_code = int(matched_db_athlete["fis_code"])
        old_price_raw = matched_db_athlete.get("price")
        status_changed = (
            matched_db_athlete.get("isDisabled") != is_disabled
            or matched_db_athlete.get("isInjured") != is_injured
        )

        # Dla zawodników z isDisabled=True aktualizujemy wyłącznie statusy (isDisabled, isInjured)
        if is_disabled:
            preserved_price = old_price_raw if old_price_raw is not None else player.get("price", 0.0)
            if status_changed and not dry_run:
                bulk_operations.append(
                    UpdateOne(
                        {"fis_code": fis_code},
                        {"$set": {"isDisabled": is_disabled, "isInjured": is_injured}},
                    )
                )
            esm_updates[fis_code] = {
                "price": preserved_price,
                "isDisabled": is_disabled,
                "isInjured": is_injured,
            }
            if status_changed:
                updated_athletes.append(full_name)
            continue

        new_price_raw = player.get("price", 0.0)
        try:
            new_price = round(float(new_price_raw), 2)
        except (TypeError, ValueError):
            new_price = 0.0

        price_changed = False
        set_doc = {
            "price": new_price,
            "isDisabled": is_disabled,
            "isInjured": is_injured,
        }
        update_doc = {"$set": set_doc}

        if old_price_raw is None:
            price_changed = True
            set_doc["price_updated_at"] = now_utc
            update_doc["$push"] = {
                "price_history": {
                    "$each": [{"date": iso_utc, "price": new_price, "session_id": session_id}],
                    "$slice": -60,
                }
            }
        else:
            try:
                old_price = round(float(old_price_raw), 2)
            except (TypeError, ValueError):
                old_price = None
            if old_price is None or old_price != new_price:
                price_changed = True
                if old_price is not None:
                    set_doc["previous_price"] = old_price
                    set_doc["price_delta"] = round(new_price - old_price, 2)
                set_doc["price_updated_at"] = now_utc
                update_doc["$push"] = {
                    "price_history": {
                        "$each": [{"date": iso_utc, "price": new_price, "session_id": session_id}],
                        "$slice": -60,
                    }
                }

        if price_changed:
            changed_count += 1

        if (price_changed or status_changed) and not dry_run:
            bulk_operations.append(UpdateOne({"fis_code": fis_code}, update_doc))

        esm_updates[fis_code] = {
            "price": new_price,
            "isDisabled": is_disabled,
            "isInjured": is_injured,
        }
        updated_athletes.append(full_name)

    db_saved_count = 0
    if bulk_operations and not dry_run:
        try:
            write_result = await db["athletes"].bulk_write(bulk_operations, ordered=False)
            db_saved_count = write_result.matched_count
            print(f"[DEBUG] Pomyślnie wykonano bulk_write. Zmatchowano: {write_result.matched_count}")
        except Exception as e:
            print(f"[DEBUG] KRYTYCZNY BŁĄD PODCZAS ZAPISU DO BAZY (bulk_write): {e}")
            raise Exception(f"Błąd zapisu danych zawodników do bazy: {e}")

    return {
        "status": "success",
        "summary": {
            "total_esm_players": len(all_players),
            "filtered_active_players": len(active_players),
            "successfully_saved_to_db": db_saved_count,
            "changed_count": changed_count,
            "not_found_in_db_count": len(not_found_in_db_athletes),
            "duplicate_in_fis_count": len(duplicate_in_fis_athletes),
            "not_scraped_count": len(not_scraped_athletes),
            "no_ioc_code_count": len(no_ioc_code_athletes),
        },
        "details": {
            "updated_and_saved": updated_athletes,
            "esm_updates": esm_updates,
            "not_found_in_db": not_found_in_db_athletes,
            "duplicate_in_fis_error": duplicate_in_fis_athletes,
            "not_scraped_error": not_scraped_athletes,
            "no_ioc_code_error": no_ioc_code_athletes,
        },
    }