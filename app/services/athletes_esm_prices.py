import httpx
import urllib.parse
import unicodedata
import re
import logging
import math
import uuid
from datetime import datetime, timezone
from bs4 import BeautifulSoup
import asyncio
from pymongo import UpdateOne
from app import config
from app.infrastructure.cache import clear_cache
from app.services.season_utils import get_current_fis_season_code
from app.services.scrapers.http_client import safe_get

logger = logging.getLogger(__name__)

_ESM_SKIP_EXTRA_KEYS = {
    "_id",
    "id",
    "name",
    "surname",
    "team",
    "price",
    "isdisabled",
    "isinjured",
    "email",
    "password",
    "token",
    "auth",
    "secret",
    "phone",
    "address",
    "cookie",
    "session",
    "apikey",
    "api_key",
}
_ESM_SENSITIVE_SUBSTRINGS = ("email", "pass", "token", "secret", "auth", "cookie", "phone")


def _extract_esm_player_id(player: dict) -> str | None:
    raw_id = player.get("_id")
    if raw_id is None:
        raw_id = player.get("id")
    if raw_id is None:
        return None
    if isinstance(raw_id, (str, int)):
        val = str(raw_id).strip()
        return val[:120] if val else None
    return None


def _extract_safe_esm_raw_extra(player: dict) -> dict:
    extra: dict = {}
    for key, val in player.items():
        if not isinstance(key, str):
            continue
        key_clean = key.strip()
        key_low = key_clean.lower()
        if not key_clean or key_low in _ESM_SKIP_EXTRA_KEYS:
            continue
        if any(s in key_low for s in _ESM_SENSITIVE_SUBSTRINGS):
            continue
        if isinstance(val, bool):
            extra[key_clean] = val
        elif isinstance(val, int):
            extra[key_clean] = val
        elif isinstance(val, float):
            if math.isfinite(val):
                extra[key_clean] = val
        elif isinstance(val, str):
            s = val.strip()
            if len(s) <= 120:
                extra[key_clean] = s
    return extra


async def _resolve_competition_context(
    db,
    now_utc: datetime,
    prev_run_captured_at: datetime | None,
) -> tuple[str | None, list[str]]:
    today_iso = now_utc.strftime("%Y-%m-%d")
    context_session_id: str | None = None
    try:
        latest_comp = await db["sessions"].find_one(
            {
                "session_type": "COMPETITION",
                "results_data.results.0": {"$exists": True},
                "date": {"$lte": today_iso},
            },
            {"_id": 1},
            sort=[("date", -1), ("time", -1), ("_id", -1)],
        )
        if latest_comp and latest_comp.get("_id") is not None:
            context_session_id = str(latest_comp["_id"])
    except Exception as exc:
        logger.warning(f"[ESM Snapshot] Nie udało się ustalić context_session_id: {exc}")

    competitions_since_prev: list[str] = []
    try:
        if prev_run_captured_at is not None:
            if prev_run_captured_at.tzinfo is None:
                prev_run_captured_at = prev_run_captured_at.replace(tzinfo=timezone.utc)
            prev_date_iso = prev_run_captured_at.strftime("%Y-%m-%d")
            cursor = db["sessions"].find(
                {
                    "session_type": "COMPETITION",
                    "results_data.results.0": {"$exists": True},
                    "$or": [
                        {"results_first_seen_at": {"$gt": prev_run_captured_at, "$lte": now_utc}},
                        {"date": {"$gt": prev_date_iso, "$lte": today_iso}},
                    ],
                },
                {"_id": 1},
                sort=[("date", 1), ("time", 1), ("_id", 1)],
            )
            docs = await cursor.to_list(length=200)
            competitions_since_prev = [str(d["_id"]) for d in docs if d.get("_id") is not None]
        elif context_session_id is not None:
            competitions_since_prev = [context_session_id]
    except Exception as exc:
        logger.warning(f"[ESM Snapshot] Nie udało się ustalić competitions_since_prev_run: {exc}")

    return context_session_id, competitions_since_prev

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
    trigger_source: str | None = None,
    force_snapshot: bool = False,
):
    missing_env_keys = config.get_missing_esm_env_keys()
    if missing_env_keys:
        logger.warning(
            f"[ESM] Brak konfiguracji ({', '.join(missing_env_keys)}) — pomijam aktualizację cen."
        )
        return {
            "status": "skipped_no_config",
            "missing_env_keys": missing_env_keys,
            "summary": {
                "total_esm_players": 0,
                "filtered_active_players": 0,
                "successfully_saved_to_db": 0,
                "changed_count": 0,
                "price_changed_count": 0,
                "status_changed_count": 0,
                "not_found_in_db_count": 0,
                "duplicate_in_fis_count": 0,
                "not_scraped_count": 0,
                "no_ioc_code_count": 0,
            },
            "details": {
                "updated_and_saved": [],
                "changed_athletes": [],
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
    season_code = get_current_fis_season_code(now_utc.date())

    bulk_operations = []
    esm_updates = {}
    updated_athletes = []
    changed_athletes = []
    not_found_in_db_athletes = []
    not_scraped_athletes = []
    no_ioc_code_athletes = []
    duplicate_in_fis_athletes = []
    price_changed_count = 0
    status_changed_count = 0
    snapshot_candidates = []
    esm_extra_keys_set: set[str] = set()
    active_prices: list[float] = []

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
                status_changed_count += 1
                updated_athletes.append(full_name)
                changed_athletes.append(full_name)
                try:
                    p_val = round(float(preserved_price), 2)
                except (TypeError, ValueError):
                    p_val = 0.0
                try:
                    old_p_val = round(float(old_price_raw), 2) if old_price_raw is not None else None
                except (TypeError, ValueError):
                    old_p_val = None
                delta_val = round(p_val - old_p_val, 2) if old_p_val is not None else None
                pct_val = (
                    round((delta_val / old_p_val) * 100.0, 4)
                    if delta_val is not None and old_p_val not in (None, 0)
                    else None
                )
                raw_extra = _extract_safe_esm_raw_extra(player)
                esm_extra_keys_set.update(raw_extra.keys())
                snapshot_candidates.append({
                    "captured_at": now_utc,
                    "season": season_code,
                    "fis_code": fis_code,
                    "esm_player_id": _extract_esm_player_id(player),
                    "full_name": full_name,
                    "country_code": ioc_code,
                    "price": p_val,
                    "previous_price": old_p_val,
                    "delta": delta_val,
                    "pct_change": pct_val,
                    "is_disabled": is_disabled,
                    "is_injured": is_injured,
                    "status_changed": status_changed,
                    "esm_raw_extra": raw_extra,
                })
            continue

        new_price_raw = player.get("price", 0.0)
        try:
            new_price = round(float(new_price_raw), 2)
        except (TypeError, ValueError):
            new_price = 0.0

        price_changed = False
        old_price: float | None = None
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
            price_changed_count += 1
        if status_changed:
            status_changed_count += 1

        if (price_changed or status_changed) and not dry_run:
            bulk_operations.append(UpdateOne({"fis_code": fis_code}, update_doc))

        esm_updates[fis_code] = {
            "price": new_price,
            "isDisabled": is_disabled,
            "isInjured": is_injured,
        }
        updated_athletes.append(full_name)
        if price_changed or status_changed:
            changed_athletes.append(full_name)

        active_prices.append(new_price)
        delta_val = round(new_price - old_price, 2) if old_price is not None else None
        pct_val = (
            round((delta_val / old_price) * 100.0, 4)
            if delta_val is not None and old_price not in (None, 0)
            else None
        )
        raw_extra = _extract_safe_esm_raw_extra(player)
        esm_extra_keys_set.update(raw_extra.keys())
        snapshot_candidates.append({
            "captured_at": now_utc,
            "season": season_code,
            "fis_code": fis_code,
            "esm_player_id": _extract_esm_player_id(player),
            "full_name": full_name,
            "country_code": ioc_code,
            "price": new_price,
            "previous_price": old_price,
            "delta": delta_val,
            "pct_change": pct_val,
            "is_disabled": is_disabled,
            "is_injured": is_injured,
            "status_changed": status_changed,
            "esm_raw_extra": raw_extra,
        })

    db_saved_count = 0
    if bulk_operations and not dry_run:
        try:
            write_result = await db["athletes"].bulk_write(bulk_operations, ordered=False)
            db_saved_count = write_result.matched_count
            if price_changed_count > 0 or status_changed_count > 0:
                clear_cache("short")
                clear_cache("medium")
            print(f"[DEBUG] Pomyślnie wykonano bulk_write. Zmatchowano: {write_result.matched_count}")
        except Exception as e:
            print(f"[DEBUG] KRYTYCZNY BŁĄD PODCZAS ZAPISU DO BAZY (bulk_write): {e}")
            raise Exception(f"Błąd zapisu danych zawodników do bazy: {e}")

    # Etap 5: Bezstratna archiwizacja pełnej fali zmian cen (append-only, poza athletes.price_history)
    if not dry_run and (price_changed_count > 0 or status_changed_count > 0 or force_snapshot):
        try:
            runs_col = db["esm_price_sync_runs"]
            snaps_col = db["esm_price_snapshots"]

            prev_run = await runs_col.find_one(
                {},
                {"captured_at": 1},
                sort=[("captured_at", -1)],
            )
            prev_captured_at = prev_run.get("captured_at") if prev_run else None
            context_session_id, competitions_since_prev = await _resolve_competition_context(
                db, now_utc, prev_captured_at
            )

            run_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
            esm_extra_keys_sorted = sorted(esm_extra_keys_set)

            run_doc = {
                "_id": run_id,
                "captured_at": now_utc,
                "season": season_code,
                "trigger_source": trigger_source,
                "triggered_by_session_id": session_id,
                "context_session_id": context_session_id,
                "competitions_since_prev_run": competitions_since_prev,
                "total_active": len(active_prices),
                "price_changed_count": price_changed_count,
                "status_changed_count": status_changed_count,
                "total_active_price_sum": round(sum(active_prices), 2) if active_prices else 0.0,
                "min_price": min(active_prices) if active_prices else None,
                "max_price": max(active_prices) if active_prices else None,
                "esm_extra_keys": esm_extra_keys_sorted,
            }
            await runs_col.insert_one(run_doc)

            if snapshot_candidates:
                for doc in snapshot_candidates:
                    doc["run_id"] = run_id
                    doc["context_session_id"] = context_session_id
                await snaps_col.insert_many(snapshot_candidates, ordered=False)
                logger.info(
                    f"[ESM Snapshot] Zapisano run={run_id} ({len(snapshot_candidates)} wierszy, "
                    f"price_changed={price_changed_count}, status_changed={status_changed_count})."
                )
        except Exception as exc:
            logger.warning(f"[ESM Snapshot] Błąd archiwizacji snapshotu cen (główna aktualizacja zachowana): {exc}")

    return {
        "status": "success",
        "summary": {
            "total_esm_players": len(all_players),
            "filtered_active_players": len(active_players),
            "successfully_saved_to_db": db_saved_count,
            "changed_count": price_changed_count,
            "price_changed_count": price_changed_count,
            "status_changed_count": status_changed_count,
            "not_found_in_db_count": len(not_found_in_db_athletes),
            "duplicate_in_fis_count": len(duplicate_in_fis_athletes),
            "not_scraped_count": len(not_scraped_athletes),
            "no_ioc_code_count": len(no_ioc_code_athletes),
        },
        "details": {
            "updated_and_saved": updated_athletes,
            "changed_athletes": changed_athletes,
            "esm_updates": esm_updates,
            "not_found_in_db": not_found_in_db_athletes,
            "duplicate_in_fis_error": duplicate_in_fis_athletes,
            "not_scraped_error": not_scraped_athletes,
            "no_ioc_code_error": no_ioc_code_athletes,
        },
    }