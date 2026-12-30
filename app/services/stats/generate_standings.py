# app/services/stats/generate_standings.py
from collections import defaultdict
from app.services.competition_metadata import TCS_VENUES
from app.services.dictionaries.dictionary_service import DictionaryService
from app.services.draft_service import _tournament_default_bounds
from app.services.hill_service import normalize_place_name


def _is_tcs_individual_competition(session: dict, season: str) -> bool:
    """Weryfikuje, czy sesja jest indywidualnym konkursem głównym TCS w wybranym sezonie."""
    if str(session.get("session_type") or "").strip().upper() != "COMPETITION":
        return False
    if str(session.get("category_code") or "").strip().upper() != "WC":
        return False

    comp_type = str(session.get("type") or "").strip().upper()
    title_low = str(session.get("title") or "").strip().lower()
    if comp_type in {"TEAM", "MIXED", "MIXED_TEAM", "SUPER_TEAM"}:
        return False
    if any(tok in title_low for tok in ("team", "mixed", "duet", "drużyn")):
        return False

    place_raw = str(session.get("event_place") or "").strip()
    place_norm = normalize_place_name(place_raw).strip().lower() if place_raw else ""
    if place_norm not in TCS_VENUES and place_raw.lower() not in TCS_VENUES:
        return False

    date_iso = str(session.get("date") or "").strip()[:10]
    if len(date_iso) != 10:
        return False

    tcs_from, tcs_to = _tournament_default_bounds(str(season), "TCS")
    return bool(tcs_from and tcs_to and tcs_from <= date_iso <= tcs_to)


def _extract_total_points(athlete: dict) -> float:
    raw_total = athlete.get("total_points")
    if raw_total is not None:
        try:
            return float(str(raw_total).strip().replace(",", "."))
        except (TypeError, ValueError):
            pass

    jumps = athlete.get("jumps")
    if isinstance(jumps, list) and jumps:
        total = 0.0
        has_jump_pts = False
        for j in jumps:
            if isinstance(j, dict) and j.get("points") is not None:
                try:
                    total += float(str(j["points"]).strip().replace(",", "."))
                    has_jump_pts = True
                except (TypeError, ValueError):
                    pass
        if has_jump_pts:
            return total
    return 0.0


async def generate_standings_from_db(db, season: str, category: str, dictionaries: DictionaryService):
    """
    Agreguje punkty wszystkich skoczków z podanego sezonu i kategorii,
    pobierając dane bezpośrednio z kolekcji 'sessions' w MongoDB.

    Dla kategorii specjalnej 'TCS' (Turniej Czterech Skoczni) sumuje łączne
    noty punktowe (total_points) z indywidualnych konkursów w Oberstdorfie,
    Garmisch-Partenkirchen, Innsbrucku i Bischofshofen w danym sezonie.
    """
    cat_code = str(category or "WC").strip().upper()
    is_tcs = cat_code == "TCS"
    db_category = "WC" if is_tcs else cat_code

    season_vals = [str(season)]
    if str(season).strip().isdigit():
        season_vals.append(int(str(season).strip()))

    # 1. BUDUJEMY PRECYZYJNE ZAPYTANIE (Tylko oficjalne konkursy merytoryczne)
    query = {
        "season": {"$in": season_vals} if len(season_vals) > 1 else season,
        "category_code": db_category,
        "session_type": {"$regex": "COMPETITION$", "$options": "i"},
    }

    projection = {
        "_id": 1,
        "race_id": 1,
        "raceId": 1,
        "season": 1,
        "date": 1,
        "event_place": 1,
        "category_code": 1,
        "session_type": 1,
        "type": 1,
        "title": 1,
        "is_cancelled": 1,
        "results_data.is_cancelled": 1,
        "results_data.results.status": 1,
        "results_data.results.fis_code": 1,
        "results_data.results.name": 1,
        "results_data.results.country": 1,
        "results_data.results.total_points": 1,
        "results_data.results.jumps": 1,
        "results_data.results.competition_points": 1,
        "results_data.results.world_cup_points": 1,
    }
    cursor = db["sessions"].find(query, projection)
    sessions = await cursor.to_list(length=None)

    if not sessions:
        return {
            "season": season,
            "category": cat_code,
            "scoring_mode": "total_points" if is_tcs else "cup_points",
            "total_events": 0,
            "standings": [],
        }

    # ZABEZPIECZENIE: Zbiór do eliminacji duplikatów sesji z bazy danych
    seen_race_ids = set()

    # Mapa: fis_code -> dane zawodnika
    standings = defaultdict(lambda: {
        "fis_code": None,
        "name": "",
        "country": "",
        "starts": 0,
        "total_points": 0.0 if is_tcs else 0,
        "flag": "",
    })

    # 2. Przetwarzanie sesji
    for session in sessions:
        if is_tcs and not _is_tcs_individual_competition(session, str(season)):
            continue

        race_key = (
            session.get("race_id")
            or session.get("raceId")
            or session.get("_id")
            or f"{session.get('date') or ''}_{session.get('event_place') or ''}_{session.get('title') or ''}"
        )
        if race_key in seen_race_ids:
            continue

        results_data = session.get("results_data") or {}
        athletes = results_data.get("results") or []
        if not athletes:
            continue

        classified_in_session = 0
        for athlete in athletes:
            status = athlete.get("status", "")
            if status != "Classified":
                continue

            fis_code = athlete.get("fis_code")
            if not fis_code:
                continue

            try:
                fis_code_key = int(fis_code)
            except (ValueError, TypeError):
                fis_code_key = fis_code

            standings[fis_code_key]["fis_code"] = fis_code_key
            standings[fis_code_key]["name"] = athlete.get("name")
            standings[fis_code_key]["country"] = athlete.get("country")
            standings[fis_code_key]["starts"] += 1

            if is_tcs:
                points = _extract_total_points(athlete)
            else:
                points = athlete.get("competition_points") or athlete.get("world_cup_points", 0)
            standings[fis_code_key]["total_points"] += points

            standings[fis_code_key]["flag"] = dictionaries.get_flag_url(athlete.get("country"))
            classified_in_session += 1

        if classified_in_session > 0 and race_key:
            seen_race_ids.add(race_key)

    if is_tcs:
        for entry in standings.values():
            entry["total_points"] = round(float(entry["total_points"]), 1)

    # 4. Sortowanie klasyfikacji według punktów (malejąco)
    sorted_standings = sorted(
        standings.values(),
        key=lambda x: (x["total_points"], x["starts"]),
        reverse=True,
    )

    # 5. Dodanie rankingu
    for rank, athlete_data in enumerate(sorted_standings, start=1):
        athlete_data["rank"] = rank

    return {
        "season": season,
        "category": cat_code,
        "scoring_mode": "total_points" if is_tcs else "cup_points",
        "total_events": len(seen_race_ids),
        "standings": sorted_standings,
    }