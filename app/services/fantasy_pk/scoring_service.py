import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.config import COMPETITION_POINTS
from app.services.fantasy_pk.constants import (
    PK_ALLOWED_BONUSES,
    PK_BENCH_COUNT,
    PK_BONUS_CAPTAIN,
    PK_BONUS_FULL_SQUAD,
    PK_BONUS_WILDCARD,
    PK_FREE_TRANSFERS_PER_GW,
    PK_GAMEWEEK_SCORED,
    PK_MAX_PER_COUNTRY,
    PK_SQUAD_SIZE,
    PK_STARTERS_COUNT,
    normalize_fis_code,
    utc_now,
)
from app.services.fantasy_pk.gameweek_service import sync_pk_gameweeks_from_sessions
from app.services.fantasy_pk.pricing_engine import update_pk_prices_for_session
from app.services.fantasy_pk.settings_service import compute_next_gw_free_transfers, get_effective_pk_settings
from app.services.recent_form import _normalize_rank
from app.services.scrapers.schedule_window import parse_utc_datetime

logger = logging.getLogger(__name__)


def validate_squad_composition(
    starters: Iterable[Any],
    bench: Iterable[Any],
    country_by_fis: Dict[int, str],
    max_per_country: Optional[int] = None,
) -> Tuple[List[int], List[int]]:
    """
    Waliduje skład Fantasy PK (czyste reguły ESM):
    - dokładnie 4 zawodników w podstawie + 4 na ławce (8 unikalnych kodów FIS),
    - maksymalnie 3 skoczków z jednego kraju.
    Rzuca ValueError z czytelnym komunikatem w razie naruszenia reguł.
    """
    norm_starters: List[int] = []
    for raw in starters:
        fc = normalize_fis_code(raw)
        if fc is None:
            raise ValueError("Nieprawidłowy kod FIS w podstawowym składzie.")
        norm_starters.append(fc)

    norm_bench: List[int] = []
    for raw in bench:
        fc = normalize_fis_code(raw)
        if fc is None:
            raise ValueError("Nieprawidłowy kod FIS na ławce rezerwowych.")
        norm_bench.append(fc)

    if len(norm_starters) != PK_STARTERS_COUNT:
        raise ValueError(f"Podstawowy skład musi liczyć dokładnie {PK_STARTERS_COUNT} skoczków.")
    if len(norm_bench) != PK_BENCH_COUNT:
        raise ValueError(f"Ławka rezerwowych musi liczyć dokładnie {PK_BENCH_COUNT} skoczków.")

    combined = norm_starters + norm_bench
    if len(set(combined)) != PK_SQUAD_SIZE:
        raise ValueError("Wszyscy 8 skoczkowie w składzie muszą być unikalni (brak duplikatów).")

    limit_per_country = (
        PK_MAX_PER_COUNTRY
        if max_per_country is None
        else max(1, min(3, int(max_per_country)))
    )
    country_counts: Dict[str, int] = {}
    for fc in combined:
        country = str(country_by_fis.get(fc) or "").strip().upper()
        if not country:
            continue
        country_counts[country] = country_counts.get(country, 0) + 1
        if country_counts[country] > limit_per_country:
            if limit_per_country == 1:
                raise ValueError(
                    f"Przekroczono limit maksymalnie 1 skoczka z jednego kraju ({country})."
                )
            raise ValueError(
                f"Przekroczono limit maksymalnie {limit_per_country} skoczków z jednego kraju ({country})."
            )

    return norm_starters, norm_bench


def calculate_club_gameweek_score(
    starters: List[int],
    bench: List[int],
    captain_fis_code: Optional[int],
    active_bonus: Optional[str],
    points_by_fis: Dict[int, int],
    transfer_penalty: int = 0,
) -> Dict[str, Any]:
    """
    Oblicza punkty klubu PK w pojedynczej kolejce (czysta funkcja deterministyczna):
    - Punktacja 1..30 (brak punktów ujemnych za skoki).
    - Auto-zmiany z ławki od lewej do prawej: rezerwowy (>0 pkt) zastępuje podstawowego (0 pkt),
      każdy rezerwowy maksymalnie 1 raz.
    - Bonus FULL_SQUAD: liczy się cała 8-ka (brak auto-zmian).
    - Bonus CAPTAIN: ×2 punkty wybranego skoczka z podstawowego składu.
    - Kara transferowa (`transfer_penalty`) odejmowana jest od wyniku netto kolejki.
    """
    clean_bonus = str(active_bonus).strip().upper() if active_bonus else None
    if clean_bonus not in PK_ALLOWED_BONUSES:
        clean_bonus = None

    def _pts(fc: int) -> int:
        return max(0, int(points_by_fis.get(fc, 0) or 0))

    raw_starters_pts = sum(_pts(fc) for fc in starters)
    auto_subs: List[Dict[str, int]] = []
    captain_bonus_pts = 0
    bench_pts_counted = 0

    if clean_bonus == PK_BONUS_FULL_SQUAD:
        bench_pts_counted = sum(_pts(fc) for fc in bench)
        gross_pts = raw_starters_pts + bench_pts_counted
        bonus_applied: Optional[str] = PK_BONUS_FULL_SQUAD
    else:
        zero_starters = [fc for fc in starters if _pts(fc) == 0]
        for sub_fc in bench:
            sub_pts = _pts(sub_fc)
            if sub_pts > 0 and zero_starters:
                out_fc = zero_starters.pop(0)
                auto_subs.append({"in_fis": sub_fc, "out_fis": out_fc, "pts": sub_pts})

        auto_subs_pts = sum(sub["pts"] for sub in auto_subs)
        if clean_bonus == PK_BONUS_CAPTAIN and captain_fis_code in starters:
            captain_bonus_pts = _pts(captain_fis_code)

        gross_pts = raw_starters_pts + auto_subs_pts + captain_bonus_pts
        bonus_applied = clean_bonus if clean_bonus in (PK_BONUS_CAPTAIN, PK_BONUS_WILDCARD) else None

    penalty = max(0, int(transfer_penalty or 0))
    final_pts = gross_pts - penalty

    return {
        "raw_starters_pts": raw_starters_pts,
        "auto_subs": auto_subs,
        "bench_pts_counted": bench_pts_counted,
        "captain_bonus_pts": captain_bonus_pts,
        "gross_pts": gross_pts,
        "transfer_penalty": penalty,
        "bonus_applied": bonus_applied,
        "final_pts": final_pts,
    }


def compute_gameweek_points_by_fis(sessions: List[Dict[str, Any]]) -> Dict[int, int]:
    """Sumuje punkty PŚ/PK (100..1, brak punktów ujemnych) dla wszystkich konkursów w kolejce."""
    totals: Dict[int, int] = {}
    for sess in sessions:
        if sess.get("is_cancelled") is True:
            continue
        res_data = sess.get("results_data") or {}
        if res_data.get("is_cancelled") is True:
            continue
        results = res_data.get("results") or []
        if not isinstance(results, list):
            continue
        for row in results:
            if not isinstance(row, dict):
                continue
            fc = normalize_fis_code(row.get("fis_code"))
            if fc is None:
                continue
            norm_rank = _normalize_rank(row.get("rank"), row.get("status"))
            raw_status = str(row.get("status") or "").strip().upper()
            if isinstance(norm_rank, int) and raw_status in {"", "CLASSIFIED"}:
                pts = int(COMPETITION_POINTS.get(norm_rank, 0))
                if pts > 0:
                    totals[fc] = totals.get(fc, 0) + pts
    return totals


async def ensure_clubs_locked_for_gameweek(db, gw_doc: Dict[str, Any]) -> int:
    """
    Tworzy migawkę składu dla klubów utworzonych przed deadline'em danej kolejki,
    jeśli jeszcze jej nie mają (gdy gracz nic nie zmienił, kolejka kopiuje ostatni skład).
    Atomowo rozlicza wykorzystany bonus oraz odnawia 2 darmowe transfery na następną kolejkę.
    """
    if db is None or not gw_doc:
        return 0

    gw_id = str(gw_doc["_id"])
    deadline_utc = parse_utc_datetime(gw_doc.get("deadline_utc"))
    if deadline_utc is None:
        return 0

    now = utc_now()
    if now < deadline_utc:
        return 0

    snap_field = f"locked_snapshot_by_gw.{gw_id}"
    clubs = await db["pk_clubs"].find(
        {
            "created_at": {"$lte": deadline_utc},
            snap_field: {"$exists": False},
        }
    ).to_list(length=5000)

    locked_count = 0
    pk_settings = await get_effective_pk_settings(db)
    for club in clubs:
        active_bonus = club.get("active_bonus")
        if active_bonus not in PK_ALLOWED_BONUSES:
            active_bonus = None

        snap_penalty = (
            0
            if active_bonus == PK_BONUS_WILDCARD
            else max(0, int(club.get("pending_transfer_penalty") or 0))
        )
        snap_extra = (
            0
            if active_bonus == PK_BONUS_WILDCARD
            else max(0, int(club.get("pending_extra_transfers") or 0))
        )

        snapshot = {
            "starters": list(club.get("starters") or []),
            "bench": list(club.get("bench") or []),
            "captain_fis_code": club.get("captain_fis_code"),
            "active_bonus": active_bonus,
            "transfer_penalty": snap_penalty,
            "extra_transfers": snap_extra,
            "locked_at": now,
        }

        remaining_before = int(club.get("free_transfers_available", pk_settings["free_transfers_per_gw"]))
        next_free_transfers = compute_next_gw_free_transfers(pk_settings, remaining_before)

        update_doc: Dict[str, Any] = {
            "$set": {
                snap_field: snapshot,
                "active_bonus": None,
                "free_transfers_available": next_free_transfers,
                "pending_transfer_penalty": 0,
                "pending_extra_transfers": 0,
                "updated_at": now,
            }
        }
        if active_bonus in PK_ALLOWED_BONUSES:
            update_doc["$inc"] = {f"bonuses_used.{active_bonus}": 1}

        res = await db["pk_clubs"].update_one(
            {"_id": club["_id"], snap_field: {"$exists": False}},
            update_doc,
        )
        if res.modified_count > 0:
            locked_count += 1

    return locked_count


async def score_gameweek(db, gw_id: str) -> Dict[str, Any]:
    """
    Rozlicza punkty kolejki PK dla wszystkich uprawnionych klubów i aktualizuje `pk_score_ledger`
    oraz sumy `total_points` / `best_gameweek_points` w `pk_clubs`. Operacja jest w pełni idempotentna.
    """
    if db is None or not gw_id:
        return {"status": "invalid", "scored_clubs": 0}

    clean_gw_id = str(gw_id).strip()
    gw_doc = await db["pk_gameweeks"].find_one({"_id": clean_gw_id})
    if not gw_doc:
        await sync_pk_gameweeks_from_sessions(db)
        gw_doc = await db["pk_gameweeks"].find_one({"_id": clean_gw_id})
    if not gw_doc:
        return {"status": "gameweek_not_found", "gameweek_id": clean_gw_id, "scored_clubs": 0}

    locked_now = await ensure_clubs_locked_for_gameweek(db, gw_doc)

    session_ids = [str(s) for s in (gw_doc.get("session_ids") or []) if s]
    sessions = []
    if session_ids:
        sessions = await db["sessions"].find(
            {"_id": {"$in": session_ids}},
            {"_id": 1, "is_cancelled": 1, "results_status": 1, "results_data": 1},
        ).to_list(length=20)

    points_by_fis = compute_gameweek_points_by_fis(sessions)
    snap_field = f"locked_snapshot_by_gw.{clean_gw_id}"
    clubs = await db["pk_clubs"].find({snap_field: {"$exists": True}}).to_list(length=5000)

    now = utc_now()
    scored_clubs = 0

    for club in clubs:
        snap = (club.get("locked_snapshot_by_gw") or {}).get(clean_gw_id)
        if not isinstance(snap, dict):
            continue

        starters = [fc for fc in (normalize_fis_code(x) for x in (snap.get("starters") or [])) if fc is not None]
        bench = [fc for fc in (normalize_fis_code(x) for x in (snap.get("bench") or [])) if fc is not None]
        captain_fc = normalize_fis_code(snap.get("captain_fis_code"))
        active_bonus = snap.get("active_bonus")
        snap_penalty = (
            0
            if active_bonus == PK_BONUS_WILDCARD
            else max(0, int(snap.get("transfer_penalty") or 0))
        )
        snap_extra = (
            0
            if active_bonus == PK_BONUS_WILDCARD
            else max(0, int(snap.get("extra_transfers") or 0))
        )

        score_res = calculate_club_gameweek_score(
            starters=starters,
            bench=bench,
            captain_fis_code=captain_fc,
            active_bonus=active_bonus,
            points_by_fis=points_by_fis,
            transfer_penalty=snap_penalty,
        )

        club_id_str = str(club["_id"])
        await db["pk_score_ledger"].update_one(
            {"club_id": club_id_str, "gameweek_id": clean_gw_id},
            {
                "$set": {
                    "club_id": club_id_str,
                    "user_id": str(club.get("user_id") or ""),
                    "gameweek_id": clean_gw_id,
                    "raw_starters_pts": score_res["raw_starters_pts"],
                    "auto_subs": score_res["auto_subs"],
                    "captain_bonus_pts": score_res["captain_bonus_pts"],
                    "bench_pts_counted": score_res["bench_pts_counted"],
                    "gross_pts": score_res["gross_pts"],
                    "transfer_penalty": score_res["transfer_penalty"],
                    "extra_transfers": snap_extra,
                    "bonus_applied": score_res["bonus_applied"],
                    "final_pts": score_res["final_pts"],
                    "scored_at": now,
                }
            },
            upsert=True,
        )

        ledger_docs = await db["pk_score_ledger"].find(
            {"club_id": club_id_str},
            {"final_pts": 1},
        ).to_list(length=200)
        total_pts = sum(int(d.get("final_pts") or 0) for d in ledger_docs)
        best_pts = max((int(d.get("final_pts") or 0) for d in ledger_docs), default=0)

        await db["pk_clubs"].update_one(
            {"_id": club["_id"]},
            {
                "$set": {
                    "total_points": total_pts,
                    "best_gameweek_points": best_pts,
                }
            },
        )
        scored_clubs += 1

    non_cancelled_sessions = [
        s
        for s in sessions
        if s.get("is_cancelled") is not True
        and (s.get("results_data") or {}).get("is_cancelled") is not True
    ]
    all_official = bool(non_cancelled_sessions) and all(
        isinstance((s.get("results_data") or {}).get("results"), list)
        and len((s.get("results_data") or {}).get("results") or []) > 0
        and str(s.get("results_status") or "").strip().upper() != "PROVISIONAL"
        for s in non_cancelled_sessions
    )

    price_updates: List[Dict[str, Any]] = []
    missing_price_session_ids: List[str] = []
    prices_ready = True

    if all_official:
        # Bezpiecznik kolejności: transfery (status SCORED) dopiero po aktualizacji cen PK.
        for s in non_cancelled_sessions:
            sid = str(s.get("_id") or "").strip()
            if not sid:
                continue
            existing_ph = await db["pk_price_history"].find_one({"session_id": sid}, {"_id": 1})
            if existing_ph is None:
                p_res = await update_pk_prices_for_session(db, sid)
                price_updates.append(p_res)
                existing_ph = await db["pk_price_history"].find_one({"session_id": sid}, {"_id": 1})
            if existing_ph is None:
                prices_ready = False
                missing_price_session_ids.append(sid)

        if prices_ready:
            await db["pk_gameweeks"].update_one(
                {"_id": clean_gw_id},
                {"$set": {"status": PK_GAMEWEEK_SCORED, "processed_at": now, "all_competitions_finished": True}},
            )
        else:
            logger.warning(
                f"[Fantasy PK] Kolejka {clean_gw_id} pozostaje LOCKED — brak aktualizacji cen dla sesji: {missing_price_session_ids}"
            )

    if all_official and not prices_ready:
        final_status = "prices_pending"
    elif all_official:
        final_status = "scored"
    else:
        final_status = "partial_scored"

    return {
        "status": final_status,
        "gameweek_id": clean_gw_id,
        "locked_clubs": locked_now,
        "scored_clubs": scored_clubs,
        "all_official": all_official,
        "prices_ready": prices_ready,
        "price_updates": price_updates,
        "missing_price_session_ids": missing_price_session_ids,
    }


async def handle_official_coc_competitions(
    db,
    session_ids: List[str],
) -> Dict[str, Any]:
    """
    Hook wywoływany po zapisaniu oficjalnych wyników konkursu COC:
    1. Aktualizuje ceny PK (`update_pk_prices_for_session`)
    2. Synchronizuje kolejki PK i rozlicza punkty odpowiednich kolejek (`score_gameweek`)
    """
    if db is None or not session_ids:
        return {"status": "empty", "prices": [], "gameweeks": []}

    await sync_pk_gameweeks_from_sessions(db)

    price_results: List[Dict[str, Any]] = []
    gw_ids_to_score: List[str] = []
    seen_gws = set()

    for sid in session_ids:
        clean_sid = str(sid).strip()
        if not clean_sid:
            continue
        p_res = await update_pk_prices_for_session(db, clean_sid)
        price_results.append(p_res)

        matching_gws = await db["pk_gameweeks"].find(
            {"session_ids": clean_sid},
            {"_id": 1},
        ).to_list(length=10)
        for gw in matching_gws:
            gid = str(gw["_id"])
            if gid not in seen_gws:
                seen_gws.add(gid)
                gw_ids_to_score.append(gid)

    gw_results: List[Dict[str, Any]] = []
    for gid in gw_ids_to_score:
        gw_results.append(await score_gameweek(db, gid))

    return {
        "status": "ok",
        "prices": price_results,
        "gameweeks": gw_results,
    }
