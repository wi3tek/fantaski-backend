from typing import Any, Dict, Optional

from app.infrastructure.cache import clear_cache
from app.services.fantasy_pk.constants import (
    PK_ALLOWED_BONUSES,
    PK_ALLOWED_MAX_PER_COUNTRY,
    PK_BONUS_LIMITS,
    PK_BONUS_WILDCARD,
    PK_FREE_TRANSFERS_PER_GW,
    PK_MAX_PER_COUNTRY,
    PK_TRANSFER_PENALTY_MAX,
    PK_TRANSFER_PENALTY_MIN,
    PK_TRANSFER_PENALTY_PTS,
    normalize_fis_code,
    utc_now,
)

PK_SETTINGS_DOC_ID = "fantasy_pk_settings"

PK_TRANSFER_POLICIES: Dict[str, Dict[str, Any]] = {
    "1_bank_2": {
        "key": "1_bank_2",
        "free_transfers_per_gw": 1,
        "max_banked_transfers": 2,
        "bank_enabled": True,
    },
    "2_no_bank": {
        "key": "2_no_bank",
        "free_transfers_per_gw": 2,
        "max_banked_transfers": 2,
        "bank_enabled": False,
    },
    "2_bank_3": {
        "key": "2_bank_3",
        "free_transfers_per_gw": 2,
        "max_banked_transfers": 3,
        "bank_enabled": True,
    },
}

DEFAULT_PK_TRANSFER_POLICY = "2_no_bank"

PK_DEADLINE_BASIS_COMPETITION = "COMPETITION"
PK_DEADLINE_BASIS_QUA = "QUA"
PK_DEADLINE_BASES = (PK_DEADLINE_BASIS_COMPETITION, PK_DEADLINE_BASIS_QUA)
DEFAULT_PK_DEADLINE_BASIS = PK_DEADLINE_BASIS_COMPETITION

PK_DEADLINE_OFFSETS = (0, 15, 30, 60)
DEFAULT_PK_DEADLINE_OFFSET_MINUTES = 0


def _normalize_bonus_limits(raw: Optional[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = dict(PK_BONUS_LIMITS)
    if not isinstance(raw, dict):
        return out
    for key in PK_ALLOWED_BONUSES:
        if key not in raw or raw[key] is None:
            continue
        try:
            val = int(raw[key])
        except (TypeError, ValueError):
            continue
        out[key] = max(0, min(50, val))
    return out


def _normalize_policy_key(raw: Optional[str]) -> str:
    key = str(raw or "").strip()
    if key in PK_TRANSFER_POLICIES:
        return key
    return DEFAULT_PK_TRANSFER_POLICY


def _normalize_deadline_basis(raw: Optional[str]) -> str:
    val = str(raw or "").strip().upper()
    if val in PK_DEADLINE_BASES:
        return val
    return DEFAULT_PK_DEADLINE_BASIS


def _normalize_deadline_offset(raw: Any) -> int:
    if raw is None or isinstance(raw, bool):
        return DEFAULT_PK_DEADLINE_OFFSET_MINUTES
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_PK_DEADLINE_OFFSET_MINUTES
    if val in PK_DEADLINE_OFFSETS:
        return val
    return DEFAULT_PK_DEADLINE_OFFSET_MINUTES


def _normalize_max_per_country(raw: Any) -> int:
    if raw is None or isinstance(raw, bool):
        return PK_MAX_PER_COUNTRY
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return PK_MAX_PER_COUNTRY
    if val in PK_ALLOWED_MAX_PER_COUNTRY:
        return val
    return PK_MAX_PER_COUNTRY


def _normalize_transfer_penalty_pts(raw: Any) -> int:
    if raw is None or isinstance(raw, bool):
        return PK_TRANSFER_PENALTY_PTS
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return PK_TRANSFER_PENALTY_PTS
    return max(PK_TRANSFER_PENALTY_MIN, min(PK_TRANSFER_PENALTY_MAX, val))


def compute_next_gw_free_transfers(
    pk_settings: Dict[str, Any],
    remaining_before_lock: int,
) -> int:
    """
    Wylicza liczbę darmowych transferów na kolejny konkurs po zablokowaniu obecnego:
    - `2_no_bank`: zawsze 2 (bez kumulacji)
    - `1_bank_2`: min(2, max(0, pozostałe) + 1)
    - `2_bank_3`: min(3, max(0, pozostałe) + 2)
    """
    per_gw = int(pk_settings.get("free_transfers_per_gw", PK_FREE_TRANSFERS_PER_GW))
    max_bank = int(pk_settings.get("max_banked_transfers", per_gw))
    if not pk_settings.get("bank_enabled"):
        return per_gw
    rem = max(0, int(remaining_before_lock or 0))
    return min(max_bank, rem + per_gw)


async def get_effective_pk_settings(db) -> Dict[str, Any]:
    """Zwraca dynamiczne ustawienia Fantasy PK z `system_events._id = 'fantasy_pk_settings'`."""
    doc: Optional[Dict[str, Any]] = None
    if db is not None:
        doc = await db["system_events"].find_one({"_id": PK_SETTINGS_DOC_ID})

    policy_key = _normalize_policy_key(doc.get("transfer_policy") if doc else None)
    policy = PK_TRANSFER_POLICIES[policy_key]
    bonus_limits = _normalize_bonus_limits(doc.get("bonus_limits") if doc else None)
    deadline_basis = _normalize_deadline_basis(doc.get("deadline_basis") if doc else None)
    deadline_offset_minutes = _normalize_deadline_offset(doc.get("deadline_offset_minutes") if doc else None)
    max_per_country = _normalize_max_per_country(doc.get("max_per_country") if doc else None)
    transfer_penalty_pts = _normalize_transfer_penalty_pts(doc.get("transfer_penalty_pts") if doc else None)

    return {
        "transfer_policy": policy_key,
        "free_transfers_per_gw": int(policy["free_transfers_per_gw"]),
        "max_banked_transfers": int(policy["max_banked_transfers"]),
        "bank_enabled": bool(policy["bank_enabled"]),
        "transfer_penalty_pts": transfer_penalty_pts,
        "bonus_limits": bonus_limits,
        "deadline_basis": deadline_basis,
        "deadline_offset_minutes": deadline_offset_minutes,
        "max_per_country": max_per_country,
        "available_policies": list(PK_TRANSFER_POLICIES.keys()),
        "available_deadline_bases": list(PK_DEADLINE_BASES),
        "available_deadline_offsets": list(PK_DEADLINE_OFFSETS),
        "available_max_per_country": list(PK_ALLOWED_MAX_PER_COUNTRY),
        "updated_at": doc.get("updated_at").isoformat() if doc and hasattr(doc.get("updated_at"), "isoformat") else None,
        "updated_by": doc.get("updated_by") if doc else None,
    }


async def update_pk_settings(
    db,
    *,
    transfer_policy: str,
    bonus_limits: Dict[str, int],
    deadline_basis: Optional[str] = None,
    deadline_offset_minutes: Optional[int] = None,
    max_per_country: Optional[int] = None,
    transfer_penalty_pts: Optional[int] = None,
    updated_by: str = "",
) -> Dict[str, Any]:
    """
    Zapisuje nowe ustawienia Fantasy PK, natychmiast synchronizuje `pk_gameweeks`,
    czyści cache i przelicza dostępne darmowe transfery w `pk_clubs` zgodnie z nową polityką.
    """
    policy_key = _normalize_policy_key(transfer_policy)
    if str(transfer_policy or "").strip() not in PK_TRANSFER_POLICIES:
        raise ValueError(
            f"Nieznana polityka transferów '{transfer_policy}'. Dozwolone: {', '.join(PK_TRANSFER_POLICIES.keys())}."
        )

    current_settings = await get_effective_pk_settings(db)
    if deadline_basis is not None:
        cand_basis = str(deadline_basis).strip().upper()
        if cand_basis not in PK_DEADLINE_BASES:
            raise ValueError(
                f"Nieznana baza deadline'u '{deadline_basis}'. Dozwolone: {', '.join(PK_DEADLINE_BASES)}."
            )
        norm_deadline_basis = cand_basis
    else:
        norm_deadline_basis = current_settings["deadline_basis"]

    if deadline_offset_minutes is not None:
        if isinstance(deadline_offset_minutes, bool):
            raise ValueError(
                f"Nieprawidłowe wyprzedzenie deadline'u '{deadline_offset_minutes}'. Dozwolone: {', '.join(map(str, PK_DEADLINE_OFFSETS))}."
            )
        try:
            cand_offset = int(deadline_offset_minutes)
        except (TypeError, ValueError):
            raise ValueError(
                f"Nieprawidłowe wyprzedzenie deadline'u '{deadline_offset_minutes}'. Dozwolone: {', '.join(map(str, PK_DEADLINE_OFFSETS))}."
            )
        if cand_offset not in PK_DEADLINE_OFFSETS:
            raise ValueError(
                f"Nieprawidłowe wyprzedzenie deadline'u '{deadline_offset_minutes}'. Dozwolone: {', '.join(map(str, PK_DEADLINE_OFFSETS))}."
            )
        norm_deadline_offset = cand_offset
    else:
        norm_deadline_offset = int(current_settings["deadline_offset_minutes"])

    if max_per_country is not None:
        if isinstance(max_per_country, bool):
            raise ValueError(
                f"Nieprawidłowy limit na kraj '{max_per_country}'. Dozwolone: {', '.join(map(str, PK_ALLOWED_MAX_PER_COUNTRY))}."
            )
        try:
            cand_country_limit = int(max_per_country)
        except (TypeError, ValueError):
            raise ValueError(
                f"Nieprawidłowy limit na kraj '{max_per_country}'. Dozwolone: {', '.join(map(str, PK_ALLOWED_MAX_PER_COUNTRY))}."
            )
        if cand_country_limit not in PK_ALLOWED_MAX_PER_COUNTRY:
            raise ValueError(
                f"Nieprawidłowy limit na kraj '{max_per_country}'. Dozwolone: {', '.join(map(str, PK_ALLOWED_MAX_PER_COUNTRY))}."
            )
        norm_max_per_country = cand_country_limit
    else:
        norm_max_per_country = int(current_settings["max_per_country"])

    if transfer_penalty_pts is not None:
        if isinstance(transfer_penalty_pts, bool):
            raise ValueError(
                f"Nieprawidłowa kara za transfer '{transfer_penalty_pts}'. Dozwolone: {PK_TRANSFER_PENALTY_MIN}–{PK_TRANSFER_PENALTY_MAX}."
            )
        try:
            cand_penalty = int(transfer_penalty_pts)
        except (TypeError, ValueError):
            raise ValueError(
                f"Nieprawidłowa kara za transfer '{transfer_penalty_pts}'. Dozwolone: {PK_TRANSFER_PENALTY_MIN}–{PK_TRANSFER_PENALTY_MAX}."
            )
        if cand_penalty < PK_TRANSFER_PENALTY_MIN or cand_penalty > PK_TRANSFER_PENALTY_MAX:
            raise ValueError(
                f"Nieprawidłowa kara za transfer '{transfer_penalty_pts}'. Dozwolone: {PK_TRANSFER_PENALTY_MIN}–{PK_TRANSFER_PENALTY_MAX}."
            )
        norm_transfer_penalty_pts = cand_penalty
    else:
        norm_transfer_penalty_pts = int(current_settings.get("transfer_penalty_pts", PK_TRANSFER_PENALTY_PTS))

    norm_limits = _normalize_bonus_limits(bonus_limits)
    now = utc_now()

    await db["system_events"].update_one(
        {"_id": PK_SETTINGS_DOC_ID},
        {
            "$set": {
                "transfer_policy": policy_key,
                "transfer_penalty_pts": norm_transfer_penalty_pts,
                "bonus_limits": norm_limits,
                "deadline_basis": norm_deadline_basis,
                "deadline_offset_minutes": norm_deadline_offset,
                "max_per_country": norm_max_per_country,
                "updated_at": now,
                "updated_by": str(updated_by or "").strip(),
            }
        },
        upsert=True,
    )

    effective = await get_effective_pk_settings(db)
    per_gw = int(effective["free_transfers_per_gw"])
    max_bank = int(effective["max_banked_transfers"])
    bank_enabled = bool(effective["bank_enabled"])

    # Natychmiast odśwież pk_gameweeks zgodnie z nowym deadline_basis / offsetem
    # oraz zastosuj nową politykę transferów do istniejących klubów
    from app.services.fantasy_pk.gameweek_service import (
        get_editing_window_state,
        sync_pk_gameweeks_from_sessions,
    )

    synced_gws = await sync_pk_gameweeks_from_sessions(db)
    window = await get_editing_window_state(db)
    next_gw = window.get("next_upcoming_gw")
    next_gw_id = str(next_gw["_id"]) if next_gw else None

    clubs = await db["pk_clubs"].find(
        {},
        {
            "_id": 1,
            "starters": 1,
            "bench": 1,
            "active_bonus": 1,
            "free_transfers_available": 1,
            "gw_start_squad_by_gw": 1,
            "gw_free_transfers_start_by_gw": 1,
            "locked_snapshot_by_gw": 1,
        },
    ).to_list(length=5000)

    updated_clubs = 0
    for club in clubs:
        has_played = bool(club.get("locked_snapshot_by_gw"))
        if not has_played:
            new_ft = per_gw
            await db["pk_clubs"].update_one(
                {"_id": club["_id"]},
                {
                    "$set": {
                        "free_transfers_available": new_ft,
                        "pending_extra_transfers": 0,
                        "pending_transfer_penalty": 0,
                        "updated_at": now,
                    }
                },
            )
            updated_clubs += 1
            continue

        cur_codes = [
            fc for fc in (normalize_fis_code(x) for x in (list(club.get("starters") or []) + list(club.get("bench") or [])))
            if fc is not None
        ]
        used_this_gw = 0
        if next_gw_id:
            baseline_raw = (club.get("gw_start_squad_by_gw") or {}).get(next_gw_id)
            if isinstance(baseline_raw, list) and baseline_raw:
                base_codes = [fc for fc in (normalize_fis_code(x) for x in baseline_raw) if fc is not None]
                used_this_gw = len(set(cur_codes) - set(base_codes))

        is_wildcard = str(club.get("active_bonus") or "").strip().upper() == PK_BONUS_WILDCARD

        if bank_enabled:
            stored_ft = int(club.get("free_transfers_available", per_gw))
            # Zachowaj ewentualny bank (do nowego limitu), ale daj przynajmniej per_gw - used
            base_budget = max(per_gw, min(max_bank, stored_ft + used_this_gw))
            new_ft = base_budget if is_wildcard else max(0, min(max_bank, base_budget - used_this_gw))
            extra_transfers = 0 if is_wildcard else max(0, used_this_gw - base_budget)
            set_fields: Dict[str, Any] = {
                "free_transfers_available": new_ft,
                "pending_extra_transfers": extra_transfers,
                "pending_transfer_penalty": extra_transfers * norm_transfer_penalty_pts,
                "updated_at": now,
            }
            if next_gw_id:
                set_fields[f"gw_free_transfers_start_by_gw.{next_gw_id}"] = base_budget
        else:
            new_ft = per_gw if is_wildcard else max(0, per_gw - used_this_gw)
            extra_transfers = 0 if is_wildcard else max(0, used_this_gw - per_gw)
            set_fields = {
                "free_transfers_available": new_ft,
                "pending_extra_transfers": extra_transfers,
                "pending_transfer_penalty": extra_transfers * norm_transfer_penalty_pts,
                "updated_at": now,
            }
            if next_gw_id:
                set_fields[f"gw_free_transfers_start_by_gw.{next_gw_id}"] = per_gw

        await db["pk_clubs"].update_one({"_id": club["_id"]}, {"$set": set_fields})
        updated_clubs += 1

    clear_cache("short")
    clear_cache("medium")
    effective["updated_clubs_count"] = updated_clubs
    effective["synced_gameweeks_count"] = len(synced_gws)
    return effective
