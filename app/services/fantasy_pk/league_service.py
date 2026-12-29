import datetime
import secrets
from typing import Any, Dict, List, Optional

from bson import ObjectId
from fastapi import HTTPException

from app.services.fantasy_pk.constants import (
    PK_LEAGUE_NAME_MAX_LEN,
    PK_LEAGUE_NAME_MIN_LEN,
    PK_MAX_PRIVATE_LEAGUES_PER_USER,
    utc_now,
)

_INVITE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _serialize_dt(val: Any) -> Optional[str]:
    if isinstance(val, datetime.datetime):
        if val.tzinfo is None:
            val = val.replace(tzinfo=datetime.timezone.utc)
        return val.isoformat()
    return str(val) if val is not None else None


async def generate_unique_pk_invite_code(db, length: int = 7) -> str:
    """Generuje unikalny 7-znakowy kod zaproszenia do ligi prywatnej PK."""
    safe_len = max(6, min(8, int(length)))
    for _ in range(30):
        code = "".join(secrets.choice(_INVITE_ALPHABET) for _ in range(safe_len))
        exists = await db["pk_leagues"].find_one({"invite_code": code}, {"_id": 1})
        if not exists:
            return code
    return "".join(secrets.choice(_INVITE_ALPHABET) for _ in range(safe_len))


async def _serialize_league_with_standings(db, league: Dict[str, Any]) -> Dict[str, Any]:
    members = list(league.get("members") or [])
    user_ids = [str(m.get("user_id") or "") for m in members if m.get("user_id")]

    clubs = (
        await db["pk_clubs"]
        .find(
            {"user_id": {"$in": user_ids}},
            {
                "_id": 1,
                "user_id": 1,
                "name": 1,
                "total_points": 1,
                "best_gameweek_points": 1,
                "created_at": 1,
                "locked_snapshot_by_gw": 1,
                "effective_from_gameweek": 1,
            },
        )
        .to_list(length=500)
        if user_ids
        else []
    )
    club_by_uid = {str(c["user_id"]): c for c in clubs}

    user_oids = []
    for uid in user_ids:
        try:
            user_oids.append(ObjectId(uid))
        except Exception:
            pass
    users = (
        await db["users"].find({"_id": {"$in": user_oids}}, {"_id": 1, "name": 1}).to_list(length=len(user_oids))
        if user_oids
        else []
    )
    user_name_by_id = {str(u["_id"]): str(u.get("name") or "Gracz") for u in users}

    enriched_members: List[Dict[str, Any]] = []
    for m in members:
        uid = str(m.get("user_id") or "")
        club = club_by_uid.get(uid) or {}
        club_created = club.get("created_at") or datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)
        if isinstance(club_created, datetime.datetime) and club_created.tzinfo is None:
            club_created = club_created.replace(tzinfo=datetime.timezone.utc)
        enriched_members.append({
            "user_id": uid,
            "owner_name": user_name_by_id.get(uid, "Gracz"),
            "club_id": str(club.get("_id") or m.get("club_id") or ""),
            "club_name": str(club.get("name") or "Klub PK"),
            "total_points": int(club.get("total_points") or 0),
            "best_gameweek_points": int(club.get("best_gameweek_points") or 0),
            "has_played_gameweek": bool(club.get("locked_snapshot_by_gw")),
            "effective_from_gameweek": club.get("effective_from_gameweek"),
            "joined_at": _serialize_dt(m.get("joined_at")),
            "_sort_created": club_created,
        })

    # Tie-breaker: suma pkt (desc) -> najwyższy wynik w pojedynczej kolejce (desc) -> wcześniejsza data założenia klubu (asc)
    enriched_members.sort(
        key=lambda item: (-item["total_points"], -item["best_gameweek_points"], item["_sort_created"])
    )
    for idx, item in enumerate(enriched_members, start=1):
        item.pop("_sort_created", None)
        item["rank"] = idx

    return {
        "id": str(league["_id"]),
        "name": str(league.get("name") or ""),
        "invite_code": str(league.get("invite_code") or ""),
        "creator_id": str(league.get("creator_id") or ""),
        "members_count": len(enriched_members),
        "members": enriched_members,
        "created_at": _serialize_dt(league.get("created_at")),
    }


async def get_user_pk_leagues(db, current_user: Dict[str, Any]) -> Dict[str, Any]:
    uid = str(current_user["_id"])
    leagues = await (
        db["pk_leagues"]
        .find({"$or": [{"members.user_id": uid}, {"creator_id": uid}]})
        .sort("created_at", -1)
        .to_list(length=50)
    )
    created_count = sum(1 for lg in leagues if str(lg.get("creator_id") or "") == uid)
    serialized = [await _serialize_league_with_standings(db, lg) for lg in leagues]
    return {
        "created_count": created_count,
        "max_created_leagues": PK_MAX_PRIVATE_LEAGUES_PER_USER,
        "leagues": serialized,
    }


async def create_pk_league(db, current_user: Dict[str, Any], name: str) -> Dict[str, Any]:
    uid = str(current_user["_id"])
    clean_name = " ".join(str(name or "").strip().split())
    if len(clean_name) < PK_LEAGUE_NAME_MIN_LEN or len(clean_name) > PK_LEAGUE_NAME_MAX_LEN:
        raise HTTPException(
            status_code=400,
            detail=f"Nazwa ligi musi mieć od {PK_LEAGUE_NAME_MIN_LEN} do {PK_LEAGUE_NAME_MAX_LEN} znaków.",
        )

    club = await db["pk_clubs"].find_one({"user_id": uid}, {"_id": 1})
    if not club:
        raise HTTPException(
            status_code=400,
            detail="Najpierw utwórz swój klub Fantasy PK, aby założyć ligę prywatną.",
        )

    created_count = await db["pk_leagues"].count_documents({"creator_id": uid})
    if created_count >= PK_MAX_PRIVATE_LEAGUES_PER_USER:
        raise HTTPException(
            status_code=400,
            detail=f"Możesz utworzyć maksymalnie {PK_MAX_PRIVATE_LEAGUES_PER_USER} ligi prywatne Fantasy PK.",
        )

    invite_code = await generate_unique_pk_invite_code(db)
    now = utc_now()
    league_doc = {
        "name": clean_name,
        "invite_code": invite_code,
        "creator_id": uid,
        "members": [
            {
                "user_id": uid,
                "club_id": str(club["_id"]),
                "joined_at": now,
            }
        ],
        "created_at": now,
    }
    res = await db["pk_leagues"].insert_one(league_doc)
    league_doc["_id"] = res.inserted_id
    return await _serialize_league_with_standings(db, league_doc)


async def join_pk_league_by_code(db, current_user: Dict[str, Any], invite_code: str) -> Dict[str, Any]:
    uid = str(current_user["_id"])
    clean_code = str(invite_code or "").strip().upper()
    if len(clean_code) < 6 or len(clean_code) > 8:
        raise HTTPException(status_code=400, detail="Nieprawidłowy format kodu zaproszenia (6–8 znaków).")

    club = await db["pk_clubs"].find_one({"user_id": uid}, {"_id": 1})
    if not club:
        raise HTTPException(
            status_code=400,
            detail="Najpierw utwórz swój klub Fantasy PK, aby dołączyć do ligi prywatnej.",
        )

    league = await db["pk_leagues"].find_one({"invite_code": clean_code})
    if not league:
        raise HTTPException(status_code=404, detail="Nie znaleziono ligi prywatnej o podanym kodzie.")

    already_member = any(str(m.get("user_id") or "") == uid for m in (league.get("members") or []))
    if not already_member:
        now = utc_now()
        await db["pk_leagues"].update_one(
            {"_id": league["_id"], "members.user_id": {"$ne": uid}},
            {
                "$push": {
                    "members": {
                        "user_id": uid,
                        "club_id": str(club["_id"]),
                        "joined_at": now,
                    }
                }
            },
        )
        league = await db["pk_leagues"].find_one({"_id": league["_id"]})

    return await _serialize_league_with_standings(db, league)


async def remove_pk_league_member(
    db,
    current_user: Dict[str, Any],
    league_id: str,
    target_user_id: str,
) -> Dict[str, Any]:
    uid = str(current_user["_id"])
    clean_target_uid = str(target_user_id or "").strip()
    try:
        oid = ObjectId(str(league_id).strip())
    except Exception:
        raise HTTPException(status_code=400, detail="Nieprawidłowy identyfikator ligi.")

    league = await db["pk_leagues"].find_one({"_id": oid})
    if not league:
        raise HTTPException(status_code=404, detail="Nie znaleziono ligi prywatnej.")

    if str(league.get("creator_id") or "") != uid:
        raise HTTPException(status_code=403, detail="Tylko założyciel ligi może usuwać uczestników.")

    if clean_target_uid == uid:
        raise HTTPException(status_code=400, detail="Założyciel ligi nie może usunąć samego siebie.")

    res = await db["pk_leagues"].update_one(
        {"_id": oid},
        {"$pull": {"members": {"user_id": clean_target_uid}}},
    )
    if res.modified_count == 0:
        raise HTTPException(status_code=404, detail="Wskazany gracz nie należy do tej ligi.")

    updated = await db["pk_leagues"].find_one({"_id": oid})
    return await _serialize_league_with_standings(db, updated)
