import asyncio
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.auth import get_current_user, get_current_user_optional, require_role
from app.config import settings
from app.infrastructure.limiter import limiter
from app.services.auth_service import Role
from app.services.fantasy_pk.club_service import (
    _serialize_gw,
    get_club_snapshot,
    get_general_standings,
    get_my_club_details,
    get_transfer_market,
    save_my_club,
)
from app.services.fantasy_pk.constants import (
    PK_BENCH_COUNT,
    PK_BONUS_LIMITS,
    PK_BUDGET_START,
    PK_FREE_TRANSFERS_PER_GW,
    PK_MAX_PER_COUNTRY,
    PK_MAX_PRIVATE_LEAGUES_PER_USER,
    PK_PRICE_MAX,
    PK_PRICE_MIN,
    PK_PRICE_STEP,
    PK_SQUAD_SIZE,
    PK_STARTERS_COUNT,
    PK_TRANSFER_PENALTY_MAX,
    PK_TRANSFER_PENALTY_MIN,
    PK_TRANSFER_PENALTY_PTS,
)
from app.services.fantasy_pk.gameweek_service import get_pk_gameweeks
from app.services.fantasy_pk.league_service import (
    create_pk_league,
    get_user_pk_leagues,
    join_pk_league_by_code,
    remove_pk_league_member,
)
from app.services.fantasy_pk.pricing_engine import (
    PricingReplayBusyError,
    acquire_pricing_replay_lock,
    get_pricing_replay_status,
    normalize_replay_seasons_and_tiers,
    release_pricing_replay_lock,
    replay_season_prices,
    replay_seasons_prices,
    seed_pk_prices,
    update_pk_prices_for_session,
)
from app.services.fantasy_pk.scoring_service import ensure_clubs_locked_for_gameweek, score_gameweek
from app.services.fantasy_pk.settings_service import get_effective_pk_settings, update_pk_settings
from app.services.season_utils import get_current_fis_season_code

router = APIRouter(prefix="/fantasy-pk", tags=["Fantasy PK (BETA)"])


def _require_fantasy_pk_enabled() -> None:
    if not settings.FANTASY_PK_ENABLED:
        raise HTTPException(
            status_code=404,
            detail="Moduł Fantasy PK (BETA) jest obecnie wyłączony.",
        )


class SavePkClubRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=40)
    starters: List[int] = Field(..., min_length=4, max_length=4)
    bench: List[int] = Field(..., min_length=4, max_length=4)
    captain_fis_code: Optional[int] = None
    active_bonus: Optional[str] = None
    gameweek_id: Optional[str] = None


class CreatePkLeagueRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=50)


class JoinPkLeagueRequest(BaseModel):
    invite_code: str = Field(..., min_length=6, max_length=8)


class RecalculatePkPricesRequest(BaseModel):
    mode: str = Field(default="seed", description="seed | session")
    session_id: Optional[str] = None
    limit_competitions: int = Field(default=15, ge=10, le=25)
    overwrite_existing: bool = True


class ReplayPkPricesRequest(BaseModel):
    season: Optional[str] = Field(default=None, max_length=12)
    seasons: Optional[List[str]] = None
    tiers: List[str] = Field(default_factory=lambda: ["COC", "WC", "FC"])
    background: bool = False


class UpdatePkSettingsRequest(BaseModel):
    transfer_policy: str = Field(..., description="1_bank_2 | 2_no_bank | 2_bank_3")
    bonus_limits: Dict[str, int] = Field(default_factory=dict)
    deadline_basis: Optional[str] = Field(default=None, description="COMPETITION | QUA")
    deadline_offset_minutes: Optional[int] = Field(default=None, description="0 | 15 | 30 | 60")
    max_per_country: Optional[int] = Field(default=None, description="1 | 2 | 3")
    transfer_penalty_pts: Optional[int] = Field(
        default=None,
        ge=PK_TRANSFER_PENALTY_MIN,
        le=PK_TRANSFER_PENALTY_MAX,
    )


@router.get("/config")
@limiter.limit("120/minute")
async def get_fantasy_pk_config(request: Request):
    """Zwraca stan flagi FANTASY_PK_ENABLED oraz dynamiczne parametry gry."""
    if not settings.FANTASY_PK_ENABLED:
        return {"enabled": False}
    pk_settings = await get_effective_pk_settings(request.app.database)
    return {
        "enabled": True,
        "beta": True,
        "season": get_current_fis_season_code(),
        "competition_mode": "per_competition",
        "budget_start": PK_BUDGET_START,
        "price_min": PK_PRICE_MIN,
        "price_max": PK_PRICE_MAX,
        "price_step": PK_PRICE_STEP,
        "squad_size": PK_SQUAD_SIZE,
        "starters_count": PK_STARTERS_COUNT,
        "bench_count": PK_BENCH_COUNT,
        "max_per_country": int(pk_settings.get("max_per_country", PK_MAX_PER_COUNTRY)),
        "available_max_per_country": pk_settings.get("available_max_per_country", [1, 2, 3]),
        "transfer_policy": pk_settings["transfer_policy"],
        "free_transfers_per_gw": pk_settings["free_transfers_per_gw"],
        "max_banked_transfers": pk_settings["max_banked_transfers"],
        "bank_enabled": pk_settings["bank_enabled"],
        "transfer_penalty_pts": int(pk_settings.get("transfer_penalty_pts", PK_TRANSFER_PENALTY_PTS)),
        "available_transfer_policies": pk_settings["available_policies"],
        "deadline_basis": pk_settings["deadline_basis"],
        "deadline_offset_minutes": pk_settings["deadline_offset_minutes"],
        "available_deadline_bases": pk_settings["available_deadline_bases"],
        "available_deadline_offsets": pk_settings["available_deadline_offsets"],
        "max_private_leagues": PK_MAX_PRIVATE_LEAGUES_PER_USER,
        "bonus_limits": dict(pk_settings["bonus_limits"]),
    }


@router.get("/gameweeks", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("60/minute")
async def get_fantasy_pk_gameweeks(
    request: Request,
    season: Optional[str] = Query(default=None),
    current_user: Optional[dict] = Depends(get_current_user_optional),
):
    """Lista weekendów/kolejek Fantasy PK wraz z deadlinami UTC i statusem."""
    db = request.app.database
    gws = await get_pk_gameweeks(db, season=season)
    for gw in gws:
        if gw.get("status") == "LOCKED":
            await ensure_clubs_locked_for_gameweek(db, gw)

    my_scores_by_gw: dict[str, int] = {}
    if current_user:
        my_club = await db["pk_clubs"].find_one({"user_id": str(current_user["_id"])}, {"_id": 1})
        if my_club:
            ledger = await db["pk_score_ledger"].find(
                {"club_id": str(my_club["_id"])},
                {"gameweek_id": 1, "final_pts": 1},
            ).to_list(length=200)
            my_scores_by_gw = {
                str(item["gameweek_id"]): int(item.get("final_pts") or 0)
                for item in ledger
            }

    serialized = []
    for gw in gws:
        item = _serialize_gw(gw)
        if item["id"] in my_scores_by_gw:
            item["my_points"] = my_scores_by_gw[item["id"]]
        serialized.append(item)

    return {
        "season": str(season or get_current_fis_season_code()),
        "gameweeks": serialized,
    }


@router.get("/transfer-market", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("60/minute")
async def get_fantasy_pk_transfer_market(request: Request):
    """Rynek transferowy PK: wyceny PK, recent_ranks z COC oraz flaga oficjalnej listy startowej PDF."""
    return await get_transfer_market(request.app.database)


@router.get("/my-club", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("60/minute")
async def get_fantasy_pk_my_club(
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    """Zwraca klub Fantasy PK zalogowanego użytkownika oraz historię kolejek."""
    return await get_my_club_details(request.app.database, current_user)


@router.post("/my-club", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("30/minute")
async def upsert_fantasy_pk_my_club(
    request: Request,
    payload: SavePkClubRequest,
    current_user: dict = Depends(get_current_user),
):
    """Tworzy lub aktualizuje skład, kolejność ławki, kapitana i bonus klubu PK przed deadlinem."""
    return await save_my_club(
        request.app.database,
        current_user,
        name=payload.name,
        starters=payload.starters,
        bench=payload.bench,
        captain_fis_code=payload.captain_fis_code,
        active_bonus=payload.active_bonus,
        gameweek_id=payload.gameweek_id,
    )


@router.get("/standings", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("60/minute")
async def get_fantasy_pk_standings(
    request: Request,
    limit: int = Query(default=50, ge=1, le=100),
    skip: int = Query(default=0, ge=0),
    current_user: Optional[dict] = Depends(get_current_user_optional),
):
    """Klasyfikacja generalna Fantasy PK z tie-breakerem (suma pkt -> max kolejka -> wcześniejsza rejestracja)."""
    uid = str(current_user["_id"]) if current_user else None
    return await get_general_standings(
        request.app.database,
        limit=limit,
        skip=skip,
        current_user_id=uid,
    )


@router.get("/clubs/{club_id}/snapshot", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("60/minute")
async def get_fantasy_pk_club_snapshot(
    request: Request,
    club_id: str,
    gameweek_id: Optional[str] = Query(default=None),
):
    """
    Zwraca zablokowany snapshot 4+4, kapitana i użytego bonusu wybranego klubu
    dla zamkniętej/rozliczonej kolejki (LOCKED/SCORED). Nigdy nie ujawnia draftu przed deadlinem.
    """
    return await get_club_snapshot(
        request.app.database,
        club_id,
        gameweek_id=gameweek_id,
    )


@router.get("/leagues", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("60/minute")
async def get_fantasy_pk_leagues(
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    """Lista lig prywatnych Fantasy PK, do których należy lub które utworzył użytkownik."""
    return await get_user_pk_leagues(request.app.database, current_user)


@router.post("/leagues", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("15/minute")
async def create_fantasy_pk_league(
    request: Request,
    payload: CreatePkLeagueRequest,
    current_user: dict = Depends(get_current_user),
):
    """Tworzy nową ligę prywatną Fantasy PK z unikalnym kodem zaproszenia (limit 3 na użytkownika)."""
    return await create_pk_league(request.app.database, current_user, payload.name)


@router.post("/leagues/join", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("20/minute")
async def join_fantasy_pk_league(
    request: Request,
    payload: JoinPkLeagueRequest,
    current_user: dict = Depends(get_current_user),
):
    """Dołącza do ligi prywatnej Fantasy PK na podstawie kodu zaproszenia."""
    return await join_pk_league_by_code(request.app.database, current_user, payload.invite_code)


@router.delete("/leagues/{league_id}/members/{user_id}", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("20/minute")
async def delete_fantasy_pk_league_member(
    request: Request,
    league_id: str,
    user_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Usuwa członka z ligi prywatnej PK (wyłącznie twórca/admin ligi)."""
    return await remove_pk_league_member(request.app.database, current_user, league_id, user_id)


@router.post("/admin/recalculate-prices", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("10/minute")
async def admin_recalculate_pk_prices(
    request: Request,
    payload: Optional[RecalculatePkPricesRequest] = None,
    _admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Endpoint ADMIN do zasiania lub przeliczenia cen Fantasy PK."""
    db = request.app.database
    req = payload or RecalculatePkPricesRequest()
    if req.mode.strip().lower() == "session":
        if not req.session_id:
            raise HTTPException(status_code=400, detail="Tryb 'session' wymaga podania session_id.")
        return await update_pk_prices_for_session(db, req.session_id)
    return await seed_pk_prices(
        db,
        limit_competitions=req.limit_competitions,
        overwrite_existing=req.overwrite_existing,
    )


@router.get("/admin/replay-prices/status")
@limiter.limit("60/minute")
async def admin_replay_pk_prices_status(
    request: Request,
    _admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Zwraca bieżący stan blokady DB oraz postęp odtwarzania cen FantaSKI."""
    return await get_pricing_replay_status(request.app.database)


@router.post("/admin/replay-prices")
@limiter.limit("5/minute")
async def admin_replay_pk_prices(
    request: Request,
    payload: Optional[ReplayPkPricesRequest] = None,
    _admin: dict = Depends(require_role(Role.ADMIN)),
):
    """
    Endpoint ADMIN do pełnego chronologicznego odtworzenia (replay/backfill) cen
    dla wskazanych sezonów (domyślnie poprzedni i bieżący, np. 2026 i 2027) i cykli WC/COC/FC
    pod atomowym lockiem w MongoDB (`system_events`), bez naruszania klubów PK ani ESM.
    """
    db = request.app.database
    req = payload or ReplayPkPricesRequest()
    try:
        seasons_arg = req.seasons or ([req.season] if req.season else None)
        if req.background:
            target_seasons, normalized_tiers = normalize_replay_seasons_and_tiers(seasons_arg, req.tiers)
            owner = str(_admin.get("email") or _admin.get("_id") or "admin")
            acquired = await acquire_pricing_replay_lock(
                db,
                owner=owner,
                seasons=target_seasons,
                tiers=normalized_tiers,
            )
            if not acquired:
                raise HTTPException(
                    status_code=409,
                    detail="Przeliczanie cen jest już w toku w bazie danych.",
                )

            async def _run_bg():
                try:
                    await replay_seasons_prices(
                        db,
                        seasons=target_seasons,
                        tiers=normalized_tiers,
                        owner=owner,
                        _already_locked=True,
                    )
                except Exception as exc:
                    await release_pricing_replay_lock(
                        db,
                        status="failed",
                        message=str(exc)[:300],
                        error=str(exc)[:300],
                    )

            asyncio.create_task(_run_bg())
            return await get_pricing_replay_status(db)

        if req.seasons:
            return await replay_seasons_prices(
                db,
                seasons=req.seasons,
                tiers=req.tiers,
            )
        if req.season:
            return await replay_season_prices(
                db,
                season=req.season,
                tiers=req.tiers,
            )
        return await replay_seasons_prices(
            db,
            seasons=None,
            tiers=req.tiers,
        )
    except PricingReplayBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/admin/score-gameweek/{gw_id}", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("15/minute")
async def admin_score_pk_gameweek(
    request: Request,
    gw_id: str,
    _admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Endpoint ADMIN do ręcznego rozliczenia / przeliczenia punktów wybranej kolejki PK."""
    res = await score_gameweek(request.app.database, gw_id)
    if res.get("status") == "gameweek_not_found":
        raise HTTPException(status_code=404, detail=f"Nie znaleziono kolejki PK: {gw_id}")
    return res


@router.get("/admin/settings", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("30/minute")
async def admin_get_pk_settings(
    request: Request,
    _admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Zwraca aktualne opcje Fantasy PK (tryb transferów i limity bonusów)."""
    return await get_effective_pk_settings(request.app.database)


@router.put("/admin/settings", dependencies=[Depends(_require_fantasy_pk_enabled)])
@limiter.limit("20/minute")
async def admin_update_pk_settings(
    request: Request,
    payload: UpdatePkSettingsRequest,
    admin: dict = Depends(require_role(Role.ADMIN)),
):
    """Aktualizuje opcje Fantasy PK i natychmiast stosuje je w aktywnych klubach."""
    try:
        return await update_pk_settings(
            request.app.database,
            transfer_policy=payload.transfer_policy,
            bonus_limits=payload.bonus_limits,
            deadline_basis=payload.deadline_basis,
            deadline_offset_minutes=payload.deadline_offset_minutes,
            max_per_country=payload.max_per_country,
            transfer_penalty_pts=payload.transfer_penalty_pts,
            updated_by=str(admin.get("email") or admin.get("_id") or ""),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
