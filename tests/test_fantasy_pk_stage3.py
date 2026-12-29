import datetime
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bson import ObjectId
from fastapi import HTTPException
from starlette.requests import Request

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("APP_ENV", "test")

from app.controller.fantasy_pk_controller import (
    UpdatePkSettingsRequest,
    admin_update_pk_settings,
    get_fantasy_pk_config,
)
from app.services.fantasy_pk.club_service import (
    get_club_snapshot,
    get_my_club_details,
    save_my_club,
)
from app.services.fantasy_pk.constants import (
    PK_GAMEWEEK_LOCKED,
    PK_GAMEWEEK_SCORED,
    PK_GAMEWEEK_UPCOMING,
)
from app.services.fantasy_pk.gameweek_service import (
    get_editing_window_state,
    sync_pk_gameweeks_from_sessions,
)
from app.services.fantasy_pk.league_service import get_user_pk_leagues
from app.services.fantasy_pk.scoring_service import score_gameweek
from app.services.fantasy_pk.settings_service import (
    get_effective_pk_settings,
    update_pk_settings,
)


def _get_nested(doc: Dict[str, Any], dotted: str) -> Any:
    cur: Any = doc
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _has_nested(doc: Dict[str, Any], dotted: str) -> bool:
    cur: Any = doc
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    return True


def _set_nested(doc: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = doc
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _match_value(val: Any, cond: Any) -> bool:
    if isinstance(cond, dict):
        for op, expected in cond.items():
            if op == "$in":
                if isinstance(val, list):
                    if not any(v in expected for v in val):
                        return False
                elif val not in expected:
                    return False
            elif op == "$ne":
                if val == expected:
                    return False
            elif op == "$lte":
                if val is None or not (val <= expected):
                    return False
            elif op == "$lt":
                if val is None or not (val < expected):
                    return False
            elif op == "$gte":
                if val is None or not (val >= expected):
                    return False
            elif op == "$gt":
                if val is None or not (val > expected):
                    return False
            elif op == "$exists":
                continue
            elif op == "$not":
                if isinstance(expected, dict) and "$regex" in expected:
                    import re

                    flags = re.IGNORECASE if "i" in str(expected.get("$options") or "") else 0
                    if val is not None and re.search(expected["$regex"], str(val), flags):
                        return False
            else:
                return False
        return True
    if isinstance(val, list):
        return cond in val
    return val == cond


def _matches_query(doc: Dict[str, Any], query: Optional[Dict[str, Any]]) -> bool:
    if not query:
        return True
    for k, cond in query.items():
        if k == "$or" and isinstance(cond, list):
            if not any(_matches_query(doc, branch) for branch in cond):
                return False
            continue
        if isinstance(cond, dict) and "$exists" in cond:
            exists = _has_nested(doc, k)
            if exists != bool(cond["$exists"]):
                return False
            rest = {op: v for op, v in cond.items() if op != "$exists"}
            if rest and not _match_value(_get_nested(doc, k), rest):
                return False
        else:
            if not _match_value(_get_nested(doc, k), cond):
                return False
    return True


class _FakeInsertOneResult:
    def __init__(self, inserted_id: Any):
        self.inserted_id = inserted_id


class _FakeUpdateResult:
    def __init__(self, modified_count: int):
        self.modified_count = modified_count


class _FakeDeleteResult:
    def __init__(self, deleted_count: int):
        self.deleted_count = deleted_count


class _FakeCursor:
    def __init__(self, docs: List[Dict[str, Any]]):
        self._docs = list(docs)

    def sort(self, spec, direction: Optional[int] = None):
        if isinstance(spec, str):
            pairs = [(spec, 1 if direction is None else direction)]
        else:
            pairs = list(spec)
        for field, dir_val in reversed(pairs):
            reverse = dir_val < 0
            self._docs.sort(
                key=lambda d: (d.get(field) is None, str(d.get(field) or "")),
                reverse=reverse,
            )
        return self

    def skip(self, n: int):
        self._docs = self._docs[n:]
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length: int = 1000) -> List[Dict[str, Any]]:
        return [dict(d) for d in self._docs[:length]]


class _FakeCollection:
    def __init__(self, initial: Optional[List[Dict[str, Any]]] = None):
        self.docs: List[Dict[str, Any]] = [dict(d) for d in (initial or [])]

    def find(self, query: Optional[Dict[str, Any]] = None, projection: Optional[Dict[str, Any]] = None):
        matched = [d for d in self.docs if _matches_query(d, query)]
        return _FakeCursor(matched)

    async def find_one(
        self,
        query: Optional[Dict[str, Any]] = None,
        projection: Optional[Dict[str, Any]] = None,
        sort: Optional[List[Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        matched = [d for d in self.docs if _matches_query(d, query)]
        if sort:
            for field, direction in reversed(sort):
                matched.sort(
                    key=lambda d: (d.get(field) is None, d.get(field)),
                    reverse=(direction < 0),
                )
        return dict(matched[0]) if matched else None

    async def count_documents(self, query: Optional[Dict[str, Any]] = None, limit: int = 0) -> int:
        matched = [d for d in self.docs if _matches_query(d, query)]
        if limit > 0:
            return min(len(matched), limit)
        return len(matched)

    async def distinct(self, field: str, query: Optional[Dict[str, Any]] = None) -> List[Any]:
        matched = [d for d in self.docs if _matches_query(d, query)]
        vals: List[Any] = []
        seen = set()
        for d in matched:
            val = _get_nested(d, field)
            if val is not None and val not in seen:
                seen.add(val)
                vals.append(val)
        return vals

    async def insert_one(self, doc: Dict[str, Any]) -> _FakeInsertOneResult:
        copy_doc = dict(doc)
        if "_id" not in copy_doc:
            copy_doc["_id"] = ObjectId()
        self.docs.append(copy_doc)
        return _FakeInsertOneResult(copy_doc["_id"])

    async def insert_many(self, docs: List[Dict[str, Any]], ordered: bool = False) -> None:
        for d in docs:
            await self.insert_one(d)

    async def update_one(
        self,
        query: Dict[str, Any],
        update: Dict[str, Any],
        upsert: bool = False,
    ) -> _FakeUpdateResult:
        for d in self.docs:
            if _matches_query(d, query):
                if "$set" in update:
                    for k, v in update["$set"].items():
                        _set_nested(d, k, v)
                if "$inc" in update:
                    for k, v in update["$inc"].items():
                        cur = _get_nested(d, k) or 0
                        _set_nested(d, k, cur + v)
                if "$push" in update:
                    for k, v in update["$push"].items():
                        cur = _get_nested(d, k)
                        if not isinstance(cur, list):
                            cur = []
                        cur.append(v)
                        _set_nested(d, k, cur)
                return _FakeUpdateResult(1)
        if upsert:
            new_doc: Dict[str, Any] = {}
            for k, v in query.items():
                if not isinstance(v, dict):
                    _set_nested(new_doc, k, v)
            if "$set" in update:
                for k, v in update["$set"].items():
                    _set_nested(new_doc, k, v)
            if "_id" not in new_doc:
                new_doc["_id"] = ObjectId()
            self.docs.append(new_doc)
            return _FakeUpdateResult(1)
        return _FakeUpdateResult(0)

    async def delete_many(self, query: Dict[str, Any]) -> _FakeDeleteResult:
        before = len(self.docs)
        self.docs = [d for d in self.docs if not _matches_query(d, query)]
        return _FakeDeleteResult(before - len(self.docs))

    async def bulk_write(self, ops: List[Any], ordered: bool = False) -> None:
        for op in ops:
            await self.update_one(op._filter, op._doc, upsert=bool(op._upsert))


class _FakeDB:
    def __init__(self):
        self._cols: Dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        if name not in self._cols:
            self._cols[name] = _FakeCollection()
        return self._cols[name]


def _make_session(
    sid: str,
    event_id: str,
    place: str,
    date_str: str,
    time_str: str = "12:00",
    session_type: str = "COMPETITION",
    results_status: str = "",
    results: Optional[List[Dict[str, Any]]] = None,
    season: str = "2027",
) -> Dict[str, Any]:
    return {
        "_id": sid,
        "season": season,
        "category_code": "COC",
        "session_type": session_type,
        "type": "IND",
        "gender": "M",
        "event_id": event_id,
        "event_place": place,
        "event_country": "SUI",
        "date": date_str,
        "time": time_str,
        "title": f"{place} {session_type}",
        "is_cancelled": False,
        "results_status": results_status,
        "results_data": {"results": results if results is not None else []},
    }


async def _seed_market_athletes(db: _FakeDB, count: int = 16) -> None:
    countries = ["POL", "AUT", "NOR", "GER", "SUI", "JPN"]
    for i in range(count):
        fc = 1001 + i
        cc = countries[i % len(countries)]
        await db["athletes"].insert_one({
            "fis_code": fc,
            "full_name": f"Athlete {fc}",
            "country_code": cc,
            "status": "Active",
            "isDisabled": False,
        })
        await db["pk_athletes_prices"].insert_one({
            "_id": fc,
            "fis_code": fc,
            "full_name": f"Athlete {fc}",
            "country_code": cc,
            "price": 0.4,
            "previous_price": 0.4,
            "price_delta": 0.0,
            "wc_bonus_flag": False,
        })


def _make_fake_request(db: _FakeDB) -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/fantasy-pk/config",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "app": SimpleNamespace(database=db),
    }
    return Request(scope)


class TestFantasyPkStage3JoinAndTransferLock(unittest.IsolatedAsyncioTestCase):
    async def test_new_club_can_join_during_locked_gameweek_and_existing_club_is_blocked_until_prices_recalculated(self):
        db = _FakeDB()
        await _seed_market_athletes(db, 16)

        now = datetime.datetime.now(datetime.timezone.utc)
        locked_date = (now - datetime.timedelta(days=1)).date().isoformat()
        upcoming_date = (now + datetime.timedelta(days=7)).date().isoformat()

        await db["sessions"].insert_many([
            _make_session("S_ENGELBERG_1", "engelberg_2027", "Engelberg", locked_date, time_str="14:00"),
            _make_session("S_ZAKOPANE_1", "zakopane_2027", "Zakopane", upcoming_date, time_str="14:00"),
        ])

        existing_user = {"_id": ObjectId(), "name": "Existing Player"}
        new_user = {"_id": ObjectId(), "name": "New Player"}
        await db["users"].insert_many([existing_user, new_user])

        # Existing club created BEFORE Engelberg deadline
        await db["pk_clubs"].insert_one({
            "_id": ObjectId(),
            "user_id": str(existing_user["_id"]),
            "name": "Existing Eagles",
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1005, 1006, 1007, 1008],
            "captain_fis_code": 1001,
            "active_bonus": None,
            "bonuses_used": {"FULL_SQUAD": 0, "CAPTAIN": 0, "WILDCARD": 0},
            "free_transfers_available": 2,
            "bank_balance": 0.8,
            "total_points": 0,
            "best_gameweek_points": 0,
            "created_at": now - datetime.timedelta(days=3),
            "updated_at": now - datetime.timedelta(days=3),
            "locked_snapshot_by_gw": {},
        })

        with (
            patch("app.services.fantasy_pk.gameweek_service.ensure_coc_calendar_seeded_if_empty", new=AsyncMock()),
            patch("app.services.fantasy_pk.gameweek_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.fetch_recent_form_map", new=AsyncMock(return_value={})),
            patch("app.services.fantasy_pk.club_service.detect_start_list_fis_codes_for_event", new=AsyncMock(return_value=(set(), ""))),
        ):
            # 1) New user checks /my-club during locked Engelberg
            new_details = await get_my_club_details(db, new_user)
            self.assertFalse(new_details["has_club"])
            self.assertTrue(new_details["is_locked"])
            self.assertTrue(new_details["can_create_club"])
            self.assertTrue(new_details["can_edit_club"])
            self.assertTrue(new_details["prices_pending_for_locked_gw"])
            self.assertEqual(new_details["active_locked_gameweek"]["id"], "2027_S_ENGELBERG_1")
            self.assertEqual(new_details["next_gameweek"]["id"], "2027_S_ZAKOPANE_1")

            # 2) New user creates club passing next_gameweek.id (the frontend bug fix!)
            created = await save_my_club(
                db,
                new_user,
                name="Late Joiners",
                starters=[1001, 1002, 1003, 1004],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1001,
                gameweek_id="2027_S_ZAKOPANE_1",
            )
            self.assertTrue(created["has_club"])
            self.assertFalse(created["can_create_club"])
            self.assertTrue(created["can_edit_club"])
            self.assertEqual(created["club"]["effective_from_gameweek"], "2027_S_ZAKOPANE_1")

            # New club can also edit its upcoming squad while Engelberg is still locked
            edited_new = await save_my_club(
                db,
                new_user,
                name="Late Joiners",
                starters=[1009, 1002, 1003, 1004],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1009,
                gameweek_id="2027_S_ZAKOPANE_1",
            )
            self.assertEqual(edited_new["club"]["starters"][0], 1009)

            # Passing locked or wrong gameweek_id is rejected
            with self.assertRaises(HTTPException) as bad_gw_ctx:
                await save_my_club(
                    db,
                    new_user,
                    name="Late Joiners",
                    starters=[1009, 1002, 1003, 1004],
                    bench=[1005, 1006, 1007, 1008],
                    gameweek_id="2027_S_ENGELBERG_1",
                )
            self.assertEqual(bad_gw_ctx.exception.status_code, 409)

            # 3) Existing user CANNOT make transfers during locked Engelberg
            ex_details = await get_my_club_details(db, existing_user)
            self.assertTrue(ex_details["has_club"])
            self.assertFalse(ex_details["can_create_club"])
            self.assertFalse(ex_details["can_edit_club"])
            self.assertTrue(ex_details["prices_pending_for_locked_gw"])

            with self.assertRaises(HTTPException) as ex_ctx:
                await save_my_club(
                    db,
                    existing_user,
                    name="Existing Eagles",
                    starters=[1010, 1002, 1003, 1004],
                    bench=[1005, 1006, 1007, 1008],
                    captain_fis_code=1010,
                    gameweek_id="2027_S_ZAKOPANE_1",
                )
            self.assertEqual(ex_ctx.exception.status_code, 409)

            # 4) Official results arrive, but PK price recalculation fails -> STILL locked!
            await db["sessions"].update_one(
                {"_id": "S_ENGELBERG_1"},
                {
                    "$set": {
                        "results_status": "OFFICIAL",
                        "results_data": {"results": [{"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"}]},
                    }
                },
            )
            with patch(
                "app.services.fantasy_pk.scoring_service.update_pk_prices_for_session",
                new=AsyncMock(return_value={"status": "error"}),
            ):
                score_pending = await score_gameweek(db, "2027_S_ENGELBERG_1")
            self.assertEqual(score_pending["status"], "prices_pending")

            ex_details_pending = await get_my_club_details(db, existing_user)
            self.assertFalse(ex_details_pending["can_edit_club"])
            self.assertTrue(ex_details_pending["prices_pending_for_locked_gw"])
            with self.assertRaises(HTTPException) as ex_pending_ctx:
                await save_my_club(
                    db,
                    existing_user,
                    name="Existing Eagles",
                    starters=[1010, 1002, 1003, 1004],
                    bench=[1005, 1006, 1007, 1008],
                    gameweek_id="2027_S_ZAKOPANE_1",
                )
            self.assertEqual(ex_pending_ctx.exception.status_code, 409)

            # 5) Prices recalculated & gameweek scored -> existing club gets points, late joiner gets 0, transfers unlock!
            async def _ok_prices(target_db, session_id: str):
                await target_db["pk_price_history"].insert_one({"session_id": session_id, "fis_code": 1001})
                return {"status": "updated", "session_id": session_id, "updated_count": 1}

            with patch(
                "app.services.fantasy_pk.scoring_service.update_pk_prices_for_session",
                new=AsyncMock(side_effect=_ok_prices),
            ):
                score_done = await score_gameweek(db, "2027_S_ENGELBERG_1")
            self.assertEqual(score_done["status"], "scored")
            self.assertEqual(score_done["scored_clubs"], 1)  # Only existing club!

            ex_after = await get_my_club_details(db, existing_user)
            self.assertTrue(ex_after["can_edit_club"])
            self.assertFalse(ex_after["prices_pending_for_locked_gw"])
            self.assertEqual(ex_after["club"]["total_points"], 100)

            new_after = await get_my_club_details(db, new_user)
            self.assertEqual(new_after["club"]["total_points"], 0)
            self.assertEqual(len(new_after["history"]), 0)

            # Existing club can now transfer for Zakopane
            transferred = await save_my_club(
                db,
                existing_user,
                name="Existing Eagles",
                starters=[1010, 1002, 1003, 1004],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1010,
                gameweek_id="2027_S_ZAKOPANE_1",
            )
            self.assertEqual(transferred["club"]["starters"][0], 1010)
            self.assertEqual(transferred["club"]["free_transfers_available"], 1)

    async def test_no_upcoming_gameweek_blocks_club_creation(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        past_date = (now - datetime.timedelta(days=1)).date().isoformat()
        await db["sessions"].insert_one(
            _make_session("S_LAST", "last_2027", "Planica", past_date, time_str="12:00")
        )
        await db["pk_clubs"].insert_one({
            "_id": ObjectId(),
            "user_id": str(ObjectId()),
            "created_at": now - datetime.timedelta(days=3),
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1005, 1006, 1007, 1008],
        })
        fresh_user = {"_id": ObjectId(), "name": "Too Late"}
        with (
            patch("app.services.fantasy_pk.gameweek_service.ensure_coc_calendar_seeded_if_empty", new=AsyncMock()),
            patch("app.services.fantasy_pk.gameweek_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
        ):
            details = await get_my_club_details(db, fresh_user)
            self.assertFalse(details["can_create_club"])
            self.assertFalse(details["can_edit_club"])
            self.assertIsNone(details["next_gameweek"])


class TestFantasyPkStage3DeadlineSettings(unittest.IsolatedAsyncioTestCase):
    async def test_deadline_basis_competition_and_qua_with_fallback_and_offsets(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        future_day1 = (now + datetime.timedelta(days=10)).date().isoformat()
        future_day2 = (now + datetime.timedelta(days=11)).date().isoformat()

        # Weekend 1: ma QUA (11:00) przed konkursem (14:00)
        # Weekend 2: brak QUA, tylko COMPETITION (15:00)
        await db["sessions"].insert_many([
            _make_session("S_QUA_1", "ev_with_qua", "Brotterode", future_day1, time_str="11:00", session_type="QUA"),
            _make_session("S_COMP_1", "ev_with_qua", "Brotterode", future_day1, time_str="14:00", session_type="COMPETITION"),
            _make_session("S_COMP_2", "ev_no_qua", "Lahti", future_day2, time_str="15:00", session_type="COMPETITION"),
        ])

        with (
            patch("app.services.fantasy_pk.gameweek_service.ensure_coc_calendar_seeded_if_empty", new=AsyncMock()),
            patch("app.services.fantasy_pk.gameweek_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.settings_service.get_current_fis_season_code", create=True, return_value="2027"),
            patch("app.controller.fantasy_pk_controller.get_current_fis_season_code", return_value="2027"),
        ):
            # Default: COMPETITION, 0 min
            eff_default = await get_effective_pk_settings(db)
            self.assertEqual(eff_default["deadline_basis"], "COMPETITION")
            self.assertEqual(eff_default["deadline_offset_minutes"], 0)

            gws_comp_0 = await sync_pk_gameweeks_from_sessions(db, season="2027")
            by_id_0 = {g["_id"]: g for g in gws_comp_0}
            dl1_comp_0 = by_id_0["2027_S_COMP_1"]["deadline_utc"]
            dl2_comp_0 = by_id_0["2027_S_COMP_2"]["deadline_utc"]
            self.assertEqual(by_id_0["2027_S_COMP_1"]["deadline_basis_applied"], "COMPETITION")
            self.assertEqual(by_id_0["2027_S_COMP_2"]["deadline_basis_applied"], "COMPETITION")

            # Zmiana przez admina: QUA + 30 min -> natychmiastowa synchronizacja pk_gameweeks i propagacja do /config
            req = _make_fake_request(db)
            admin_user = {"_id": ObjectId(), "email": "admin@test.pl"}
            with patch("app.controller.fantasy_pk_controller.settings.FANTASY_PK_ENABLED", True):
                updated = await admin_update_pk_settings(
                    req,
                    UpdatePkSettingsRequest(
                        transfer_policy="2_no_bank",
                        bonus_limits={"FULL_SQUAD": 4, "CAPTAIN": 4, "WILDCARD": 2},
                        deadline_basis="QUA",
                        deadline_offset_minutes=30,
                    ),
                    admin=admin_user,
                )
                self.assertEqual(updated["deadline_basis"], "QUA")
                self.assertEqual(updated["deadline_offset_minutes"], 30)
                self.assertEqual(updated["synced_gameweeks_count"], 2)

                cfg = await get_fantasy_pk_config(req)
                self.assertEqual(cfg["deadline_basis"], "QUA")
                self.assertEqual(cfg["deadline_offset_minutes"], 30)
                self.assertEqual(cfg["available_deadline_bases"], ["COMPETITION", "QUA"])
                self.assertEqual(cfg["available_deadline_offsets"], [0, 15, 30, 60])

            # Sprawdź bezpośrednio zapisane pk_gameweeks
            gw1_after = await db["pk_gameweeks"].find_one({"_id": "2027_S_COMP_1"})
            gw2_after = await db["pk_gameweeks"].find_one({"_id": "2027_S_COMP_2"})
            # Brotterode: QUA (11:00) - 30 min = 3h30m wcześniej niż COMP (14:00)
            self.assertEqual(gw1_after["deadline_basis_applied"], "QUA")
            self.assertEqual(gw1_after["deadline_offset_minutes"], 30)
            self.assertEqual(dl1_comp_0 - gw1_after["deadline_utc"], datetime.timedelta(hours=3, minutes=30))
            # Lahti (brak QUA): fallback do COMPETITION (15:00) - 30 min
            self.assertEqual(gw2_after["deadline_basis_applied"], "COMPETITION_FALLBACK")
            self.assertEqual(gw2_after["deadline_offset_minutes"], 30)
            self.assertEqual(dl2_comp_0 - gw2_after["deadline_utc"], datetime.timedelta(minutes=30))

            # Sprawdź pozostałe dozwolone offsety (15, 60) i walidację błędnych wartości
            for offset in (0, 15, 30, 60):
                res = await update_pk_settings(
                    db,
                    transfer_policy="2_no_bank",
                    bonus_limits={},
                    deadline_basis="COMPETITION",
                    deadline_offset_minutes=offset,
                )
                self.assertEqual(res["deadline_offset_minutes"], offset)
                gw1_off = await db["pk_gameweeks"].find_one({"_id": "2027_S_COMP_1"})
                self.assertEqual(dl1_comp_0 - gw1_off["deadline_utc"], datetime.timedelta(minutes=offset))

            # Zachowanie wstecznej kompatybilności: pominięcie deadline_basis/offset zachowuje bieżące ustawienia
            kept = await update_pk_settings(
                db,
                transfer_policy="1_bank_2",
                bonus_limits={"FULL_SQUAD": 3},
            )
            self.assertEqual(kept["deadline_basis"], "COMPETITION")
            self.assertEqual(kept["deadline_offset_minutes"], 60)

            with self.assertRaises(ValueError):
                await update_pk_settings(
                    db,
                    transfer_policy="2_no_bank",
                    bonus_limits={},
                    deadline_basis="INVALID",
                    deadline_offset_minutes=15,
                )
            with self.assertRaises(ValueError):
                await update_pk_settings(
                    db,
                    transfer_policy="2_no_bank",
                    bonus_limits={},
                    deadline_basis="COMPETITION",
                    deadline_offset_minutes=45,
                )


class TestFantasyPkStage3LeagueOpponentPreview(unittest.IsolatedAsyncioTestCase):
    async def test_league_opponent_preview_handles_locked_snapshot_and_pending_new_club(self):
        db = _FakeDB()
        await _seed_market_athletes(db, 16)

        now = datetime.datetime.now(datetime.timezone.utc)
        u1 = {"_id": ObjectId(), "name": "Leader"}
        u2 = {"_id": ObjectId(), "name": "Newcomer"}
        await db["users"].insert_many([u1, u2])

        club1_oid = ObjectId()
        club2_oid = ObjectId()

        gw_hist = {
            "_id": "2027_S_HIST",
            "season": "2027",
            "place": "Stams",
            "country": "AUT",
            "start_date": (now - datetime.timedelta(days=40)).date().isoformat(),
            "deadline_utc": now - datetime.timedelta(days=40),
            "status": PK_GAMEWEEK_SCORED,
            "historical_skipped": True,
            "session_ids": ["S_HIST"],
        }
        gw_locked = {
            "_id": "2027_S_ENG",
            "season": "2027",
            "place": "Engelberg",
            "country": "SUI",
            "start_date": (now - datetime.timedelta(days=1)).date().isoformat(),
            "deadline_utc": now - datetime.timedelta(hours=3),
            "status": PK_GAMEWEEK_LOCKED,
            "historical_skipped": False,
            "session_ids": ["S_ENG"],
        }
        gw_upcoming = {
            "_id": "2027_S_ZAK",
            "season": "2027",
            "place": "Zakopane",
            "country": "POL",
            "start_date": (now + datetime.timedelta(days=6)).date().isoformat(),
            "deadline_utc": now + datetime.timedelta(days=6),
            "status": PK_GAMEWEEK_UPCOMING,
            "historical_skipped": False,
            "session_ids": ["S_ZAK"],
        }

        # Club 1 utworzony przed Engelberg, bez ręcznego locka — get_club_snapshot powinien zamrozić go na żądanie,
        # a ponadto ma w drafcie przyszłych zawodników? Nie — w tym teście zamrozimy GW1 i zrobimy transfer na GW2,
        # żeby sprawdzić że nigdy nie wyciekną transfery z UPCOMING.
        await db["pk_clubs"].insert_one({
            "_id": club1_oid,
            "user_id": str(u1["_id"]),
            "name": "Tatra Flyers",
            # Przyszłe transfery na Zakopane (1013..1016) — NIE mogą być widoczne przed deadlinem Zakopanego!
            "starters": [1013, 1014, 1015, 1016],
            "bench": [1005, 1006, 1007, 1008],
            "captain_fis_code": 1013,
            "active_bonus": "WILDCARD",
            "total_points": 145,
            "best_gameweek_points": 145,
            "created_at": now - datetime.timedelta(days=5),
            "locked_snapshot_by_gw": {
                "2027_S_ENG": {
                    "starters": [1001, 1002, 1003, 1004],
                    "bench": [1005, 1006, 1007, 1008],
                    "captain_fis_code": 1002,
                    "active_bonus": "CAPTAIN",
                    "locked_at": now - datetime.timedelta(hours=3),
                }
            },
        })
        await db["pk_clubs"].insert_one({
            "_id": club2_oid,
            "user_id": str(u2["_id"]),
            "name": "Fresh Rookies",
            "starters": [1009, 1010, 1011, 1012],
            "bench": [1005, 1006, 1007, 1008],
            "captain_fis_code": 1009,
            "active_bonus": None,
            "total_points": 0,
            "best_gameweek_points": 0,
            "effective_from_gameweek": "2027_S_ZAK",
            "created_at": now,
            "locked_snapshot_by_gw": {},
        })

        await db["pk_leagues"].insert_one({
            "_id": ObjectId(),
            "name": "Liga Mistrzów PK",
            "invite_code": "PK12345",
            "creator_id": str(u1["_id"]),
            "members": [
                {"user_id": str(u1["_id"]), "club_id": str(club1_oid), "joined_at": now - datetime.timedelta(days=4)},
                {"user_id": str(u2["_id"]), "club_id": str(club2_oid), "joined_at": now},
            ],
            "created_at": now - datetime.timedelta(days=4),
        })

        leagues_res = await get_user_pk_leagues(db, u1)
        members = leagues_res["leagues"][0]["members"]
        self.assertEqual(len(members), 2)
        self.assertTrue(members[0]["has_played_gameweek"])
        self.assertFalse(members[1]["has_played_gameweek"])
        self.assertEqual(members[1]["effective_from_gameweek"], "2027_S_ZAK")

        with patch(
            "app.services.fantasy_pk.club_service.get_pk_gameweeks",
            new=AsyncMock(return_value=[gw_hist, gw_locked, gw_upcoming]),
        ):
            # Rywal 1: zwraca snapshot z Engelberg (1001..1004), nigdy nie odkrywa transferów z Zakopanego (1013..1016)
            snap1 = await get_club_snapshot(db, str(club1_oid))
            self.assertTrue(snap1["has_snapshot"])
            self.assertEqual(snap1["gameweek"]["id"], "2027_S_ENG")
            self.assertEqual([p["fis_code"] for p in snap1["snapshot"]["starters"]], [1001, 1002, 1003, 1004])
            self.assertEqual(snap1["snapshot"]["captain_fis_code"], 1002)
            self.assertIsNone(snap1["starts_from_gameweek"])

            with self.assertRaises(HTTPException) as up_ctx:
                await get_club_snapshot(db, str(club1_oid), gameweek_id="2027_S_ZAK")
            self.assertEqual(up_ctx.exception.status_code, 403)

            # Rywal 2 (nowy klub po deadlinie): HTTP 200 bez wyjątku, has_snapshot=False, info od której kolejki startuje
            snap2 = await get_club_snapshot(db, str(club2_oid))
            self.assertFalse(snap2["has_snapshot"])
            self.assertEqual(snap2["club_name"], "Fresh Rookies")
            self.assertEqual(snap2["owner_name"], "Newcomer")
            self.assertEqual(snap2["reason"], "club_joined_after_deadline")
            self.assertIsNone(snap2["snapshot"])
            self.assertIsNotNone(snap2["starts_from_gameweek"])
            self.assertEqual(snap2["starts_from_gameweek"]["id"], "2027_S_ZAK")

        # Jeśli brak jakiejkolwiek niepominiętej zablokowanej/rozliczonej kolejki (są tylko historical_skipped + UPCOMING):
        with patch(
            "app.services.fantasy_pk.club_service.get_pk_gameweeks",
            new=AsyncMock(return_value=[gw_hist, gw_upcoming]),
        ):
            snap2_no_gw = await get_club_snapshot(db, str(club2_oid))
            self.assertFalse(snap2_no_gw["has_snapshot"])
            self.assertEqual(snap2_no_gw["reason"], "no_locked_gameweek")
            self.assertEqual(snap2_no_gw["starts_from_gameweek"]["id"], "2027_S_ZAK")


class TestFantasyPkStage3CountryLimitSettings(unittest.IsolatedAsyncioTestCase):
    async def test_dynamic_max_per_country_syncs_rules_and_validates_squads(self):
        db = _FakeDB()
        await _seed_market_athletes(db, 16)
        for extra_fc, extra_cc in ((1017, "SLO"), (1018, "FIN")):
            await db["athletes"].insert_one({
                "fis_code": extra_fc,
                "full_name": f"Athlete {extra_fc}",
                "country_code": extra_cc,
                "status": "Active",
                "isDisabled": False,
            })
            await db["pk_athletes_prices"].insert_one({
                "_id": extra_fc,
                "fis_code": extra_fc,
                "full_name": f"Athlete {extra_fc}",
                "country_code": extra_cc,
                "price": 0.4,
                "previous_price": 0.4,
                "price_delta": 0.0,
                "wc_bonus_flag": False,
            })

        now = datetime.datetime.now(datetime.timezone.utc)
        future_day = (now + datetime.timedelta(days=5)).date().isoformat()
        await db["sessions"].insert_one(
            _make_session("S_COUNTRY_1", "ev_country", "Wisla", future_day, time_str="14:00")
        )
        user = {"_id": ObjectId(), "name": "Rule Tester"}
        admin_user = {"_id": ObjectId(), "email": "admin@test.pl"}
        await db["users"].insert_one(user)
        req = _make_fake_request(db)

        with (
            patch("app.services.fantasy_pk.gameweek_service.ensure_coc_calendar_seeded_if_empty", new=AsyncMock()),
            patch("app.services.fantasy_pk.gameweek_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.fetch_recent_form_map", new=AsyncMock(return_value={})),
            patch("app.services.fantasy_pk.club_service.detect_start_list_fis_codes_for_event", new=AsyncMock(return_value=(set(), ""))),
            patch("app.controller.fantasy_pk_controller.get_current_fis_season_code", return_value="2027"),
            patch("app.controller.fantasy_pk_controller.settings.FANTASY_PK_ENABLED", True),
        ):
            eff_default = await get_effective_pk_settings(db)
            self.assertEqual(eff_default["max_per_country"], 3)
            self.assertEqual(eff_default["available_max_per_country"], [1, 2, 3])

            cfg_default = await get_fantasy_pk_config(req)
            self.assertEqual(cfg_default["max_per_country"], 3)

            # Admin ustawia limit 1 skoczek / kraj
            updated_1 = await admin_update_pk_settings(
                req,
                UpdatePkSettingsRequest(
                    transfer_policy="2_no_bank",
                    bonus_limits={"FULL_SQUAD": 4, "CAPTAIN": 4, "WILDCARD": 2},
                    max_per_country=1,
                ),
                admin=admin_user,
            )
            self.assertEqual(updated_1["max_per_country"], 1)

            cfg_1 = await get_fantasy_pk_config(req)
            self.assertEqual(cfg_1["max_per_country"], 1)

            my_club_before = await get_my_club_details(db, user)
            self.assertEqual(my_club_before["max_per_country"], 1)

            # Skład z 2 skoczkami z POL (1001, 1007) musi zostać odrzucony przy limicie 1
            with self.assertRaises(HTTPException) as err_limit_1:
                await save_my_club(
                    db,
                    user,
                    name="Nation Test",
                    starters=[1001, 1002, 1003, 1004],
                    bench=[1005, 1006, 1007, 1017],
                    captain_fis_code=1001,
                )
            self.assertEqual(err_limit_1.exception.status_code, 400)
            self.assertIn("1 skoczka", err_limit_1.exception.detail)

            # Skład z 8 różnych krajów przechodzi przy limicie 1
            created = await save_my_club(
                db,
                user,
                name="Eight Nations",
                starters=[1001, 1002, 1003, 1004],
                bench=[1005, 1006, 1017, 1018],
                captain_fis_code=1001,
            )
            self.assertEqual(created["max_per_country"], 1)

            # Admin zwiększa limit na 2/kraj; kolejny update bez max_per_country zachowuje 2
            await admin_update_pk_settings(
                req,
                UpdatePkSettingsRequest(
                    transfer_policy="2_no_bank",
                    bonus_limits={"FULL_SQUAD": 4, "CAPTAIN": 4, "WILDCARD": 2},
                    max_per_country=2,
                ),
                admin=admin_user,
            )
            kept = await update_pk_settings(db, transfer_policy="1_bank_2", bonus_limits={})
            self.assertEqual(kept["max_per_country"], 2)

            # Teraz 2 z POL (1001, 1007) przechodzi, a 3 z POL (1001, 1007, 1013) jest odrzucane
            updated_club = await save_my_club(
                db,
                user,
                name="Eight Nations",
                starters=[1001, 1007, 1003, 1004],
                bench=[1005, 1006, 1017, 1018],
                captain_fis_code=1001,
            )
            self.assertEqual(updated_club["max_per_country"], 2)

            with self.assertRaises(HTTPException) as err_limit_2:
                await save_my_club(
                    db,
                    user,
                    name="Eight Nations",
                    starters=[1001, 1007, 1013, 1004],
                    bench=[1005, 1006, 1017, 1018],
                    captain_fis_code=1001,
                )
            self.assertEqual(err_limit_2.exception.status_code, 400)
            self.assertIn("2 skoczków", err_limit_2.exception.detail)

            # Walidacja niepoprawnych wartości max_per_country
            for invalid in (0, 4, True):
                with self.assertRaises(ValueError):
                    await update_pk_settings(
                        db,
                        transfer_policy="2_no_bank",
                        bonus_limits={},
                        max_per_country=invalid,
                    )


if __name__ == "__main__":
    unittest.main()
