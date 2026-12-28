import datetime
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from bson import ObjectId
from fastapi import HTTPException

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("APP_ENV", "test")

from app.services.fantasy_pk.club_service import get_club_snapshot
from app.services.fantasy_pk.constants import (
    PK_GAMEWEEK_LOCKED,
    PK_GAMEWEEK_SCORED,
    PK_GAMEWEEK_UPCOMING,
)
from tests.test_fantasy_pk_stage1 import _FakeDB


class TestFantasyPkSnapshot(unittest.IsolatedAsyncioTestCase):
    async def test_snapshot_returns_locked_squad_and_never_leaks_upcoming_draft(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        club_oid = ObjectId()
        user_oid = ObjectId()

        await db["users"].insert_one({"_id": user_oid, "name": "Alice"})

        for code in range(1001, 1009):
            await db["pk_athletes_prices"].insert_one({
                "_id": code,
                "fis_code": code,
                "full_name": f"Skoczek {code}",
                "country_code": "POL",
                "price": 0.5,
            })

        gw1 = {
            "_id": "2027_gw1",
            "season": "2027",
            "place": "Zakopane",
            "country": "POL",
            "start_date": "2027-01-10",
            "deadline_utc": now - datetime.timedelta(days=2),
            "status": PK_GAMEWEEK_SCORED,
            "session_ids": ["S1"],
        }
        gw2 = {
            "_id": "2027_gw2",
            "season": "2027",
            "place": "Engelberg",
            "country": "SUI",
            "start_date": "2027-01-17",
            "deadline_utc": now + datetime.timedelta(days=5),
            "status": PK_GAMEWEEK_UPCOMING,
            "session_ids": ["S2"],
        }

        await db["pk_clubs"].insert_one({
            "_id": club_oid,
            "user_id": str(user_oid),
            "name": "Orły Zakopane",
            # Bieżący draft na GW2 — nie może wyciec przed deadlinem GW2!
            "starters": [2001, 2002, 2003, 2004],
            "bench": [2005, 2006, 2007, 2008],
            "captain_fis_code": 2001,
            "active_bonus": "WILDCARD",
            "total_points": 210,
            "best_gameweek_points": 210,
            "created_at": now - datetime.timedelta(days=5),
            "locked_snapshot_by_gw": {
                "2027_gw1": {
                    "starters": [1001, 1002, 1003, 1004],
                    "bench": [1005, 1006, 1007, 1008],
                    "captain_fis_code": 1002,
                    "active_bonus": "CAPTAIN",
                    "locked_at": now - datetime.timedelta(days=2),
                }
            },
        })
        await db["pk_score_ledger"].insert_one({
            "club_id": str(club_oid),
            "gameweek_id": "2027_gw1",
            "raw_starters_pts": 160,
            "auto_subs": [],
            "bonus_applied": "CAPTAIN",
            "final_pts": 210,
            "scored_at": now - datetime.timedelta(days=1),
        })

        with patch(
            "app.services.fantasy_pk.club_service.get_pk_gameweeks",
            new=AsyncMock(return_value=[gw1, gw2]),
        ):
            res = await get_club_snapshot(db, str(club_oid))
            self.assertTrue(res["has_snapshot"])
            self.assertEqual(res["club_name"], "Orły Zakopane")
            self.assertEqual(res["owner_name"], "Alice")
            self.assertEqual(res["gameweek"]["id"], "2027_gw1")
            self.assertEqual([p["fis_code"] for p in res["snapshot"]["starters"]], [1001, 1002, 1003, 1004])
            self.assertEqual([p["fis_code"] for p in res["snapshot"]["bench"]], [1005, 1006, 1007, 1008])
            self.assertEqual(res["snapshot"]["captain_fis_code"], 1002)
            self.assertEqual(res["snapshot"]["active_bonus"], "CAPTAIN")
            self.assertEqual(res["score"]["final_pts"], 210)

            with self.assertRaises(HTTPException) as ctx:
                await get_club_snapshot(db, str(club_oid), gameweek_id="2027_gw2")
            self.assertEqual(ctx.exception.status_code, 403)

    async def test_snapshot_no_locked_gameweek_returns_has_snapshot_false(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        club_oid = ObjectId()
        user_oid = ObjectId()

        await db["pk_clubs"].insert_one({
            "_id": club_oid,
            "user_id": str(user_oid),
            "name": "Nowy Klub",
            "starters": [2001, 2002, 2003, 2004],
            "bench": [2005, 2006, 2007, 2008],
            "created_at": now,
            "locked_snapshot_by_gw": {},
        })
        gw_up = {
            "_id": "2027_gw1",
            "season": "2027",
            "place": "Engelberg",
            "country": "SUI",
            "start_date": "2027-01-17",
            "deadline_utc": now + datetime.timedelta(days=5),
            "status": PK_GAMEWEEK_UPCOMING,
            "session_ids": ["S1"],
        }

        with patch(
            "app.services.fantasy_pk.club_service.get_pk_gameweeks",
            new=AsyncMock(return_value=[gw_up]),
        ):
            res = await get_club_snapshot(db, str(club_oid))
            self.assertFalse(res["has_snapshot"])
            self.assertEqual(res["reason"], "no_locked_gameweek")
            self.assertIsNone(res["snapshot"])

    async def test_snapshot_late_joiner_returns_club_joined_after_deadline(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        club_oid = ObjectId()
        user_oid = ObjectId()

        await db["pk_clubs"].insert_one({
            "_id": club_oid,
            "user_id": str(user_oid),
            "name": "Spóźniony Klub",
            "starters": [2001, 2002, 2003, 2004],
            "bench": [2005, 2006, 2007, 2008],
            "created_at": now,
            "locked_snapshot_by_gw": {},
        })
        gw_locked = {
            "_id": "2027_gw1",
            "season": "2027",
            "place": "Zakopane",
            "country": "POL",
            "start_date": "2027-01-10",
            "deadline_utc": now - datetime.timedelta(hours=2),
            "status": PK_GAMEWEEK_LOCKED,
            "session_ids": ["S1"],
        }

        with patch(
            "app.services.fantasy_pk.club_service.get_pk_gameweeks",
            new=AsyncMock(return_value=[gw_locked]),
        ):
            res = await get_club_snapshot(db, str(club_oid))
            self.assertFalse(res["has_snapshot"])
            self.assertEqual(res["reason"], "club_joined_after_deadline")
            self.assertIsNone(res["snapshot"])


if __name__ == "__main__":
    unittest.main()
