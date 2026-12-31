import datetime
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from bson import ObjectId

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
    get_transfer_market,
    save_my_club,
)
from app.services.fantasy_pk.scoring_service import (
    calculate_club_gameweek_score,
    score_gameweek,
)
from app.services.fantasy_pk.settings_service import (
    get_effective_pk_settings,
    update_pk_settings,
)
from tests.test_fantasy_pk_stage3 import (
    _FakeDB,
    _make_fake_request,
    _make_session,
    _seed_market_athletes,
)


class TestFantasyPkStage4PaidTransfersAndMarket(unittest.IsolatedAsyncioTestCase):
    async def test_admin_transfer_penalty_setting_validation_and_propagation(self):
        db = _FakeDB()
        req = _make_fake_request(db)
        admin_user = {"_id": ObjectId(), "email": "admin@test.pl"}

        with (
            patch("app.services.fantasy_pk.gameweek_service.ensure_coc_calendar_seeded_if_empty", new=AsyncMock()),
            patch("app.services.fantasy_pk.gameweek_service.get_current_fis_season_code", return_value="2027"),
            patch("app.controller.fantasy_pk_controller.get_current_fis_season_code", return_value="2027"),
            patch("app.controller.fantasy_pk_controller.settings.FANTASY_PK_ENABLED", True),
        ):
            eff_default = await get_effective_pk_settings(db)
            self.assertEqual(eff_default["transfer_penalty_pts"], 20)
            cfg_default = await get_fantasy_pk_config(req)
            self.assertEqual(cfg_default["transfer_penalty_pts"], 20)

            updated = await admin_update_pk_settings(
                req,
                UpdatePkSettingsRequest(
                    transfer_policy="2_no_bank",
                    bonus_limits={"FULL_SQUAD": 4, "CAPTAIN": 4, "WILDCARD": 2},
                    transfer_penalty_pts=15,
                ),
                admin=admin_user,
            )
            self.assertEqual(updated["transfer_penalty_pts"], 15)

            cfg_updated = await get_fantasy_pk_config(req)
            self.assertEqual(cfg_updated["transfer_penalty_pts"], 15)

            # Backward-compatible update omitting transfer_penalty_pts keeps 15
            kept = await update_pk_settings(db, transfer_policy="1_bank_2", bonus_limits={})
            self.assertEqual(kept["transfer_penalty_pts"], 15)

            # Invalid bounds or bool rejected
            for bad in (-1, 51, True):
                with self.assertRaises(ValueError):
                    await update_pk_settings(
                        db,
                        transfer_policy="2_no_bank",
                        bonus_limits={},
                        transfer_penalty_pts=bad,
                    )

    async def test_paid_transfers_allow_save_revert_wildcard_and_net_scoring(self):
        db = _FakeDB()
        await _seed_market_athletes(db, 16)

        now = datetime.datetime.now(datetime.timezone.utc)
        gw1_date = (now - datetime.timedelta(days=5)).date().isoformat()
        gw2_date = (now + datetime.timedelta(days=3)).date().isoformat()
        gw3_date = (now + datetime.timedelta(days=10)).date().isoformat()

        await db["sessions"].insert_many([
            _make_session(
                "S_GW1",
                "ev_gw1",
                "Zakopane",
                gw1_date,
                time_str="12:00",
                results_status="OFFICIAL",
                results=[
                    {"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"},   # 100 pts
                    {"fis_code": 1009, "rank": 2, "status": "CLASSIFIED"},   # 80 pts
                    {"fis_code": 1010, "rank": 3, "status": "CLASSIFIED"},   # 60 pts
                    {"fis_code": 1011, "rank": 5, "status": "CLASSIFIED"},   # 45 pts
                    {"fis_code": 1005, "rank": 10, "status": "CLASSIFIED"},  # 26 pts (bench)
                ],
            ),
            _make_session("S_GW2", "ev_gw2", "Engelberg", gw2_date, time_str="12:00"),
            _make_session("S_GW3", "ev_gw3", "Brotterode", gw3_date, time_str="12:00"),
        ])

        user1 = {"_id": ObjectId(), "name": "Hit Taker"}
        user2 = {"_id": ObjectId(), "name": "Clean Player"}
        await db["users"].insert_many([user1, user2])

        club1_oid = ObjectId()
        club2_oid = ObjectId()

        # Both clubs already played GW1
        await db["pk_clubs"].insert_one({
            "_id": club1_oid,
            "user_id": str(user1["_id"]),
            "name": "Paid Hitters",
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1005, 1006, 1007, 1008],
            "captain_fis_code": 1001,
            "active_bonus": None,
            "bonuses_used": {"FULL_SQUAD": 0, "CAPTAIN": 0, "WILDCARD": 0},
            "free_transfers_available": 2,
            "bank_balance": 0.8,
            "total_points": 100,
            "best_gameweek_points": 100,
            "created_at": now - datetime.timedelta(days=10),
            "locked_snapshot_by_gw": {
                "2027_S_GW1": {
                    "starters": [1001, 1002, 1003, 1004],
                    "bench": [1005, 1006, 1007, 1008],
                    "captain_fis_code": 1001,
                    "active_bonus": None,
                    "transfer_penalty": 0,
                    "extra_transfers": 0,
                    "locked_at": now - datetime.timedelta(days=5),
                }
            },
        })
        await db["pk_clubs"].insert_one({
            "_id": club2_oid,
            "user_id": str(user2["_id"]),
            "name": "Steady Flyers",
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1005, 1006, 1007, 1008],
            "captain_fis_code": 1001,
            "active_bonus": None,
            "bonuses_used": {"FULL_SQUAD": 0, "CAPTAIN": 0, "WILDCARD": 0},
            "free_transfers_available": 2,
            "bank_balance": 0.8,
            "total_points": 100,
            "best_gameweek_points": 100,
            "created_at": now - datetime.timedelta(days=10),
            "locked_snapshot_by_gw": {
                "2027_S_GW1": {
                    "starters": [1001, 1002, 1003, 1004],
                    "bench": [1005, 1006, 1007, 1008],
                    "captain_fis_code": 1001,
                    "active_bonus": None,
                    "transfer_penalty": 0,
                    "extra_transfers": 0,
                    "locked_at": now - datetime.timedelta(days=5),
                }
            },
        })
        await db["pk_score_ledger"].insert_one({
            "club_id": str(club1_oid),
            "user_id": str(user1["_id"]),
            "gameweek_id": "2027_S_GW1",
            "raw_starters_pts": 100,
            "auto_subs": [],
            "transfer_penalty": 0,
            "extra_transfers": 0,
            "final_pts": 100,
            "scored_at": now - datetime.timedelta(days=4),
        })

        # Mark GW1 as SCORED and prices updated so GW2 is open for transfers
        await db["pk_gameweeks"].insert_many([
            {
                "_id": "2027_S_GW1",
                "season": "2027",
                "event_id": "ev_gw1",
                "place": "Zakopane",
                "country": "POL",
                "start_date": gw1_date,
                "deadline_utc": now - datetime.timedelta(days=5),
                "status": "SCORED",
                "session_ids": ["S_GW1"],
                "competition_mode": "per_competition",
            },
        ])

        with (
            patch("app.services.fantasy_pk.gameweek_service.ensure_coc_calendar_seeded_if_empty", new=AsyncMock()),
            patch("app.services.fantasy_pk.gameweek_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.fetch_recent_form_map", new=AsyncMock(return_value={})),
            patch("app.services.fantasy_pk.club_service.detect_start_list_fis_codes_for_event", new=AsyncMock(return_value=(set(), ""))),
        ):
            # 1) User1 makes 3 transfers (2 free + 1 extra -> -20 pts default) and save succeeds!
            res_hit = await save_my_club(
                db,
                user1,
                name="Paid Hitters",
                starters=[1009, 1010, 1011, 1004],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1009,
                gameweek_id="2027_S_GW2",
            )
            self.assertEqual(res_hit["transfer_penalty_pts"], 20)
            self.assertEqual(res_hit["club"]["transfers_used_this_gw"], 3)
            self.assertEqual(res_hit["club"]["free_transfers_available"], 0)
            self.assertEqual(res_hit["club"]["pending_extra_transfers"], 1)
            self.assertEqual(res_hit["club"]["pending_transfer_penalty"], 20)

            # 2) Activating Wildcard resets pending penalty to 0
            res_wc = await save_my_club(
                db,
                user1,
                name="Paid Hitters",
                starters=[1009, 1010, 1011, 1004],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1009,
                active_bonus="WILDCARD",
                gameweek_id="2027_S_GW2",
            )
            self.assertEqual(res_wc["club"]["pending_extra_transfers"], 0)
            self.assertEqual(res_wc["club"]["pending_transfer_penalty"], 0)
            self.assertEqual(res_wc["club"]["free_transfers_available"], 2)

            # 3) Deactivating Wildcard restores -20 penalty; reverting to 2 transfers resets to 0
            res_hit_again = await save_my_club(
                db,
                user1,
                name="Paid Hitters",
                starters=[1009, 1010, 1011, 1004],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1009,
                active_bonus=None,
                gameweek_id="2027_S_GW2",
            )
            self.assertEqual(res_hit_again["club"]["pending_transfer_penalty"], 20)

            res_reverted = await save_my_club(
                db,
                user1,
                name="Paid Hitters",
                starters=[1009, 1010, 1003, 1004],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1009,
                gameweek_id="2027_S_GW2",
            )
            self.assertEqual(res_reverted["club"]["transfers_used_this_gw"], 2)
            self.assertEqual(res_reverted["club"]["pending_extra_transfers"], 0)
            self.assertEqual(res_reverted["club"]["pending_transfer_penalty"], 0)

            # 4) Take 4 transfers (2 extra -> -40 pts) with CAPTAIN bonus for GW2 scoring test
            res_double_hit = await save_my_club(
                db,
                user1,
                name="Paid Hitters",
                starters=[1009, 1010, 1011, 1012],
                bench=[1005, 1006, 1007, 1008],
                captain_fis_code=1009,
                active_bonus="CAPTAIN",
                gameweek_id="2027_S_GW2",
            )
            self.assertEqual(res_double_hit["club"]["pending_extra_transfers"], 2)
            self.assertEqual(res_double_hit["club"]["pending_transfer_penalty"], 40)

            # Advance GW2 past deadline and provide official results (1009=1st:100, 1010=2nd:80, 1011=0, 1012=0, bench 1005=26)
            await db["sessions"].update_one(
                {"_id": "S_GW2"},
                {
                    "$set": {
                        "date": (now - datetime.timedelta(hours=3)).date().isoformat(),
                        "time": "08:00",
                        "results_status": "OFFICIAL",
                        "results_data": {
                            "results": [
                                {"fis_code": 1009, "rank": 1, "status": "CLASSIFIED"},   # 100 (x2 cap = 200)
                                {"fis_code": 1010, "rank": 2, "status": "CLASSIFIED"},   # 80
                                {"fis_code": 1005, "rank": 10, "status": "CLASSIFIED"},  # 26 (auto-sub for 1011)
                            ]
                        },
                    }
                },
            )
            await db["pk_gameweeks"].update_one(
                {"_id": "2027_S_GW2"},
                {"$set": {"deadline_utc": now - datetime.timedelta(hours=2), "status": "LOCKED"}},
            )

            async def _ok_prices(target_db, session_id: str):
                await target_db["pk_price_history"].insert_one({"session_id": session_id, "fis_code": 1009})
                return {"status": "updated", "session_id": session_id, "updated_count": 1}

            with patch(
                "app.services.fantasy_pk.scoring_service.update_pk_prices_for_session",
                new=AsyncMock(side_effect=_ok_prices),
            ):
                scored = await score_gameweek(db, "2027_S_GW2")
            self.assertEqual(scored["status"], "scored")

            # User1 GW2: starters 180 + auto-sub 26 + captain bonus 100 = 306 gross - 40 penalty = 266 net!
            after_u1 = await get_my_club_details(db, user1)
            self.assertEqual(after_u1["club"]["pending_transfer_penalty"], 0)
            self.assertEqual(after_u1["club"]["pending_extra_transfers"], 0)
            gw2_hist = next(h for h in after_u1["history"] if h["gameweek_id"] == "2027_S_GW2")
            self.assertEqual(gw2_hist["gross_pts"], 306)
            self.assertEqual(gw2_hist["transfer_penalty"], 40)
            self.assertEqual(gw2_hist["extra_transfers"], 2)
            self.assertEqual(gw2_hist["final_pts"], 266)
            self.assertEqual(after_u1["club"]["total_points"], 100 + 266)

            # Snapshot endpoint returns per-jumper gw_points, penalty, and gw_stats (avg & max)
            snap_u1 = await get_club_snapshot(db, str(club1_oid), gameweek_id="2027_S_GW2")
            self.assertTrue(snap_u1["has_snapshot"])
            self.assertEqual(snap_u1["score"]["gross_pts"], 306)
            self.assertEqual(snap_u1["score"]["transfer_penalty"], 40)
            self.assertEqual(snap_u1["score"]["final_pts"], 266)
            starters_pts = {p["fis_code"]: p["gw_points"] for p in snap_u1["snapshot"]["starters"]}
            self.assertEqual(starters_pts[1009], 100)
            self.assertEqual(starters_pts[1010], 80)
            self.assertEqual(starters_pts[1011], 0)
            self.assertIsNotNone(snap_u1["gw_stats"])
            self.assertEqual(snap_u1["gw_stats"]["clubs_count"], 2)
            self.assertEqual(snap_u1["gw_stats"]["max_pts"], 266)
            # Club2 had 1001..1004 (0) + 1005 (26) = 26 -> avg = (266 + 26) / 2 = 146.0
            self.assertEqual(snap_u1["gw_stats"]["avg_pts"], 146.0)

    async def test_transfer_market_returns_tsb_last_gw_pts_and_upcoming_3_hills(self):
        db = _FakeDB()
        await _seed_market_athletes(db, 12)

        now = datetime.datetime.now(datetime.timezone.utc)
        past_date = (now - datetime.timedelta(days=3)).date().isoformat()
        f1 = (now + datetime.timedelta(days=2)).date().isoformat()
        f2 = (now + datetime.timedelta(days=9)).date().isoformat()
        f3 = (now + datetime.timedelta(days=16)).date().isoformat()
        f4 = (now + datetime.timedelta(days=23)).date().isoformat()

        await db["sessions"].insert_many([
            _make_session(
                "S_LAST",
                "ev_last",
                "Zakopane",
                past_date,
                results_status="OFFICIAL",
                results=[
                    {"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"},  # 100 pts
                    {"fis_code": 1002, "rank": 4, "status": "CLASSIFIED"},  # 50 pts
                ],
            ),
            _make_session("S_UP1", "ev_up1", "Engelberg", f1),
            _make_session("S_UP2", "ev_up2", "Brotterode", f2),
            _make_session("S_UP3", "ev_up3", "Lahti", f3),
            _make_session("S_UP4", "ev_up4", "Planica", f4),
        ])

        # 2 clubs: 1001 is in both (100%), 1002 is in 1 (50%), 1012 is in 0 (0%)
        await db["pk_clubs"].insert_many([
            {
                "_id": ObjectId(),
                "user_id": "u1",
                "starters": [1001, 1002, 1003, 1004],
                "bench": [1005, 1006, 1007, 1008],
                "created_at": now - datetime.timedelta(days=10),
            },
            {
                "_id": ObjectId(),
                "user_id": "u2",
                "starters": [1001, 1009, 1010, 1011],
                "bench": [1005, 1006, 1007, 1008],
                "created_at": now - datetime.timedelta(days=10),
            },
        ])

        with (
            patch("app.services.fantasy_pk.club_service.get_cached_value", return_value=None),
            patch("app.services.fantasy_pk.club_service.set_cached_value"),
            patch("app.services.fantasy_pk.gameweek_service.ensure_coc_calendar_seeded_if_empty", new=AsyncMock()),
            patch("app.services.fantasy_pk.gameweek_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.fetch_recent_form_map", new=AsyncMock(return_value={})),
            patch("app.services.fantasy_pk.club_service.detect_start_list_fis_codes_for_event", new=AsyncMock(return_value=(set(), ""))),
        ):
            market = await get_transfer_market(db)

        self.assertEqual(market["total_clubs"], 2)
        self.assertEqual(market["last_gw_meta"]["place"], "Zakopane")
        self.assertEqual([fx["place"] for fx in market["upcoming_fixtures"]], ["Engelberg", "Brotterode", "Lahti"])

        by_fc = {a["fis_code"]: a for a in market["athletes"]}
        self.assertEqual(by_fc[1001]["ownership_pct"], 100.0)
        self.assertEqual(by_fc[1001]["last_gw_pts"], 100)
        self.assertEqual(by_fc[1002]["ownership_pct"], 50.0)
        self.assertEqual(by_fc[1002]["last_gw_pts"], 50)
        self.assertEqual(by_fc[1012]["ownership_pct"], 0.0)
        self.assertEqual(by_fc[1012]["last_gw_pts"], 0)

    def test_calculate_club_gameweek_score_net_subtracts_penalty(self):
        res = calculate_club_gameweek_score(
            starters=[1, 2, 3, 4],
            bench=[5, 6, 7, 8],
            captain_fis_code=1,
            active_bonus="CAPTAIN",
            points_by_fis={1: 50, 2: 20, 3: 0, 4: 10, 5: 15},
            transfer_penalty=20,
        )
        # Starters: 50+20+0+10=80; auto-sub 5->3 (+15); captain bonus (+50) => gross 145; net 125
        self.assertEqual(res["gross_pts"], 145)
        self.assertEqual(res["transfer_penalty"], 20)
        self.assertEqual(res["final_pts"], 125)

        # Can go negative when penalty > gross points
        res_neg = calculate_club_gameweek_score(
            starters=[1, 2, 3, 4],
            bench=[5, 6, 7, 8],
            captain_fis_code=1,
            active_bonus=None,
            points_by_fis={1: 10},
            transfer_penalty=40,
        )
        self.assertEqual(res_neg["gross_pts"], 10)
        self.assertEqual(res_neg["final_pts"], -30)


if __name__ == "__main__":
    unittest.main()
