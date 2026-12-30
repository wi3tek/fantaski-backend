import datetime
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("APP_ENV", "test")

from app.services.fantasy_pk.constants import (
    PK_GAMEWEEK_LOCKED,
    PK_GAMEWEEK_SCORED,
    PK_GAMEWEEK_UPCOMING,
)
from app.services.fantasy_pk.gameweek_service import (
    get_editing_window_state,
    sync_pk_gameweeks_from_sessions,
)
from app.services.fantasy_pk.scoring_service import score_gameweek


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
            elif op == "$gte":
                if val is None or not (val >= expected):
                    return False
            elif op == "$gt":
                if val is None or not (val > expected):
                    return False
            elif op == "$lte":
                if val is None or not (val <= expected):
                    return False
            elif op == "$lt":
                if val is None or not (val < expected):
                    return False
            elif op == "$exists":
                # Handled at field level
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


class _FakeCursor:
    def __init__(self, docs: List[Dict[str, Any]]):
        self._docs = list(docs)

    def sort(self, spec):
        for field, direction in reversed(spec):
            reverse = direction < 0
            self._docs.sort(
                key=lambda d: (d.get(field) is None, str(d.get(field) or "")),
                reverse=reverse,
            )
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length: int = 1000) -> List[Dict[str, Any]]:
        return [dict(d) for d in self._docs[:length]]


class _FakeUpdateResult:
    def __init__(self, modified_count: int):
        self.modified_count = modified_count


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

    async def insert_one(self, doc: Dict[str, Any]) -> None:
        self.docs.append(dict(doc))

    async def insert_many(self, docs: List[Dict[str, Any]], ordered: bool = False) -> None:
        for d in docs:
            self.docs.append(dict(d))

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
            self.docs.append(new_doc)
            return _FakeUpdateResult(1)
        return _FakeUpdateResult(0)

    async def bulk_write(self, ops: List[Any], ordered: bool = False) -> None:
        for op in ops:
            await self.update_one(op._filter, op._doc, upsert=bool(op._upsert))

    async def distinct(self, field: str, query: Optional[Dict[str, Any]] = None) -> List[Any]:
        seen: List[Any] = []
        for d in self.docs:
            if not _matches_query(d, query):
                continue
            val = _get_nested(d, field)
            if val is not None and val not in seen:
                seen.append(val)
        return seen

    async def delete_many(self, query: Optional[Dict[str, Any]] = None) -> None:
        self.docs = [d for d in self.docs if not _matches_query(d, query)]


class _FakeDB:
    def __init__(self):
        self._cols: Dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        if name not in self._cols:
            self._cols[name] = _FakeCollection()
        return self._cols[name]


def _make_coc_session(
    sid: str,
    event_id: str,
    place: str,
    date_str: str,
    time_str: str = "12:00",
    results_status: str = "OFFICIAL",
    results: Optional[List[Dict[str, Any]]] = None,
    season: str = "2027",
) -> Dict[str, Any]:
    return {
        "_id": sid,
        "season": season,
        "category_code": "COC",
        "session_type": "COMPETITION",
        "type": "INDIVIDUAL",
        "gender": "M",
        "event_id": event_id,
        "event_place": place,
        "event_country": "AUT",
        "date": date_str,
        "time": time_str,
        "title": f"{place} Individual",
        "is_cancelled": False,
        "results_status": results_status,
        "results_data": {"results": results if results is not None else []},
    }


class TestFantasyPkStage1(unittest.IsolatedAsyncioTestCase):
    async def test_historical_official_gameweeks_do_not_block_upcoming(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        past_date = (now - datetime.timedelta(days=60)).date().isoformat()
        future_date = (now + datetime.timedelta(days=14)).date().isoformat()

        await db["sessions"].insert_many([
            _make_coc_session(
                "HIST_1",
                "stams_hist",
                "Stams",
                past_date,
                results_status="OFFICIAL",
                results=[{"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"}],
            ),
            _make_coc_session(
                "FUT_1",
                "engelberg_fut",
                "Engelberg",
                future_date,
                results_status="",
                results=[],
            ),
        ])

        with patch("app.services.fantasy_pk.gameweek_service.settings.PK_SEASON_START_UTC", ""):
            gws = await sync_pk_gameweeks_from_sessions(db, season="2027")
            state = await get_editing_window_state(db, season="2027")

        by_id = {g["_id"]: g for g in gws}
        self.assertEqual(by_id["2027_HIST_1"]["status"], PK_GAMEWEEK_SCORED)
        self.assertTrue(by_id["2027_HIST_1"]["historical_skipped"])
        self.assertEqual(by_id["2027_FUT_1"]["status"], PK_GAMEWEEK_UPCOMING)
        self.assertFalse(state["is_locked"])
        self.assertEqual(state["next_upcoming_gw"]["_id"], "2027_FUT_1")
        self.assertIsNone(state["active_locked_gw"])

    async def test_cutoff_date_skips_incomplete_preseason_gameweek(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        past_dt = now - datetime.timedelta(days=30)
        cutoff_dt = now - datetime.timedelta(days=10)
        future_dt = now + datetime.timedelta(days=10)

        await db["sessions"].insert_many([
            _make_coc_session(
                "PRE_1",
                "preseason_ev",
                "Hinterzarten",
                past_dt.date().isoformat(),
                results_status="PROVISIONAL",
                results=[],
            ),
            _make_coc_session(
                "FUT_2",
                "winter_ev",
                "Zakopane",
                future_dt.date().isoformat(),
                results_status="",
                results=[],
            ),
        ])

        gws = await sync_pk_gameweeks_from_sessions(
            db,
            season="2027",
            season_start_utc=cutoff_dt,
        )
        by_id = {g["_id"]: g for g in gws}
        self.assertEqual(by_id["2027_PRE_1"]["status"], PK_GAMEWEEK_SCORED)
        self.assertTrue(by_id["2027_PRE_1"]["historical_skipped"])
        self.assertEqual(by_id["2027_FUT_2"]["status"], PK_GAMEWEEK_UPCOMING)

    async def test_past_gameweek_with_eligible_club_remains_locked(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        past_dt = now - datetime.timedelta(days=3)
        future_dt = now + datetime.timedelta(days=7)

        await db["sessions"].insert_many([
            _make_coc_session(
                "ACT_1",
                "active_ev",
                "Klingenthal",
                past_dt.date().isoformat(),
                results_status="OFFICIAL",
                results=[{"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"}],
            ),
            _make_coc_session(
                "FUT_3",
                "next_ev",
                "Titisee",
                future_dt.date().isoformat(),
                results_status="",
                results=[],
            ),
        ])
        await db["pk_clubs"].insert_one({
            "_id": "club_1",
            "user_id": "u1",
            "created_at": past_dt - datetime.timedelta(days=2),
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1005, 1006, 1007, 1008],
            "captain_fis_code": 1001,
        })

        with patch("app.services.fantasy_pk.gameweek_service.settings.PK_SEASON_START_UTC", ""):
            state = await get_editing_window_state(db, season="2027")

        self.assertTrue(state["is_locked"])
        self.assertEqual(state["active_locked_gw"]["_id"], "2027_ACT_1")
        self.assertEqual(state["active_locked_gw"]["status"], PK_GAMEWEEK_LOCKED)

    async def test_score_gameweek_auto_updates_missing_prices_and_is_idempotent(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        past_dt = now - datetime.timedelta(days=2)

        await db["pk_gameweeks"].insert_one({
            "_id": "2027_gw1",
            "season": "2027",
            "status": PK_GAMEWEEK_LOCKED,
            "deadline_utc": past_dt,
            "session_ids": ["SESS_GW1"],
        })
        await db["sessions"].insert_one(
            _make_coc_session(
                "SESS_GW1",
                "gw1",
                "Engelberg",
                past_dt.date().isoformat(),
                results_status="OFFICIAL",
                results=[{"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"}],
            )
        )
        await db["pk_clubs"].insert_one({
            "_id": "club_1",
            "user_id": "u1",
            "created_at": past_dt - datetime.timedelta(days=1),
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1005, 1006, 1007, 1008],
            "captain_fis_code": 1001,
        })

        async def _fake_price_update(target_db, session_id: str):
            await target_db["pk_price_history"].insert_one({"session_id": session_id, "fis_code": 1001})
            return {"status": "updated", "session_id": session_id, "updated_count": 1}

        with patch(
            "app.services.fantasy_pk.scoring_service.update_pk_prices_for_session",
            new=AsyncMock(side_effect=_fake_price_update),
        ) as mock_update:
            res1 = await score_gameweek(db, "2027_gw1")
            self.assertEqual(res1["status"], "scored")
            self.assertTrue(res1["prices_ready"])
            self.assertEqual(mock_update.await_count, 1)
            gw_after = await db["pk_gameweeks"].find_one({"_id": "2027_gw1"})
            self.assertEqual(gw_after["status"], PK_GAMEWEEK_SCORED)

            # Drugie wywołanie jest idempotentne — nie przelicza cen ponownie.
            res2 = await score_gameweek(db, "2027_gw1")
            self.assertEqual(res2["status"], "scored")
            self.assertTrue(res2["prices_ready"])
            self.assertEqual(mock_update.await_count, 1)
            self.assertEqual(res2["price_updates"], [])

    async def test_score_gameweek_keeps_locked_when_prices_missing_after_update(self):
        db = _FakeDB()
        now = datetime.datetime.now(datetime.timezone.utc)
        past_dt = now - datetime.timedelta(days=2)

        await db["pk_gameweeks"].insert_one({
            "_id": "2027_gw_fail",
            "season": "2027",
            "status": PK_GAMEWEEK_LOCKED,
            "deadline_utc": past_dt,
            "session_ids": ["SESS_FAIL"],
        })
        await db["sessions"].insert_one(
            _make_coc_session(
                "SESS_FAIL",
                "gw_fail",
                "Engelberg",
                past_dt.date().isoformat(),
                results_status="OFFICIAL",
                results=[{"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"}],
            )
        )

        with patch(
            "app.services.fantasy_pk.scoring_service.update_pk_prices_for_session",
            new=AsyncMock(return_value={"status": "no_valid_participants", "session_id": "SESS_FAIL"}),
        ):
            res = await score_gameweek(db, "2027_gw_fail")

        self.assertEqual(res["status"], "prices_pending")
        self.assertFalse(res["prices_ready"])
        self.assertEqual(res["missing_price_session_ids"], ["SESS_FAIL"])
        gw_after = await db["pk_gameweeks"].find_one({"_id": "2027_gw_fail"})
        self.assertEqual(gw_after["status"], PK_GAMEWEEK_LOCKED)


if __name__ == "__main__":
    unittest.main()
