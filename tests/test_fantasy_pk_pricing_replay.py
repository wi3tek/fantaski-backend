import copy
import datetime
import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from bson import ObjectId
from fastapi import HTTPException
from pymongo import DeleteMany, UpdateOne
from starlette.requests import Request

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("APP_ENV", "test")

from app.controller.athletes_controller import (
    find_athlete,
    get_athlete_engine_price_history,
    get_athlete_pk_price_history,
    get_athlete_price_history,
)
from app.controller.fantasy_pk_controller import (
    ReplayPkPricesRequest,
    admin_replay_pk_prices,
    admin_replay_pk_prices_status,
)
from app.controller.stats_controller import get_athletes_with_prices
from app.services.auth_service import Role
from app.services.fantasy_pk.club_service import get_my_club_details, get_transfer_market, save_my_club
from app.services.fantasy_pk.pricing_engine import (
    PricingReplayBusyError,
    _advance_ema_on_participation,
    _compute_cross_tier_weighted_avg,
    _compute_price_from_weighted_avg,
    _decay_ema_on_absence,
    _delta_from_performance_diff,
    _expected_points_for_price,
    acquire_pricing_replay_lock,
    ensure_debutant_pk_prices,
    ensure_engine_prices_bootstrapped,
    get_pricing_replay_status,
    get_tier_prices_map,
    release_pricing_replay_lock,
    replay_season_prices,
    replay_seasons_prices,
    seed_pk_prices,
    update_engine_tier_prices_for_session,
    update_pk_prices_for_session,
)
from app.services.recent_form import fetch_recent_form_map


def _extract_nested_values(obj: Any, parts: list[str]) -> tuple[bool, list[Any]]:
    """Wyciąga wartości dla ścieżki z obsługą tablic (np. results_data.results.fis_code i results.0)."""
    if not parts:
        return True, [obj]
    head = parts[0]
    tail = parts[1:]

    if isinstance(obj, list):
        if head.isdigit():
            idx = int(head)
            if 0 <= idx < len(obj):
                return _extract_nested_values(obj[idx], tail)
            return False, []
        found_any = False
        collected: list[Any] = []
        for item in obj:
            ok, vals = _extract_nested_values(item, parts)
            if ok:
                found_any = True
                collected.extend(vals)
        return found_any, collected

    if isinstance(obj, dict) and head in obj:
        return _extract_nested_values(obj[head], tail)

    return False, []


def _set_nested(doc: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = doc
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _match_scalar(val: Any, cond: Any) -> bool:
    if isinstance(cond, dict):
        for op, expected in cond.items():
            if op == "$in":
                if isinstance(val, list):
                    if not any(v in expected for v in val):
                        return False
                elif val not in expected:
                    return False
            elif op == "$nin":
                if isinstance(val, list):
                    if any(v in expected for v in val):
                        return False
                elif val in expected:
                    return False
            elif op == "$ne":
                if val == expected:
                    return False
            elif op == "$lt":
                if val is None or not (val < expected):
                    return False
            elif op == "$lte":
                if val is None or not (val <= expected):
                    return False
            elif op == "$gt":
                if val is None or not (val > expected):
                    return False
            elif op == "$gte":
                if val is None or not (val >= expected):
                    return False
            elif op == "$exists":
                continue
            elif op == "$not":
                if isinstance(expected, dict) and "$regex" in expected:
                    flags = re.IGNORECASE if "i" in str(expected.get("$options") or "") else 0
                    if val is not None and re.search(expected["$regex"], str(val), flags):
                        return False
            else:
                return False
        return True
    if isinstance(val, list):
        return cond in val
    return val == cond


def _matches_query(doc: dict, query: dict | None) -> bool:
    if not query:
        return True
    for k, cond in query.items():
        if k == "$or" and isinstance(cond, list):
            if not any(_matches_query(doc, branch) for branch in cond):
                return False
            continue
        exists, vals = _extract_nested_values(doc, k.split("."))
        if isinstance(cond, dict) and "$exists" in cond:
            if exists != bool(cond["$exists"]):
                return False
            rest = {op: v for op, v in cond.items() if op != "$exists"}
            if rest and not any(_match_scalar(v, rest) for v in vals):
                return False
        else:
            if not exists:
                if isinstance(cond, dict) and set(cond.keys()) <= {"$ne", "$nin"}:
                    continue
                return False
            if not any(_match_scalar(v, cond) for v in vals):
                return False
    return True


class _FakeCursor:
    def __init__(self, docs: list[dict]):
        self._docs = list(docs)

    def sort(self, spec, direction: int | None = None):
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

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    def skip(self, n: int):
        self._docs = self._docs[n:]
        return self

    async def to_list(self, length: int = 1000) -> list[dict]:
        return [copy.deepcopy(d) for d in self._docs[:length]]


class _FakeUpdateResult:
    def __init__(self, modified_count: int):
        self.modified_count = modified_count


class _FakeDeleteResult:
    def __init__(self, deleted_count: int):
        self.deleted_count = deleted_count


class _FakeCollection:
    def __init__(self, initial: list[dict] | None = None):
        self.docs: list[dict] = [copy.deepcopy(d) for d in (initial or [])]

    def find(self, query: dict | None = None, projection: dict | None = None):
        matched = [d for d in self.docs if _matches_query(d, query)]
        return _FakeCursor(matched)

    async def find_one(
        self,
        query: dict | None = None,
        projection: dict | None = None,
        sort: list | None = None,
    ) -> dict | None:
        matched = [d for d in self.docs if _matches_query(d, query)]
        if sort:
            for field, direction in reversed(sort):
                matched.sort(
                    key=lambda d: (d.get(field) is None, d.get(field)),
                    reverse=(direction < 0),
                )
        return copy.deepcopy(matched[0]) if matched else None

    async def count_documents(self, query: dict | None = None, limit: int = 0) -> int:
        matched = [d for d in self.docs if _matches_query(d, query)]
        if limit > 0:
            return min(len(matched), limit)
        return len(matched)

    async def distinct(self, field: str, query: dict | None = None) -> list:
        matched = [d for d in self.docs if _matches_query(d, query)]
        vals: list = []
        seen = set()
        parts = field.split(".")
        for d in matched:
            ok, extracted = _extract_nested_values(d, parts)
            if not ok:
                continue
            for v in extracted:
                if v is not None and v not in seen:
                    seen.add(v)
                    vals.append(v)
        return vals

    async def insert_one(self, doc: dict) -> None:
        copy_doc = copy.deepcopy(doc)
        if "_id" not in copy_doc:
            copy_doc["_id"] = ObjectId()
        self.docs.append(copy_doc)

    async def insert_many(self, docs: list[dict], ordered: bool = False) -> None:
        for d in docs:
            await self.insert_one(d)

    async def update_one(
        self,
        query: dict,
        update: dict,
        upsert: bool = False,
    ) -> _FakeUpdateResult:
        for d in self.docs:
            if _matches_query(d, query):
                if "$set" in update:
                    for k, v in update["$set"].items():
                        _set_nested(d, k, copy.deepcopy(v))
                if "$push" in update:
                    for k, v in update["$push"].items():
                        cur = d.get(k)
                        if not isinstance(cur, list):
                            cur = []
                        cur.append(copy.deepcopy(v))
                        d[k] = cur
                return _FakeUpdateResult(1)
        if upsert:
            new_doc: dict = {}
            for k, v in query.items():
                if not isinstance(v, dict):
                    _set_nested(new_doc, k, v)
            if "$set" in update:
                for k, v in update["$set"].items():
                    _set_nested(new_doc, k, copy.deepcopy(v))
            if "$push" in update:
                for k, v in update["$push"].items():
                    new_doc[k] = [copy.deepcopy(v)]
            self.docs.append(new_doc)
            return _FakeUpdateResult(1)
        return _FakeUpdateResult(0)

    async def delete_many(self, query: dict) -> _FakeDeleteResult:
        before = len(self.docs)
        self.docs = [d for d in self.docs if not _matches_query(d, query)]
        return _FakeDeleteResult(before - len(self.docs))

    async def bulk_write(self, ops: list, ordered: bool = False) -> None:
        for op in ops:
            if isinstance(op, UpdateOne):
                await self.update_one(op._filter, op._doc, upsert=bool(op._upsert))
            elif isinstance(op, DeleteMany):
                await self.delete_many(op._filter)


class _FakeDB:
    def __init__(self):
        self._cols: dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        if name not in self._cols:
            self._cols[name] = _FakeCollection()
        return self._cols[name]


def _make_session(
    sid: str,
    category_code: str,
    season: str,
    date_str: str,
    place: str,
    results: list[dict],
    time_str: str = "13:00",
    session_type: str = "COMPETITION",
    race_type: str = "IND",
) -> dict:
    return {
        "_id": sid,
        "season": season,
        "category_code": category_code,
        "session_type": session_type,
        "type": race_type,
        "gender": "M",
        "event_place": place,
        "date": date_str,
        "time": time_str,
        "title": f"{place} {category_code}",
        "is_cancelled": False,
        "results_status": "OFFICIAL",
        "results_data": {"results": results},
    }


def _make_request(db: _FakeDB, path: str = "/athletes/1001/engine-price-history") -> Request:
    return Request({
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "app": SimpleNamespace(database=db),
    })


class TestCrossTierPricingAndReplay2027(unittest.IsolatedAsyncioTestCase):
    async def _build_fixture_db(self) -> _FakeDB:
        db = _FakeDB()
        await db["athletes"].insert_many([
            {"fis_code": 1001, "full_name": "WC Regular", "country_code": "AUT", "status": "Active", "isDisabled": False},
            {"fis_code": 1002, "full_name": "COC Star", "country_code": "POL", "status": "Active", "isDisabled": False},
            {"fis_code": 1003, "full_name": "FC Leader", "country_code": "GER", "status": "Active", "isDisabled": False},
            {"fis_code": 1004, "full_name": "COC Mid", "country_code": "NOR", "status": "Active", "isDisabled": False},
            {"fis_code": 1005, "full_name": "Late Debutant", "country_code": "SLO", "status": "Active", "isDisabled": False},
            {"fis_code": 2001, "full_name": "Retired Legend", "country_code": "FIN", "status": "Inactive", "isDisabled": False},
            {"fis_code": 2002, "full_name": "Disabled Jumper", "country_code": "SUI", "status": "Active", "isDisabled": True},
            {"fis_code": 2003, "full_name": "No History Kid", "country_code": "JPN", "status": "Active", "isDisabled": False},
        ])

        await db["sessions"].insert_many([
            # Sezon 2026 (przedsezonowe dla 2027)
            _make_session(
                "2026_WC_1", "WC", "2026", "2026-03-15", "Planica",
                [
                    {"fis_code": 1001, "rank": 10, "status": "CLASSIFIED"},  # 26 pkt WC -> w COC waga 1.60
                    {"fis_code": 2001, "rank": 1, "status": "CLASSIFIED"},   # nieaktywny -> zero wycen!
                ],
            ),
            _make_session(
                "2026_COC_1", "COC", "2026", "2026-03-10", "Zakopane",
                [
                    {"fis_code": 1002, "rank": 1, "status": "CLASSIFIED"},   # 100 pkt COC
                    {"fis_code": 1004, "rank": 20, "status": "CLASSIFIED"},  # 11 pkt COC
                    {"fis_code": 2002, "rank": 2, "status": "CLASSIFIED"},   # isDisabled=True -> zero wycen!
                ],
            ),
            _make_session(
                "2026_FC_1", "FC", "2026", "2026-03-01", "Szczyrk",
                [
                    {"fis_code": 1003, "rank": 1, "status": "CLASSIFIED"},   # 100 pkt FC -> w COC waga 0.45
                ],
            ),
            # Sezon 2027 (chronologiczne konkursy do replayu)
            _make_session(
                "2027_WC_1", "WC", "2027", "2026-11-22", "Lillehammer",
                [
                    {"fis_code": 1001, "rank": 2, "status": "CLASSIFIED"},   # 80 pkt WC -> wzrost ceny WC
                    {"fis_code": 1002, "rank": 15, "status": "CLASSIFIED"},  # awans z COC do WC (debiut w WC!)
                ],
            ),
            _make_session(
                "2027_COC_1", "COC", "2027", "2026-12-06", "Ruka",
                [
                    {"fis_code": 1001, "rank": 3, "status": "CLASSIFIED"},   # spadkowicz z WC (60 pkt)
                    {"fis_code": 1002, "rank": 25, "status": "CLASSIFIED"},  # słabszy występ lidera COC (6 pkt)
                    {"fis_code": 1003, "rank": 8, "status": "CLASSIFIED"},   # lider FC punktujący w COC (32 pkt)
                    {"fis_code": 1005, "rank": 5, "status": "CLASSIFIED"},   # debiutant bez startów przed 2027 (45 pkt)
                ],
            ),
            _make_session(
                "2027_COC_2", "COC", "2027", "2026-12-13", "Engelberg",
                [
                    {"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"},   # 100 pkt COC -> dalszy wzrost
                    {"fis_code": 1003, "rank": 12, "status": "CLASSIFIED"},  # 22 pkt COC
                    {"fis_code": 2001, "rank": 10, "status": "CLASSIFIED"},  # nieaktywny -> ignorowany
                ],
            ),
            _make_session(
                "2027_FC_1", "FC", "2027", "2026-12-19", "Notodden",
                [
                    {"fis_code": 1003, "rank": 1, "status": "CLASSIFIED"},   # 100 pkt FC
                ],
            ),
        ])

        # Chronione kolekcje, które NIE mogą zostać zmodyfikowane przez replay
        await db["esm_price_snapshots"].insert_one({
            "run_id": "run_1",
            "fis_code": 1001,
            "season": "2027",
            "price": 1.8,
        })
        await db["pk_clubs"].insert_one({
            "_id": ObjectId(),
            "user_id": "user_1",
            "name": "Saved Club",
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1001, 1002, 1003, 1004],
            "bank_balance": 0.4,
            "total_points": 120,
        })
        await db["pk_gameweeks"].insert_one({
            "_id": "2027_2027_COC_1",
            "season": "2027",
            "status": "SCORED",
        })
        await db["pk_score_ledger"].insert_one({
            "club_id": "c1",
            "gameweek_id": "2027_2027_COC_1",
            "final_pts": 120,
        })
        return db

    async def test_cross_tier_weights_and_inactive_exclusion(self):
        db = await self._build_fixture_db()
        pre_wc = await db["sessions"].find({"_id": "2026_WC_1"}).to_list(length=5)
        pre_coc = await db["sessions"].find({"_id": "2026_COC_1"}).to_list(length=5)
        pre_fc = await db["sessions"].find({"_id": "2026_FC_1"}).to_list(length=5)

        coc_avgs = _compute_cross_tier_weighted_avg({"COC": pre_coc, "WC": pre_wc, "FC": pre_fc}, "COC")
        wc_avgs = _compute_cross_tier_weighted_avg({"COC": pre_coc, "WC": pre_wc, "FC": pre_fc}, "WC")

        # Spadkowicz z WC (10. m-ce = 26 pkt * 1.60) nie ląduje na dnie stawki w COC (wyższy niż 1004 z 20. m-ca COC)
        self.assertGreater(coc_avgs[1001], coc_avgs[1004])
        # Lider FC (1. m-ce = 100 pkt * 0.45) dostaje sensowną wycenę startową w COC (> 0.1)
        fc_leader_coc_price = _compute_price_from_weighted_avg(coc_avgs[1003], has_starts=True)
        self.assertGreaterEqual(fc_leader_coc_price, 0.5)
        # Awans z COC (100 pkt * 0.55) do WC daje wycenę wyższą niż 0.1 w WC
        coc_star_wc_price = _compute_price_from_weighted_avg(wc_avgs[1002], has_starts=True)
        self.assertGreater(coc_star_wc_price, 0.5)

        seed_res = await seed_pk_prices(db)
        self.assertEqual(seed_res["status"], "seeded")
        priced_ids = {d["_id"] for d in db["pk_athletes_prices"].docs}
        self.assertIn(1001, priced_ids)
        self.assertIn(1002, priced_ids)
        self.assertIn(1003, priced_ids)
        self.assertNotIn(2001, priced_ids)  # Inactive
        self.assertNotIn(2002, priced_ids)  # isDisabled
        self.assertNotIn(2003, priced_ids)  # Brak historii startów

    async def test_replay_season_2027_chronological_idempotent_and_isolated(self):
        db = await self._build_fixture_db()
        esm_before = copy.deepcopy(db["esm_price_snapshots"].docs)
        clubs_before = copy.deepcopy(db["pk_clubs"].docs)
        gws_before = copy.deepcopy(db["pk_gameweeks"].docs)
        ledger_before = copy.deepcopy(db["pk_score_ledger"].docs)

        res1 = await replay_season_prices(db, season="2027", tiers=("COC", "WC", "FC"))
        self.assertEqual(res1["status"], "replayed")
        self.assertEqual(res1["tiers"]["COC"]["competitions_replayed"], 2)
        self.assertEqual(res1["tiers"]["WC"]["competitions_replayed"], 1)
        self.assertEqual(res1["tiers"]["FC"]["competitions_replayed"], 1)

        # Sprawdź chronologię i ceny dla 1001 w COC: seed sprzed 2027 + 2027_COC_1 + 2027_COC_2
        coc_1001 = await db["pk_athletes_prices"].find_one({"_id": 1001})
        self.assertIsNotNone(coc_1001)
        hist_1001 = coc_1001["price_history"]
        self.assertEqual([e["source"] for e in hist_1001], ["seed", "competition", "competition"])
        self.assertEqual(hist_1001[0]["date"], "2026-12-05")
        self.assertEqual(hist_1001[1]["session_id"], "2027_COC_1")
        self.assertEqual(hist_1001[2]["session_id"], "2027_COC_2")
        self.assertGreater(hist_1001[2]["price"], hist_1001[0]["price"])

        # Debiutant 1005 pojawił się w COC dopiero w 2027_COC_1 -> brak sztucznego seed sprzed sezonu
        coc_1005 = await db["pk_athletes_prices"].find_one({"_id": 1005})
        self.assertIsNotNone(coc_1005)
        self.assertEqual([e["session_id"] for e in coc_1005["price_history"]], ["2027_COC_1"])

        # W WC wyceny mają tylko uczestnicy WC (1001 od seed, 1002 po awansie w 2027_WC_1), bez 1004/2001/2003
        wc_ids = {d["fis_code"] for d in db["engine_tier_prices"].docs if d["tier"] == "WC"}
        self.assertEqual(wc_ids, {1001, 1002})
        fc_ids = {d["fis_code"] for d in db["engine_tier_prices"].docs if d["tier"] == "FC"}
        self.assertEqual(fc_ids, {1003})

        # Nieaktywni i bez historii nigdy nie dostają wycen w żadnej kolekcji
        all_coc_ids = {d["_id"] for d in db["pk_athletes_prices"].docs}
        self.assertTrue({2001, 2002, 2003}.isdisjoint(all_coc_ids))
        self.assertTrue({2001, 2002, 2003}.isdisjoint(wc_ids))
        self.assertTrue({2001, 2002, 2003}.isdisjoint(fc_ids))

        # Idempotencja drugiego replayu
        res2 = await replay_season_prices(db, season="2027", tiers=("COC", "WC", "FC"))
        self.assertEqual(res2["tiers"], res1["tiers"])
        coc_1001_after = await db["pk_athletes_prices"].find_one({"_id": 1001})
        self.assertEqual(len(coc_1001_after["price_history"]), 3)
        self.assertEqual(
            await db["pk_price_history"].count_documents({"fis_code": 1001}),
            2,
        )
        self.assertEqual(
            await db["engine_tier_price_history"].count_documents({"tier": "WC", "fis_code": 1001}),
            1,
        )

        # Idempotencja hooka pojedynczej sesji po replayu
        idem_wc = await update_engine_tier_prices_for_session(db, "2027_WC_1")
        self.assertEqual(idem_wc["status"], "already_processed")
        idem_coc = await update_pk_prices_for_session(db, "2027_COC_1")
        self.assertEqual(idem_coc["status"], "already_processed")

        # Chronione kolekcje pozostały w 100% nietknięte
        self.assertEqual(db["esm_price_snapshots"].docs, esm_before)
        self.assertEqual(db["pk_clubs"].docs, clubs_before)
        self.assertEqual(db["pk_gameweeks"].docs, gws_before)
        self.assertEqual(db["pk_score_ledger"].docs, ledger_before)

    async def test_multi_tier_form_club_service_and_unlocked_endpoints(self):
        db = await self._build_fixture_db()
        await replay_season_prices(db, season="2027", tiers=("COC", "WC", "FC"))

        # 1. Wielocyklowa forma WC / COC / FC (zero N+1)
        with patch("app.services.recent_form.get_current_fis_season_code", return_value="2027"):
            form_map = await fetch_recent_form_map(
                db,
                fis_codes=[1001, 1002, 1003],
                categories=["COC"],
                include_tiers=("COC", "WC", "FC"),
            )
        self.assertEqual(form_map["1001"]["recent_ranks"], [3, 1])
        self.assertEqual(form_map["1001"]["recent_ranks_wc"], [2])
        self.assertEqual(form_map["1001"]["recent_ranks_fc"], [])
        self.assertEqual(form_map["1003"]["recent_ranks"], [8, 12])
        self.assertEqual(form_map["1003"]["recent_ranks_fc"], [1])

        # 2. Transfer market i My Club zwracają multi-formę oraz recent_price_history
        with (
            patch("app.services.fantasy_pk.club_service.get_cached_value", return_value=None),
            patch("app.services.fantasy_pk.club_service.set_cached_value"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_pk_gameweeks", new=AsyncMock(return_value=[])),
            patch("app.services.recent_form.get_current_fis_season_code", return_value="2027"),
        ):
            market = await get_transfer_market(db)

        by_fc = {a["fis_code"]: a for a in market["athletes"]}
        self.assertIn(1001, by_fc)
        self.assertEqual(by_fc[1001]["recent_ranks"], [3, 1])
        self.assertEqual(by_fc[1001]["recent_ranks_wc"], [2])
        self.assertEqual(len(by_fc[1001]["recent_price_history"]), 3)
        self.assertEqual(by_fc[1001]["recent_price_history"][-1]["event_place"], "Engelberg")

        user_id = ObjectId()
        await db["pk_clubs"].delete_many({})
        await db["pk_clubs"].insert_one({
            "_id": ObjectId(),
            "user_id": str(user_id),
            "name": "Forma PK",
            "starters": [1001, 1002, 1003, 1004],
            "bench": [1005, 1002, 1003, 1004],
            "captain_fis_code": 1001,
            "bank_balance": 0.5,
            "created_at": datetime.datetime.now(datetime.timezone.utc),
        })
        with (
            patch("app.services.fantasy_pk.club_service.get_editing_window_state", new=AsyncMock(return_value={
                "is_locked": False,
                "reason": "",
                "next_upcoming_gw": None,
                "active_locked_gw": None,
                "gameweeks": [],
            })),
            patch("app.services.recent_form.get_current_fis_season_code", return_value="2027"),
        ):
            club_details = await get_my_club_details(db, {"_id": user_id})
        starter_1001 = club_details["club"]["starters_details"][0]
        self.assertEqual(starter_1001["recent_ranks"], [3, 1])
        self.assertEqual(starter_1001["recent_ranks_wc"], [2])
        self.assertEqual(len(starter_1001["recent_price_history"]), 3)

        # 3. Odblokowane endpointy dla zwykłego zalogowanego użytkownika (Role.USER)
        #    + próg X=3 startów na cykl/sezon w profilu skoczka + pełne odcięcie ESM dla niepodpiętych kont
        regular_user = {"_id": str(user_id), "role": Role.USER}
        pro_no_esm = {"_id": str(user_id), "role": Role.USER_PRO}
        esm_linked_user = {
            "_id": str(user_id),
            "role": Role.USER,
            "esm_integration": {"connected": True, "team_id": "t_123"},
        }
        req = _make_request(db)

        pk_hist_1001 = await get_athlete_pk_price_history(1001, req, season=None, user=regular_user)
        self.assertTrue(pk_hist_1001["has_pk_history"])
        self.assertEqual(len(pk_hist_1001["points"]), 3)

        # Przed osiągnięciem progu 3 startów w danym cyklu i sezonie profil nie pokazuje ceny tego cyklu
        engine_1001_below = await get_athlete_engine_price_history(1001, req, season=None, user=regular_user)
        self.assertFalse(engine_1001_below["has_history"])
        self.assertEqual(engine_1001_below["available_tiers"], [])
        self.assertIsNone(engine_1001_below["default_tier"])

        # Dobieramy starty w sezonie 2027, tak aby:
        # - 1001 miał 3 starty WC (wcześniej 1 + 2 = 3), ale tylko 2 starty COC (< 3!) -> domyślnie WC, bez COC
        # - 1002 miał 3 starty WC oraz 3 starty COC -> oba cykle, default_tier="WC"
        # - 1003 miał 4 starty COC oraz 3 starty FC -> ["COC", "FC"], default_tier="COC"
        await db["sessions"].insert_many([
            _make_session(
                "2027_WC_2", "WC", "2027", "2026-11-29", "Ruka",
                [
                    {"fis_code": 1001, "rank": 3, "status": "CLASSIFIED"},
                    {"fis_code": 1002, "rank": 12, "status": "CLASSIFIED"},
                ],
            ),
            _make_session(
                "2027_WC_3", "WC", "2027", "2026-12-05", "Wisla",
                [
                    {"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"},
                    {"fis_code": 1002, "rank": 10, "status": "CLASSIFIED"},
                ],
            ),
            _make_session(
                "2027_COC_3", "COC", "2027", "2026-12-20", "Engelberg",
                [
                    {"fis_code": 1002, "rank": 4, "status": "CLASSIFIED"},
                    {"fis_code": 1003, "rank": 6, "status": "CLASSIFIED"},
                ],
            ),
            _make_session(
                "2027_COC_4", "COC", "2027", "2026-12-27", "Engelberg",
                [
                    {"fis_code": 1002, "rank": 2, "status": "CLASSIFIED"},
                    {"fis_code": 1003, "rank": 5, "status": "CLASSIFIED"},
                ],
            ),
            _make_session(
                "2027_FC_2", "FC", "2027", "2026-12-21", "Notodden",
                [{"fis_code": 1003, "rank": 2, "status": "CLASSIFIED"}],
            ),
            _make_session(
                "2027_FC_3", "FC", "2027", "2026-12-28", "Szczyrk",
                [{"fis_code": 1003, "rank": 1, "status": "CLASSIFIED"}],
            ),
        ])

        multi_res = await replay_seasons_prices(db, seasons=["2026", "2027"], tiers=("COC", "WC", "FC"))
        self.assertEqual(multi_res["seasons"], ["2026", "2027"])

        engine_1001 = await get_athlete_engine_price_history(1001, req, season=None, user=regular_user)
        self.assertTrue(engine_1001["has_history"])
        self.assertEqual(engine_1001["available_tiers"], ["WC"])
        self.assertEqual(engine_1001["default_tier"], "WC")
        self.assertNotIn("COC", engine_1001["series"])
        self.assertNotIn("FC", engine_1001["series"])
        self.assertEqual(len(engine_1001["series"]["WC"]["points"]), 4)  # 1x seed + 3x konkurs WC

        engine_1002 = await get_athlete_engine_price_history(1002, req, season=None, user=regular_user)
        self.assertEqual(engine_1002["available_tiers"], ["WC", "COC"])
        self.assertEqual(engine_1002["default_tier"], "WC")

        engine_1003 = await get_athlete_engine_price_history(1003, req, season=None, user=regular_user)
        self.assertEqual(engine_1003["available_tiers"], ["COC", "FC"])
        self.assertEqual(engine_1003["default_tier"], "COC")
        self.assertNotIn("WC", engine_1003["series"])

        # Nieaktywny oraz bez historii -> puste serie i has_history=False
        engine_retired = await get_athlete_engine_price_history(2001, req, season=None, user=regular_user)
        self.assertFalse(engine_retired["has_history"])
        self.assertEqual(engine_retired["available_tiers"], [])
        pk_retired = await get_athlete_pk_price_history(2001, req, season=None, user=regular_user)
        self.assertFalse(pk_retired["has_pk_history"])

        engine_no_hist = await get_athlete_engine_price_history(2003, req, season=None, user=regular_user)
        self.assertFalse(engine_no_hist["has_history"])

        # ESM gating: nawet USER_PRO bez podpiętego team_id przez admina nie widzi danych ESM
        await db["esm_price_snapshots"].insert_one({
            "run_id": "run_2",
            "fis_code": 1001,
            "season": "2027",
            "price": 1.9,
            "captured_at": datetime.datetime(2026, 12, 1, 12, 0, tzinfo=datetime.timezone.utc),
        })
        await db["athletes"].update_one(
            {"fis_code": 1001},
            {"$set": {"price": 1.9, "previous_price": 1.8, "price_delta": 0.1}},
        )

        with self.assertRaises(HTTPException) as ctx_esm_hist:
            await get_athlete_price_history(1001, req, season=None, user=pro_no_esm)
        self.assertEqual(ctx_esm_hist.exception.status_code, 403)

        with self.assertRaises(HTTPException) as ctx_esm_list:
            await get_athletes_with_prices(req, user=pro_no_esm)
        self.assertEqual(ctx_esm_list.exception.status_code, 403)

        fake_repo = SimpleNamespace(
            find_by_fis_code=AsyncMock(
                side_effect=lambda *_args, **_kwargs: {
                    "fis_code": 1001,
                    "full_name": "WC Regular",
                    "country_code": "AUT",
                    "price": 1.9,
                    "previous_price": 1.8,
                    "price_delta": 0.1,
                    "price_updated_at": "2026-12-01T12:00:00Z",
                }
            )
        )
        fake_dicts = SimpleNamespace(get_flag_url=lambda cc: f"/flags/{cc}.png")
        athlete_no_esm = await find_athlete(req, 1001, repo=fake_repo, dictionaries=fake_dicts, current_user=pro_no_esm)
        self.assertNotIn("price", athlete_no_esm)
        self.assertNotIn("price_delta", athlete_no_esm)

        athlete_with_esm = await find_athlete(req, 1001, repo=fake_repo, dictionaries=fake_dicts, current_user=esm_linked_user)
        self.assertEqual(athlete_with_esm["price"], 1.9)

        esm_hist_ok = await get_athlete_price_history(1001, req, season=None, user=esm_linked_user)
        self.assertEqual(len(esm_hist_ok["points"]), 1)
        self.assertEqual(esm_hist_ok["points"][0]["price"], 1.9)

        with (
            patch("app.controller.stats_controller.get_cached_value", return_value=None),
            patch("app.controller.stats_controller.set_cached_value"),
            patch("app.controller.stats_controller.fetch_winter_cards_map", new=AsyncMock(return_value={})),
            patch("app.services.recent_form.get_current_fis_season_code", return_value="2027"),
        ):
            esm_list_ok = await get_athletes_with_prices(req, user=esm_linked_user)
        self.assertEqual([item["fis_code"] for item in esm_list_ok], [1001])

        # 4. Endpoint admina replay-prices (wielosezonowo)
        admin_res = await admin_replay_pk_prices(
            req,
            ReplayPkPricesRequest(seasons=["2026", "2027"], tiers=["COC", "WC", "FC"]),
            _admin={"_id": "admin_1", "role": Role.ADMIN},
        )
        self.assertEqual(admin_res["status"], "replayed")
        self.assertEqual(admin_res["seasons"], ["2026", "2027"])
        self.assertEqual(len(admin_res["seasons_results"]), 2)

    async def test_debutant_without_history_gets_default_price_on_startlist_or_training(self):
        db = await self._build_fixture_db()
        await db["athletes"].insert_one({
            "fis_code": 2004,
            "full_name": "Training Debutant",
            "country_code": "CZE",
            "status": "Active",
            "isDisabled": False,
        })
        await replay_season_prices(db, season="2027", tiers=("COC",))

        # Przed publikacją listy startowej / treningu brak wyceny dla 2003 i 2004
        self.assertIsNone(await db["pk_athletes_prices"].find_one({"_id": 2003}))
        self.assertIsNone(await db["pk_athletes_prices"].find_one({"_id": 2004}))

        future_date = (datetime.date.today() + datetime.timedelta(days=2)).isoformat()
        future_dl = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=2)
        upcoming_gw = {
            "_id": "2027_S_ZAK_NEXT",
            "season": "2027",
            "event_id": "zak_next_2027",
            "place": "Zakopane",
            "country": "POL",
            "start_date": future_date,
            "deadline_utc": future_dl,
            "status": "UPCOMING",
            "session_ids": ["S_ZAK_NEXT"],
        }
        # Sesja treningowa (brak QUA w COC!) z absolutnym debiutantem 2004
        await db["sessions"].insert_one({
            "_id": "S_ZAK_TR",
            "season": "2027",
            "event_id": "zak_next_2027",
            "event_place": "Zakopane",
            "category_code": "COC",
            "session_type": "TRAINING",
            "type": "IND",
            "gender": "M",
            "date": future_date,
            "is_cancelled": False,
            "results_data": {"results": [{"fis_code": 2004, "rank": 22}]},
        })

        # 1) get_transfer_market dopisuje aktywnych debiutantów z listy startowej (2003) i treningu (2004) po 0.1 mln,
        #    ale nigdy nie dopisuje nieaktywnego 2001 mimo obecności na liście startowej
        with (
            patch("app.services.fantasy_pk.club_service.get_cached_value", return_value=None),
            patch("app.services.fantasy_pk.club_service.set_cached_value"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_pk_gameweeks", new=AsyncMock(return_value=[upcoming_gw])),
            patch(
                "app.services.fantasy_pk.club_service.detect_start_list_fis_codes_for_event",
                new=AsyncMock(return_value=([1001, 2003, 2001], "Start List Zakopane")),
            ),
            patch("app.services.recent_form.get_current_fis_season_code", return_value="2027"),
        ):
            market = await get_transfer_market(db)

        by_fc = {a["fis_code"]: a for a in market["athletes"]}
        self.assertIn(2003, by_fc)
        self.assertEqual(by_fc[2003]["price"], 0.1)
        self.assertTrue(by_fc[2003]["on_start_list"])
        self.assertIn(2004, by_fc)
        self.assertEqual(by_fc[2004]["price"], 0.1)
        self.assertFalse(by_fc[2004]["on_start_list"])
        self.assertNotIn(2001, by_fc)

        # 2) save_my_club pozwala zapisać debiutanta nawet z czystej bazy (gdy nie było wcześniejszego wywołania rynku)
        await db["pk_athletes_prices"].delete_many({"_id": {"$in": [2003, 2004]}})
        # Dodajmy jeszcze jednego taniego zawodnika, żeby zmieścić się w budżecie 4.0 mln przy 8 skoczkach
        for extra_fc, cc in [(1006, "SUI"), (1007, "FIN"), (1008, "KAZ"), (1009, "USA")]:
            await db["athletes"].insert_one({
                "fis_code": extra_fc,
                "full_name": f"Budget {extra_fc}",
                "country_code": cc,
                "status": "Active",
                "isDisabled": False,
            })
            await db["pk_athletes_prices"].insert_one({
                "_id": extra_fc,
                "fis_code": extra_fc,
                "full_name": f"Budget {extra_fc}",
                "country_code": cc,
                "price": 0.2,
                "previous_price": 0.2,
                "price_delta": 0.0,
            })

        new_user = {"_id": ObjectId(), "name": "Debut Picker"}
        window_state = {
            "found": True,
            "is_locked": False,
            "reason": "",
            "next_upcoming_gw": upcoming_gw,
            "active_locked_gw": None,
            "gameweeks": [upcoming_gw],
        }
        with (
            patch("app.services.fantasy_pk.club_service.get_editing_window_state", new=AsyncMock(return_value=window_state)),
            patch("app.services.fantasy_pk.club_service.get_effective_pk_settings", new=AsyncMock(return_value={
                "transfer_policy": "2_no_bank",
                "free_transfers_per_gw": 2,
                "max_banked_transfers": 2,
                "bank_enabled": False,
                "deadline_basis": "COMPETITION",
                "deadline_offset_minutes": 0,
                "max_per_country": 3,
                "bonus_limits": {"FULL_SQUAD": 4, "CAPTAIN": 4, "WILDCARD": 2},
            })),
            patch(
                "app.services.fantasy_pk.club_service.detect_start_list_fis_codes_for_event",
                new=AsyncMock(return_value=([1001, 2003], "Start List Zakopane")),
            ),
            patch("app.services.recent_form.get_current_fis_season_code", return_value="2027"),
        ):
            saved = await save_my_club(
                db,
                new_user,
                name="Debiutanci PK",
                starters=[2003, 2004, 1004, 1005],
                bench=[1006, 1007, 1008, 1009],
                captain_fis_code=2003,
                gameweek_id="2027_S_ZAK_NEXT",
            )
        self.assertTrue(saved["has_club"])
        saved_by_fc = {p["fis_code"]: p for p in saved["club"]["starters_details"]}
        self.assertEqual(saved_by_fc[2003]["price"], 0.1)
        self.assertEqual(saved_by_fc[2004]["price"], 0.1)

    def test_tuned_dynamics_fix_dead_zone_and_soften_top_drops(self):
        # 0.2 mln: oczekiwane punkty są małe (~2-4 pkt), więc występ 0 pkt daje spadek,
        # a występ 12 pkt daje wyraźny wzrost (brak martwej strefy na dole skali)
        exp_low = _expected_points_for_price(0.2)
        self.assertLess(exp_low, 5.0)
        self.assertEqual(_delta_from_performance_diff(0.0 - exp_low, expected_pts=exp_low), -0.1)
        self.assertGreater(_delta_from_performance_diff(12.0 - exp_low, expected_pts=exp_low), 0.0)

        # Czołówka (1.5 oraz 2.0 mln): oczekiwania są przeskalowane pod realne średnie (max 75 pkt),
        # dzięki czemu solidne punkty w TOP6/podium (45 pkt dla 1.5, 80 pkt dla 2.0) nie powodują spadków
        exp_15 = _expected_points_for_price(1.5)
        exp_20 = _expected_points_for_price(2.0)
        self.assertLessEqual(exp_20, 60.0)
        self.assertGreaterEqual(_delta_from_performance_diff(45.0 - exp_15, expected_pts=exp_15), 0.0)
        self.assertGreaterEqual(_delta_from_performance_diff(80.0 - exp_20, expected_pts=exp_20), 0.0)

    def test_esm_aligned_ema_own_tier_priority_and_zero_prior(self):
        # 1) Zawodnik z zerami w wynikach dostaje dokładnie 0.1 (brak sztucznego podbicia przez prior)
        zero_wc = [
            _make_session(f"Z_WC_{i}", "WC", "2027", f"2026-12-0{i}", "Wisla", [{"fis_code": 9001, "rank": 40, "status": "CLASSIFIED"}])
            for i in range(1, 4)
        ]
        zero_avgs = _compute_cross_tier_weighted_avg({"WC": zero_wc, "COC": [], "FC": []}, "WC")
        self.assertEqual(zero_avgs[9001], 0.0)
        self.assertEqual(_compute_price_from_weighted_avg(zero_avgs[9001], has_starts=True), 0.1)

        # 2) Priorytet własnego cyklu: przy >=5 startach WC okazjonalny start w COC nie zniekształca ceny WC
        wc_sessions = [
            _make_session(f"P_WC_{i}", "WC", "2027", f"2026-12-{10+i}", "Ruka", [{"fis_code": 9002, "rank": 5, "status": "CLASSIFIED"}])
            for i in range(5)  # 5x 45 pkt WC
        ]
        coc_sessions_low = [
            _make_session("P_COC_1", "COC", "2027", "2026-11-15", "Engelberg", [{"fis_code": 9002, "rank": 35, "status": "CLASSIFIED"}])
        ]
        avgs_wc_only = _compute_cross_tier_weighted_avg({"WC": wc_sessions, "COC": []}, "WC")
        avgs_wc_plus_coc = _compute_cross_tier_weighted_avg({"WC": wc_sessions, "COC": coc_sessions_low}, "WC")
        self.assertEqual(avgs_wc_plus_coc[9002], avgs_wc_only[9002])

        # 3) EMA po starcie podnosi wycenę, a absencja wygasza ją łagodnie bez załamania do 0.1
        ema_after_podium, starts_after, p_after = _advance_ema_on_participation(10.0, 10.0, 80.0)
        self.assertGreater(ema_after_podium, 10.0)
        self.assertEqual(starts_after, 11.0)
        self.assertGreater(p_after, 0.5)

        decayed_ema, p_decayed = _decay_ema_on_absence(ema_after_podium, starts_after)
        self.assertLess(decayed_ema, ema_after_podium)
        self.assertGreater(decayed_ema, ema_after_podium * 0.85)
        self.assertGreaterEqual(p_decayed, 0.5)

    async def test_cold_db_auto_bootstrap_and_unified_tier_store(self):
        db = await self._build_fixture_db()
        # Dobieramy starty w 2027, tak aby 1001 osiągnął próg 3 startów WC (samonaprawa zimnej bazy w endpointzie)
        await db["sessions"].insert_many([
            _make_session(
                "2027_WC_2", "WC", "2027", "2026-11-29", "Ruka",
                [{"fis_code": 1001, "rank": 2, "status": "CLASSIFIED"}],
            ),
            _make_session(
                "2027_WC_3", "WC", "2027", "2026-12-05", "Wisla",
                [{"fis_code": 1001, "rank": 1, "status": "CLASSIFIED"}],
            ),
        ])
        self.assertEqual(await db["engine_tier_prices"].count_documents({}), 0)

        regular_user = {"_id": "u_cold", "role": Role.USER}
        req = _make_request(db)
        with patch("app.services.fantasy_pk.pricing_engine.get_current_fis_season_code", return_value="2027"):
            hist_res = await get_athlete_engine_price_history(1001, req, season=None, user=regular_user)

        self.assertTrue(hist_res["has_history"])
        self.assertEqual(hist_res["default_tier"], "WC")
        self.assertEqual(hist_res["available_tiers"], ["WC"])

        # Wszystkie 3 cykle (WC, COC, FC) są niezależnie dostępne w kanonicznym `engine_tier_prices`
        wc_map = await get_tier_prices_map(db, "WC")
        coc_map = await get_tier_prices_map(db, "COC")
        fc_map = await get_tier_prices_map(db, "FC")
        self.assertIn(1001, wc_map)
        self.assertIn(1001, coc_map)
        self.assertIn(1003, coc_map)
        self.assertIn(1003, fc_map)
        self.assertNotIn(1003, wc_map)

        # Ponowne wywołanie bootstrapu jest no-op
        with patch("app.services.fantasy_pk.pricing_engine.get_current_fis_season_code", return_value="2027"):
            second_boot = await ensure_engine_prices_bootstrapped(db)
        self.assertEqual(second_boot["status"], "already_ready")

    async def test_replay_db_lock_status_and_busy_conflict(self):
        db = await self._build_fixture_db()
        req = _make_request(db)
        admin_user = {"_id": "admin_1", "email": "admin@test", "role": Role.ADMIN}

        # Stan początkowy przed uruchomieniem
        initial_status = await admin_replay_pk_prices_status(req, _admin=admin_user)
        self.assertFalse(initial_status["is_running"])
        self.assertEqual(initial_status["status"], "idle")

        # Zajmujemy lock na bazie i sprawdzamy blokadę drugiego uruchomienia
        acquired = await acquire_pricing_replay_lock(
            db,
            owner="admin@test",
            seasons=["2027"],
            tiers=["WC"],
        )
        self.assertTrue(acquired)

        second_acquire = await acquire_pricing_replay_lock(
            db,
            owner="other@test",
            seasons=["2027"],
            tiers=["WC"],
        )
        self.assertFalse(second_acquire)

        running_status = await admin_replay_pk_prices_status(req, _admin=admin_user)
        self.assertTrue(running_status["is_running"])
        self.assertEqual(running_status["status"], "running")
        self.assertEqual(running_status["owner"], "admin@test")

        # Bezpośredni replay rzuca PricingReplayBusyError, a kontroler zwraca 409 Conflict
        with self.assertRaises(PricingReplayBusyError):
            await replay_seasons_prices(db, seasons=["2027"], tiers=["WC"], owner="other@test")

        with self.assertRaises(HTTPException) as ctx:
            await admin_replay_pk_prices(
                req,
                ReplayPkPricesRequest(seasons=["2027"], tiers=["WC"]),
                _admin=admin_user,
            )
        self.assertEqual(ctx.exception.status_code, 409)

        # Zwolnienie locka odblokowuje pełny replay i zapisuje status completed (100%)
        await release_pricing_replay_lock(db, status="completed", message="Done")
        res = await admin_replay_pk_prices(
            req,
            ReplayPkPricesRequest(seasons=["2027"], tiers=["WC"]),
            _admin=admin_user,
        )
        self.assertEqual(res["status"], "replayed")

        final_status = await get_pricing_replay_status(db)
        self.assertFalse(final_status["is_running"])
        self.assertEqual(final_status["status"], "completed")
        self.assertEqual(final_status["percent"], 100)


if __name__ == "__main__":
    unittest.main()
