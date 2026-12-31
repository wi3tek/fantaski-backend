import asyncio
import re
import unittest
from types import SimpleNamespace
from starlette.requests import Request

from app.controller.prediction_controller import (
    get_official_start_list,
    list_season_startlists_from_db,
    resolve_historical_startlist_codes,
)
from app.controller.stats_controller import (
    SessionSearchFilter,
    _is_empty_tournament_aggregate_session,
    get_sessions_list,
)
from app.services.stats.generate_standings import generate_standings_from_db


class _FakeDictionaryService:
    @staticmethod
    def get_flag_url(country):
        return f"/flags/{country}.png" if country else ""


class _FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, spec, *args, **kwargs):
        if isinstance(spec, list):
            for field, direction in reversed(spec):
                rev = direction == -1
                self._docs.sort(key=lambda d: str(d.get(field) or ""), reverse=rev)
        return self

    def limit(self, n):
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length=None):
        if length is None:
            return list(self._docs)
        return list(self._docs[:length])


class _FakeCollection:
    def __init__(self, docs):
        self._docs = list(docs)

    @staticmethod
    def _get_nested(doc, key):
        cur = doc
        for part in key.split("."):
            if isinstance(cur, dict):
                cur = cur.get(part)
            elif isinstance(cur, list) and part.isdigit():
                idx = int(part)
                cur = cur[idx] if idx < len(cur) else None
            else:
                return None
        return cur

    @staticmethod
    def _matches(doc, query):
        if not query:
            return True
        for key, val in query.items():
            if key == "$or":
                if not any(_FakeCollection._matches(doc, sub) for sub in val):
                    return False
                continue
            if key == "$nor":
                if any(_FakeCollection._matches(doc, sub) for sub in val):
                    return False
                continue
            doc_val = _FakeCollection._get_nested(doc, key)
            if isinstance(val, dict):
                if "$in" in val and doc_val not in val["$in"]:
                    return False
                if "$ne" in val and doc_val == val["$ne"]:
                    return False
                if "$gte" in val and (doc_val is None or str(doc_val) < str(val["$gte"])):
                    return False
                if "$lte" in val and (doc_val is None or str(doc_val) > str(val["$lte"])):
                    return False
                if "$exists" in val:
                    exists = doc_val is not None
                    if bool(val["$exists"]) != exists:
                        return False
                if "$regex" in val:
                    flags = re.IGNORECASE if "i" in str(val.get("$options") or "") else 0
                    if not re.search(val["$regex"], str(doc_val or ""), flags):
                        return False
            else:
                if doc_val != val:
                    return False
        return True

    def find(self, query=None, projection=None, sort=None):
        matched = [d for d in self._docs if self._matches(d, query)]
        return _FakeCursor(matched)

    async def find_one(self, query=None, projection=None, sort=None):
        matched = [d for d in self._docs if self._matches(d, query)]
        return matched[0] if matched else None

    def aggregate(self, pipeline):
        docs = list(self._docs)
        for stage in pipeline:
            if "$match" in stage:
                docs = [d for d in docs if self._matches(d, stage["$match"])]
            elif "$sort" in stage:
                for field, direction in reversed(list(stage["$sort"].items())):
                    if field in {"_session_bucket", "_has_results_sort"}:
                        continue
                    docs.sort(key=lambda d: str(d.get(field) or ""), reverse=(direction == -1))
            elif "$skip" in stage:
                docs = docs[stage["$skip"]:]
            elif "$limit" in stage:
                docs = docs[:stage["$limit"]]
        return _FakeCursor(docs)


class _FakeDb(dict):
    pass


def _make_dummy_request(db):
    return Request({
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "app": SimpleNamespace(database=db),
    })


class Stage2Tests(unittest.TestCase):
    def test_tcs_standings_sums_total_points_and_filters_non_tcs(self):
        sessions = [
            {
                "_id": "ob_tcs",
                "raceId": "r1",
                "season": "2027",
                "date": "2026-12-29",
                "event_place": "Oberstdorf",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "title": "Men Large Hill HS137",
                "results_data": {
                    "results": [
                        {"fis_code": 101, "name": "KRAFT Stefan", "country": "AUT", "status": "Classified", "total_points": 296.7, "competition_points": 100},
                        {"fis_code": 102, "name": "ZYLA Piotr", "country": "POL", "status": "Classified", "total_points": 120.5, "competition_points": 0},
                        {"fis_code": 103, "name": "DSQ Jumper", "country": "GER", "status": "DSQ", "total_points": 140.0, "competition_points": 0},
                    ]
                },
            },
            {
                "_id": "gapa_tcs",
                "raceId": "r2",
                "season": "2027",
                "date": "2027-01-01",
                "event_place": "Garmisch-Partenkirchen",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "title": "Men Large Hill HS142",
                "results_data": {
                    "results": [
                        {"fis_code": 101, "name": "KRAFT Stefan", "country": "AUT", "status": "Classified", "total_points": 288.4, "competition_points": 80},
                        {"fis_code": 102, "name": "ZYLA Piotr", "country": "POL", "status": "Classified", "total_points": 240.0, "competition_points": 15},
                    ]
                },
            },
            # Future unplayed TCS competition should not increment total_events
            {
                "_id": "bischofshofen_future",
                "raceId": "r4",
                "season": "2027",
                "date": "2027-01-06",
                "event_place": "Bischofshofen",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "title": "Men Large Hill HS142",
                "results_data": {"results": []},
            },
            # Oberstdorf Ski Flying in Feb 2027 must NOT be counted as TCS
            {
                "_id": "ob_flying_feb",
                "raceId": "r5",
                "season": "2027",
                "date": "2027-02-20",
                "event_place": "Oberstdorf",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "title": "Men Flying Hill HS235",
                "results_data": {
                    "results": [
                        {"fis_code": 101, "name": "KRAFT Stefan", "country": "AUT", "status": "Classified", "total_points": 410.0, "competition_points": 100},
                    ]
                },
            },
        ]
        db = _FakeDb({"sessions": _FakeCollection(sessions)})

        tcs_res = asyncio.run(generate_standings_from_db(db, "2027", "TCS", _FakeDictionaryService()))
        self.assertEqual(tcs_res["category"], "TCS")
        self.assertEqual(tcs_res["scoring_mode"], "total_points")
        self.assertEqual(tcs_res["total_events"], 2)
        self.assertEqual(len(tcs_res["standings"]), 2)
        self.assertEqual(tcs_res["standings"][0]["fis_code"], 101)
        self.assertAlmostEqual(tcs_res["standings"][0]["total_points"], 585.1, places=1)
        self.assertEqual(tcs_res["standings"][1]["fis_code"], 102)
        self.assertAlmostEqual(tcs_res["standings"][1]["total_points"], 360.5, places=1)

        # Standard WC standings remain cup-points based across all 3 played WC events
        wc_res = asyncio.run(generate_standings_from_db(db, "2027", "WC", _FakeDictionaryService()))
        self.assertEqual(wc_res["scoring_mode"], "cup_points")
        self.assertEqual(wc_res["total_events"], 3)
        self.assertEqual(wc_res["standings"][0]["total_points"], 280)

    def test_sessions_list_excludes_empty_four_hills_aggregate(self):
        self.assertTrue(_is_empty_tournament_aggregate_session(
            {"event_place": "FIS Four Hills Tournament", "event_country": "FIS"},
            has_results=False,
        ))
        self.assertFalse(_is_empty_tournament_aggregate_session(
            {"event_place": "Oberstdorf", "event_country": "GER"},
            has_results=False,
        ))

        sessions = [
            {
                "_id": "agg_4hills",
                "event_place": "FIS Four Hills Tournament",
                "event_country": "FIS",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "date": "2027-01-06",
                "results_data": {"results": []},
            },
            {
                "_id": "ob_qua",
                "event_place": "Oberstdorf",
                "event_country": "GER",
                "category_code": "WC",
                "session_type": "QUA",
                "date": "2026-12-28",
                "results_data": {"results": [{"fis_code": 101}]},
            },
        ]
        db = _FakeDb({"sessions": _FakeCollection(sessions)})
        req = _make_dummy_request(db)
        out = asyncio.run(get_sessions_list(req, SessionSearchFilter(limit=20, skip=0)))
        ids = [s["_id"] for s in out]
        self.assertEqual(ids, ["ob_qua"])

    def test_sessions_list_has_ko_only_when_pairs_exist(self):
        sessions = [
            # Oberstdorf: no QUA results, no ko_startlist_fis_codes -> has_ko False
            {
                "_id": "ob_comp",
                "event_id": "ev_ob_27",
                "event_place": "Oberstdorf",
                "event_country": "GER",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "season": "2027",
                "date": "2026-12-29",
                "results_data": {"results": []},
            },
            {
                "_id": "ob_qua_empty",
                "event_id": "ev_ob_27",
                "event_place": "Oberstdorf",
                "event_country": "GER",
                "category_code": "WC",
                "session_type": "QUA",
                "type": "IND",
                "season": "2027",
                "date": "2026-12-28",
                "results_data": {"results": []},
            },
            # Ga-Pa: QUA has results -> has_ko True even when filtered to COMPETITION
            {
                "_id": "gp_comp",
                "event_id": "ev_gp_27",
                "event_place": "Garmisch-Partenkirchen",
                "event_country": "GER",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "season": "2027",
                "date": "2027-01-01",
                "results_data": {"results": []},
            },
            {
                "_id": "gp_qua_done",
                "event_id": "ev_gp_27",
                "event_place": "Garmisch-Partenkirchen",
                "event_country": "GER",
                "category_code": "WC",
                "session_type": "QUA",
                "type": "IND",
                "season": "2027",
                "date": "2026-12-31",
                "results_data": {"results": [{"fis_code": 101}]},
            },
            # Innsbruck: saved ko_startlist_fis_codes -> has_ko True & field not leaked
            {
                "_id": "ib_comp",
                "event_id": "ev_ib_27",
                "event_place": "Innsbruck",
                "event_country": "AUT",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "season": "2027",
                "date": "2027-01-04",
                "ko_startlist_fis_codes": [101, 102],
                "results_data": {"results": []},
            },
        ]
        db = _FakeDb({"sessions": _FakeCollection(sessions)})
        req = _make_dummy_request(db)
        out = asyncio.run(
            get_sessions_list(
                req,
                SessionSearchFilter(session_type="COMPETITION", limit=20, skip=0),
            )
        )
        by_id = {s["_id"]: s for s in out}
        self.assertFalse(by_id["ob_comp"]["has_ko"])
        self.assertTrue(by_id["gp_comp"]["has_ko"])
        self.assertTrue(by_id["ib_comp"]["has_ko"])
        self.assertNotIn("ko_startlist_fis_codes", by_id["ib_comp"])

    def test_season_startlists_newest_first_and_historical_startlist_resolution(self):
        athletes = [
            {"fis_code": 101, "full_name": "Jumper One", "country_code": "AUT", "price": 2.5, "status": "Active", "isDisabled": False},
            {"fis_code": 102, "full_name": "Jumper Two", "country_code": "POL", "price": 1.8, "status": "Active", "isDisabled": False},
            {"fis_code": 103, "full_name": "Withdrawn Jumper", "country_code": "GER", "price": 1.5, "status": "Active", "isDisabled": True},
            {"fis_code": 104, "full_name": "Retired Jumper", "country_code": "NOR", "price": None, "status": "Inactive", "isDisabled": False},
        ]
        sessions = [
            {
                "_id": "engelberg_comp",
                "event_id": "ev_eng",
                "event_place": "Engelberg",
                "event_country": "SUI",
                "date": "2026-12-20",
                "time": "16:00",
                "season": "2027",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "title": "Men Large Hill HS140",
                "hillSize": 140,
                "hillType": "LARGE",
                "results_data": {
                    "results": [
                        {"fis_code": "101", "status": "Classified"},
                        {"fis_code": "102", "status": "Classified"},
                    ]
                },
            },
            {
                "_id": "ob_trn",
                "event_id": "ev_ob",
                "event_place": "Oberstdorf",
                "event_country": "GER",
                "date": "2026-12-28",
                "time": "14:00",
                "season": "2027",
                "category_code": "WC",
                "session_type": "TRAINING",
                "type": "IND",
                "title": "Official Training 1",
                "hillSize": 137,
                "hillType": "LARGE",
                "results_data": {
                    "results": [
                        {"fis_code": "101", "status": "Classified"},
                        {"fis_code": "102", "status": "Classified"},
                        {"fis_code": "103", "status": "Classified"},  # disabled -> excluded
                        {"fis_code": "104", "status": "Classified"},  # inactive -> excluded
                    ]
                },
            },
            {
                "_id": "ob_comp",
                "event_id": "ev_ob",
                "event_place": "Oberstdorf",
                "event_country": "GER",
                "date": "2026-12-29",
                "time": "16:30",
                "season": "2027",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "type": "IND",
                "title": "Men Large Hill HS137",
                "hillSize": 137,
                "hillType": "LARGE",
                "results_data": {
                    "results": [
                        {"fis_code": "101", "status": "Classified"},
                        {"fis_code": "102", "status": "DNS"},  # DNS excluded
                    ]
                },
            },
        ]
        db = _FakeDb({
            "sessions": _FakeCollection(sessions),
            "athletes": _FakeCollection(athletes),
        })

        res = asyncio.run(list_season_startlists_from_db(db, season="2027", category="WC"))
        weekends = res["weekends"]
        self.assertEqual(len(weekends), 2)
        # Newest weekend (Oberstdorf) comes first
        self.assertEqual(weekends[0]["place"], "Oberstdorf")
        self.assertEqual(weekends[1]["place"], "Engelberg")
        self.assertEqual(weekends[0]["weekend_count"], 2)  # 101 & 102 active
        self.assertEqual(weekends[0]["competitions"][0]["athletes_count"], 1)  # only 101 started

        wk_codes, wk_label = asyncio.run(resolve_historical_startlist_codes(db, "ob_comp", "weekend"))
        self.assertIn("101", wk_codes)
        self.assertIn("102", wk_codes)
        self.assertIn("Oberstdorf", wk_label)

        req = _make_dummy_request(db)
        sl_resp = asyncio.run(get_official_start_list(
            req,
            hill_place=None,
            date=None,
            competition_type="WC",
            hill_type="LARGE",
            source_session_id="ob_comp",
            source_mode="weekend",
        ))
        self.assertTrue(sl_resp["found"])
        returned_codes = [a["fis_code"] for a in sl_resp["athletes"]]
        self.assertEqual(returned_codes, [101, 102])


if __name__ == "__main__":
    unittest.main()
