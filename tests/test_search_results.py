import re
import unittest
from types import SimpleNamespace
from fastapi import HTTPException
from starlette.requests import Request

from app.controller.stats_controller import search as search_endpoint
from app.model.SearchRequest import SearchRequest
from app.services.stats.search_results import search_athlete_results


class _FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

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
    def _match_condition(val, cond):
        if isinstance(cond, dict):
            if "$in" in cond:
                if val not in cond["$in"]:
                    return False
            if "$ne" in cond:
                if val == cond["$ne"]:
                    return False
            if "$gte" in cond:
                if val is None or str(val) < str(cond["$gte"]):
                    return False
            if "$lte" in cond:
                if val is None or str(val) > str(cond["$lte"]):
                    return False
            if "$exists" in cond:
                exists = val is not None
                if bool(cond["$exists"]) != exists:
                    return False
            if "$regex" in cond:
                flags = re.IGNORECASE if "i" in str(cond.get("$options") or "") else 0
                if val is None or not re.search(cond["$regex"], str(val), flags):
                    return False
            return True
        return val == cond

    @classmethod
    def _matches(cls, doc, query):
        if not query:
            return True
        for key, val in query.items():
            if key == "$or":
                if not any(cls._matches(doc, sub) for sub in val):
                    return False
                continue
            if key == "$and":
                if not all(cls._matches(doc, sub) for sub in val):
                    return False
                continue
            doc_val = cls._get_nested(doc, key)
            if isinstance(val, dict) and "$elemMatch" in val:
                if not isinstance(doc_val, list):
                    return False
                sub_q = val["$elemMatch"]
                if not any(cls._matches(item, sub_q) for item in doc_val if isinstance(item, dict)):
                    return False
                continue
            if not cls._match_condition(doc_val, val):
                return False
        return True

    def find(self, query=None, projection=None):
        matched = [d for d in self._docs if self._matches(d, query)]
        return _FakeCursor(matched)

    def aggregate(self, pipeline):
        docs = list(self._docs)
        for stage in pipeline:
            if "$match" in stage:
                docs = [d for d in docs if self._matches(d, stage["$match"])]
            elif "$sort" in stage:
                for field, direction in reversed(list(stage["$sort"].items())):
                    docs.sort(key=lambda d: str(d.get(field) or ""), reverse=(direction == -1))
            elif "$limit" in stage:
                docs = docs[: stage["$limit"]]
        return _FakeCursor(docs)


class _FakeDb(dict):
    pass


def _make_request(db):
    return Request({
        "type": "http",
        "method": "POST",
        "path": "/stats/search",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "app": SimpleNamespace(database=db),
    })


class SearchResultsTests(unittest.IsolatedAsyncioTestCase):
    async def test_supports_more_than_30_athletes_without_truncating_elem_match(self):
        names = [f"JUMPER_{i:02d} Test" for i in range(1, 46)]  # 45 skoczków
        sessions = [
            {
                "_id": "sess_top",
                "codex": "1001",
                "raceId": "r1001",
                "date": "2026-12-20",
                "time": "16:00",
                "event_place": "Engelberg",
                "hillSize": 140,
                "hillType": "LARGE",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "results_data": {
                    "results": [
                        {
                            "fis_code": 1001,
                            "name": "JUMPER_01 Test",
                            "rank": 1,
                            "competition_points": 100,
                            "jumps": [{"round": 1, "distance": 138.0, "points": 145.0, "rank": 1}],
                        }
                    ]
                },
            },
            # Skoczek #38 i #45 startowali w innym konkursie (poza pierwszymi 30 nazwiskami!)
            {
                "_id": "sess_tail",
                "codex": "1002",
                "raceId": "r1002",
                "date": "2026-12-19",
                "time": "16:00",
                "event_place": "Engelberg",
                "hillSize": 140,
                "hillType": "LARGE",
                "category_code": "COC",
                "session_type": "COMPETITION",
                "results_data": {
                    "results": [
                        {
                            "fis_code": 1038,
                            "name": "JUMPER_38 Test",
                            "rank": 2,
                            "competition_points": 80,
                            "jumps": [{"round": 1, "distance": 135.5, "points": 139.0, "rank": 2}],
                        },
                        {
                            "fis_code": 1045,
                            "name": "JUMPER_45 Test",
                            "rank": 5,
                            "competition_points": 45,
                            "jumps": [{"round": 1, "distance": 131.0, "points": 130.0, "rank": 5}],
                        },
                    ]
                },
            },
        ]
        db = _FakeDb({
            "sessions": _FakeCollection(sessions),
            "athletes": _FakeCollection([]),
        })

        res = await search_athlete_results(db, names=names, limit=10)
        by_name = {item["name"]: item for item in res}

        self.assertIn("JUMPER_01 Test", by_name)
        self.assertIn("JUMPER_38 Test", by_name)
        self.assertIn("JUMPER_45 Test", by_name)
        self.assertEqual(len(by_name["JUMPER_38 Test"]["jumps"]), 1)
        self.assertEqual(by_name["JUMPER_38 Test"]["jumps"][0]["distance"], 135.5)

    async def test_filters_out_empty_future_sessions_and_uses_safe_session_buffer(self):
        sessions = []
        # 15 pustych przyszłych sesji oraz 2 odwołane sesje na najnowszych datach
        for idx in range(15):
            sessions.append({
                "_id": f"future_{idx}",
                "codex": f"9{idx:03d}",
                "date": f"2027-01-{10 + idx:02d}",
                "time": "16:00",
                "event_place": "Zakopane",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "results_data": {"results": []} if idx % 2 == 0 else None,
            })
        sessions.append({
            "_id": "cancelled_1",
            "codex": "8999",
            "date": "2027-01-05",
            "time": "16:00",
            "event_place": "Innsbruck",
            "category_code": "WC",
            "session_type": "COMPETITION",
            "is_cancelled": True,
            "results_data": {
                "results": [
                    {"name": "KRAFT Stefan", "rank": 1, "jumps": [{"round": 1, "distance": 120.0, "points": 110.0, "rank": 1}]}
                ]
            },
        })

        # 12 realnych sesji po 1 serii każda (dla limit=10 oczekujemy dokładnie 10 najnowszych rund)
        for day in range(1, 13):
            sessions.append({
                "_id": f"played_{day}",
                "codex": f"20{day:02d}",
                "date": f"2026-12-{day:02d}",
                "time": "16:00",
                "event_place": "Klingenthal",
                "category_code": "WC",
                "session_type": "QUA",
                "results_data": {
                    "results": [
                        {
                            "fis_code": 5001,
                            "name": "KRAFT Stefan",
                            "rank": 1,
                            "competition_points": 0,
                            "jumps": [{"round": 1, "distance": 130.0 + day, "points": 120.0 + day, "rank": 1}],
                        }
                    ]
                },
            })

        db = _FakeDb({
            "sessions": _FakeCollection(sessions),
            "athletes": _FakeCollection([]),
        })

        res = await search_athlete_results(db, names=["KRAFT Stefan"], limit=10)
        self.assertEqual(len(res), 1)
        jumps = res[0]["jumps"]
        self.assertEqual(len(jumps), 10)
        # Najnowsza powinna być 2026-12-12, a najstarsza w limicie 10 -> 2026-12-03
        self.assertEqual(jumps[0]["date"], "2026-12-12")
        self.assertEqual(jumps[-1]["date"], "2026-12-03")

    async def test_resilient_name_and_fis_code_matching_preserves_canonical_names(self):
        sessions = [
            {
                "_id": "s_variants",
                "codex": "3001",
                "date": "2026-12-28",
                "time": "16:30",
                "event_place": "Oberstdorf",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "results_data": {
                    "results": [
                        # Wielkość liter i podwójna spacja
                        {
                            "fis_code": 6001,
                            "name": "kraft   stefan",
                            "rank": 1,
                            "competition_points": 100,
                            "jumps": [{"round": 1, "distance": 139.0, "points": 148.0, "rank": 1}],
                        },
                        # Polskie znaki vs ASCII w wynikach
                        {
                            "fis_code": 6002,
                            "name": "ZYLA Piotr",
                            "rank": 4,
                            "competition_points": 50,
                            "jumps": [{"round": 1, "distance": 134.0, "points": 136.0, "rank": 4}],
                        },
                        # Odwrócona kolejność imię/nazwisko (dopasowana przez tokeny / fis_code)
                        {
                            "fis_code": 6003,
                            "name": "Domen Prevc",
                            "rank": 2,
                            "competition_points": 80,
                            "jumps": [{"round": 1, "distance": 137.0, "points": 143.0, "rank": 2}],
                        },
                        # Dopasowanie wyłącznie przez fis_code z kolekcji athletes mimo nietypowego zapisu
                        {
                            "fis_code": 6004,
                            "name": "A. Lanisek",
                            "rank": 3,
                            "competition_points": 60,
                            "jumps": [{"round": 1, "distance": 136.0, "points": 140.0, "rank": 3}],
                        },
                    ]
                },
            }
        ]
        athletes = [
            {"fis_code": 6001, "full_name": "KRAFT Stefan"},
            {"fis_code": 6002, "full_name": "ŻYŁA Piotr"},
            {"fis_code": 6003, "full_name": "PREVC Domen"},
            {"fis_code": 6004, "full_name": "LANISEK Anze"},
        ]
        db = _FakeDb({
            "sessions": _FakeCollection(sessions),
            "athletes": _FakeCollection(athletes),
        })

        requested = ["KRAFT Stefan", "ŻYŁA Piotr", "PREVC Domen", "LANISEK Anze"]
        res = await search_athlete_results(db, names=requested, limit=10)

        self.assertEqual([r["name"] for r in res], requested)
        for item in res:
            self.assertEqual(len(item["jumps"]), 1)

    async def test_controller_still_enforces_free_limit_and_allows_pro_large_list(self):
        sessions = [
            {
                "_id": "s1",
                "codex": "4001",
                "date": "2026-12-29",
                "time": "16:30",
                "event_place": "Oberstdorf",
                "category_code": "WC",
                "session_type": "COMPETITION",
                "results_data": {
                    "results": [
                        {
                            "fis_code": 7001,
                            "name": "JUMPER_35 Test",
                            "rank": 1,
                            "competition_points": 100,
                            "jumps": [{"round": 1, "distance": 135.0, "points": 140.0, "rank": 1}],
                        }
                    ]
                },
            }
        ]
        db = _FakeDb({
            "sessions": _FakeCollection(sessions),
            "athletes": _FakeCollection([]),
        })
        req = _make_request(db)
        names_40 = [f"JUMPER_{i:02d} Test" for i in range(1, 41)]

        with self.assertRaises(HTTPException) as ctx:
            await search_endpoint(
                request=req,
                search_data=SearchRequest(names=names_40, limit=10),
                user={"role": "USER"},
            )
        self.assertEqual(ctx.exception.status_code, 403)

        pro_res = await search_endpoint(
            request=req,
            search_data=SearchRequest(names=names_40, limit=10),
            user={"role": "USER_PRO"},
        )
        self.assertEqual(len(pro_res), 1)
        self.assertEqual(pro_res[0]["name"], "JUMPER_35 Test")


if __name__ == "__main__":
    unittest.main()
