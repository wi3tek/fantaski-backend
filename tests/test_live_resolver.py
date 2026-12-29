import asyncio
import unittest

from app.services.scrapers.live_results_service import (
    _parse_primary_json,
    _resolve_session_display_summary,
    evaluate_live_finish_eligibility,
)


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

    def find(self, query=None, projection=None):
        return _FakeCursor(self._docs)


class _FakeDb(dict):
    pass


class LiveResolverTests(unittest.TestCase):
    def test_replaces_fis_country_and_generic_place_from_sibling(self):
        db = _FakeDb(
            {
                "sessions": _FakeCollection(
                    [
                        {
                            "event_id": "tcs-2026",
                            "event_place": "Oberstdorf",
                            "event_country": "GER",
                            "category_code": "WC",
                            "date": "2026-12-29",
                            "time": "16:30",
                            "session_type": "COMPETITION",
                        }
                    ]
                )
            }
        )
        doc = {
            "_id": "s1",
            "event_id": "tcs-2026",
            "event_place": "Four Hills Tournament",
            "event_country": "FIS",
            "category_code": "WC",
            "title": "Men's Individual",
            "session_type": "COMPETITION",
            "date": "2026-12-29",
            "time": "",
            "codex": "3123",
        }

        summary = asyncio.run(_resolve_session_display_summary(db, doc))
        self.assertEqual(summary["event_country"], "GER")
        self.assertEqual(summary["event_place"], "Oberstdorf")
        self.assertEqual(summary["time"], "16:30")

    def test_clears_fis_country_when_no_real_sibling_exists(self):
        db = _FakeDb(
            {
                "sessions": _FakeCollection(
                    [
                        {
                            "event_id": "tcs-2026",
                            "event_place": "Four Hills Tournament",
                            "event_country": "FIS",
                            "category_code": "WC",
                            "date": "2026-12-29",
                            "time": "",
                            "session_type": "COMPETITION",
                        }
                    ]
                )
            }
        )
        doc = {
            "_id": "s2",
            "event_id": "tcs-2026",
            "event_place": "Four Hills Tournament",
            "event_country": "FIS",
            "category_code": "WC",
            "title": "Men's Individual",
            "session_type": "COMPETITION",
            "date": "2026-12-29",
            "time": "",
        }

        summary = asyncio.run(_resolve_session_display_summary(db, doc))
        self.assertEqual(summary["event_country"], "")

    def test_does_not_overwrite_valid_country(self):
        db = _FakeDb(
            {
                "sessions": _FakeCollection(
                    [
                        {
                            "event_id": "ev-1",
                            "event_place": "Zakopane",
                            "event_country": "POL",
                            "category_code": "WC",
                            "date": "2027-01-16",
                            "time": "16:00",
                            "session_type": "COMPETITION",
                        }
                    ]
                )
            }
        )
        doc = {
            "_id": "s3",
            "event_id": "ev-1",
            "event_place": "Oberstdorf",
            "event_country": "GER",
            "category_code": "WC",
            "title": "Men's Individual",
            "session_type": "COMPETITION",
            "date": "2026-12-29",
            "time": "16:30",
        }

        summary = asyncio.run(_resolve_session_display_summary(db, doc))
        self.assertEqual(summary["event_country"], "GER")
        self.assertEqual(summary["event_place"], "Oberstdorf")
        self.assertEqual(summary["time"], "16:30")

    def test_resolves_tcs_ko_documents_and_pending_status(self):
        db = _FakeDb({"sessions": _FakeCollection([]), "hills": _FakeCollection([])})
        doc = {
            "_id": "7913_62",
            "event_id": "7913",
            "event_place": "Oberstdorf",
            "event_country": "GER",
            "category_code": "WC",
            "title": "Men's Individual Large Hill",
            "session_type": "COMPETITION",
            "type": "IND",
            "season": "2027",
            "date": "2026-12-29",
            "time": "16:30",
            "documents": [
                {"type": "Start List", "url": "https://medias1.fis-ski.com/pdf/startlist.pdf"},
                {"type": "Bad", "url": "javascript:alert(1)"},
            ],
            "results_data": {"results": []},
        }
        summary = asyncio.run(_resolve_session_display_summary(db, doc))
        self.assertTrue(summary["is_tcs_ko"])
        self.assertFalse(summary["has_results"])
        self.assertEqual(summary["results_status"], "PENDING")
        self.assertEqual(
            summary["documents"],
            [{"type": "Start List", "url": "https://medias1.fis-ski.com/pdf/startlist.pdf"}],
        )

    def test_tcs_ko_startlist_orders_bib26_first_and_bib1_last(self):
        session_doc = {
            "_id": "7830_22",
            "event_place": "Oberstdorf",
            "event_country": "GER",
            "category_code": "WC",
            "session_type": "COMPETITION",
            "type": "IND",
            "season": "2027",
            "date": "2026-12-29",
            "time": "16:30",
        }
        payload = {
            "data": {
                "status": {"round": "tr", "label": "Trial Round"},
                "startlist": {
                    "runno": 1,
                    "jumpers": [
                        {"bib": b, "fis_code": 1000 + b, "name": f"JUMPER {b}", "nsa": "NOR"}
                        for b in range(1, 51)
                    ],
                },
                "next": {"bib": 1, "fis_code": 1001, "name": "LINDVIK Marius", "nsa": "NOR"},
                "results": [],
            }
        }
        parsed = _parse_primary_json(payload, "328", {}, {}, session_doc)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["entries"][0]["bib"], 26)
        self.assertEqual(parsed["entries"][1]["bib"], 25)
        self.assertEqual(parsed["entries"][-1]["bib"], 1)
        self.assertEqual(parsed["next_jumper"]["bib"], 26)

    def test_finish_eligibility_blocks_empty_before_start_and_partial(self):
        sess = {
            "_id": "7830_22",
            "session_type": "TRIAL",
            "date": "2099-12-29",
            "time": "16:30",
        }
        # 1. Brak listy zawodników
        ok, _ = evaluate_live_finish_eligibility({"enabled": True, "entries": []}, sess)
        self.assertFalse(ok)

        # 2. Lista jest, ale nikt jeszcze nie skoczył / przed startem
        ok, _ = evaluate_live_finish_eligibility(
            {
                "enabled": True,
                "state": "STARTING_SOON",
                "has_session_jumps": False,
                "entries": [{"bib": 26, "name": "A", "jumps": [], "total_points": None}],
            },
            sess,
        )
        self.assertFalse(ok)

        # 3. Nie wszyscy ukończyli skoki
        ok, _ = evaluate_live_finish_eligibility(
            {
                "enabled": True,
                "state": "LIVE",
                "has_session_jumps": True,
                "next_jumper": {"bib": 25},
                "entries": [
                    {"bib": 26, "name": "A", "jumps": [{"distance": 130.0, "points": 120.0}], "total_points": 120.0},
                    {"bib": 25, "name": "B", "jumps": [], "total_points": None},
                ],
            },
            sess,
        )
        self.assertFalse(ok)

        # 4. Konkurs 2-seryjny po samej 1. serii
        comp_sess = {"_id": "comp1", "session_type": "COMPETITION", "type": "IND", "date": "2026-12-29"}
        ok, _ = evaluate_live_finish_eligibility(
            {
                "enabled": True,
                "state": "LIVE",
                "round_code": "r1",
                "has_session_jumps": True,
                "entries": [
                    {"bib": 26, "rank": 1, "name": "A", "jumps": [{"distance": 135.0, "points": 140.0}], "total_points": 140.0},
                ],
            },
            comp_sess,
        )
        self.assertFalse(ok)

        # 5. Wszyscy na liście oddali skoki (seria próbna / trening)
        ok, msg = evaluate_live_finish_eligibility(
            {
                "enabled": True,
                "state": "LIVE",
                "round_code": "tr",
                "has_session_jumps": True,
                "next_jumper": None,
                "entries": [
                    {"bib": 26, "rank": 1, "name": "A", "jumps": [{"distance": 130.0, "points": 120.0}], "total_points": 120.0},
                    {"bib": 25, "rank": None, "status": "DNS", "name": "B", "jumps": [], "total_points": None},
                ],
            },
            sess,
        )
        self.assertTrue(ok)
        self.assertIsNone(msg)


if __name__ == "__main__":
    unittest.main()
