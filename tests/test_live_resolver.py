import asyncio
import unittest

from app.services.scrapers.live_results_service import _resolve_session_display_summary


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


if __name__ == "__main__":
    unittest.main()
