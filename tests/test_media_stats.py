import asyncio
import datetime
import unittest

from app.services.media_stats_service import (
    _get_media_stats_model_chain,
    _make_cache_key,
    _parse_gemini_json_payload,
    find_media_stats_document,
    get_media_stats_summary,
    is_media_stats_document,
)


class _FakeMediaCacheCollection:
    def __init__(self, initial=None):
        self.docs = {d["_id"]: dict(d) for d in (initial or [])}

    async def find_one(self, query):
        return self.docs.get(query.get("_id"))

    async def replace_one(self, query, doc, upsert=False):
        self.docs[query.get("_id")] = dict(doc)


class _FakeDb(dict):
    pass


class MediaStatsTests(unittest.TestCase):
    def test_finds_only_valid_media_stats_document(self):
        self.assertTrue(
            is_media_stats_document(
                {"type": "Media Stats", "url": "https://medias1.fis-ski.com/pdf/ms.pdf"}
            )
        )
        self.assertFalse(
            is_media_stats_document(
                {"type": "Media Stats", "url": "javascript:alert(1)"}
            )
        )
        self.assertFalse(
            is_media_stats_document(
                {"type": "Start List 1st Round", "url": "https://medias1.fis-ski.com/pdf/sl.pdf"}
            )
        )
        found = find_media_stats_document(
            {
                "documents": [
                    {"type": "Start List", "url": "https://medias1.fis-ski.com/pdf/sl.pdf"},
                    {"type": "Media Stats", "url": "https://medias1.fis-ski.com/pdf/ms.pdf"},
                ]
            }
        )
        self.assertEqual(found["url"], "https://medias1.fis-ski.com/pdf/ms.pdf")

    def test_parses_gemini_json_with_code_fences(self):
        raw = '```json\n{"summary": "Krótki opis", "highlights": ["Fakt 1", "Fakt 2"]}\n```'
        parsed = _parse_gemini_json_payload(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["summary"], "Krótki opis")
        self.assertEqual(parsed["highlights"], ["Fakt 1", "Fakt 2"])
        self.assertEqual(parsed["source_mode"], "ai")

    def test_returns_cached_summary_from_mongodb_without_network(self):
        url = "https://medias1.fis-ski.com/pdf/oberstdorf-media-cached.pdf"
        key = _make_cache_key(url, "pl")
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        db = _FakeDb(
            {
                "media_stats_cache": _FakeMediaCacheCollection(
                    [
                        {
                            "_id": key,
                            "url": url,
                            "lang": "pl",
                            "summary": "Zapisane podsumowanie z bazy.",
                            "highlights": ["Ciekawostka A", "Ciekawostka B"],
                            "source_mode": "ai",
                            "expires_at": now_utc + datetime.timedelta(days=7),
                        }
                    ]
                )
            }
        )
        session = {
            "_id": "7913_62",
            "event_place": "Oberstdorf",
            "documents": [{"type": "Media Stats", "url": url}],
        }
        res = asyncio.run(get_media_stats_summary(db, session, lang="pl"))
        self.assertTrue(res["available"])
        self.assertTrue(res["cached"])
        self.assertEqual(res["doc_url"], url)
        self.assertEqual(res["summary"], "Zapisane podsumowanie z bazy.")
        self.assertEqual(res["highlights"], ["Ciekawostka A", "Ciekawostka B"])

    def test_model_chain_prefers_fast_model_then_fallbacks(self):
        chain = _get_media_stats_model_chain()
        self.assertEqual(chain[0], "gemini-2.5-flash")
        self.assertIn("gemini-2.5-flash-lite", chain)
        self.assertIn("gemini-2.5-pro", chain)


if __name__ == "__main__":
    unittest.main()
