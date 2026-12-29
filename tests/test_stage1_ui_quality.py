import asyncio
import datetime
import re
import unittest
from unittest.mock import AsyncMock, patch

from app.services.fantasy_pk.club_service import get_transfer_market
from app.services.prediction.calendar_service import get_next_upcoming_competition
from app.services.prediction.start_list_service import detect_qualified_fis_codes_from_qua
from app.services.scrapers.live_results_service import _resolve_session_display_summary


class _FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, *args, **kwargs):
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
    def _matches(doc, query):
        if not query:
            return True
        for key, val in query.items():
            if key == "$or":
                if not any(_FakeCollection._matches(doc, sub) for sub in val):
                    return False
                continue
            doc_val = doc
            for part in key.split("."):
                if isinstance(doc_val, dict):
                    doc_val = doc_val.get(part)
                elif isinstance(doc_val, list) and part.isdigit():
                    idx = int(part)
                    doc_val = doc_val[idx] if idx < len(doc_val) else None
                else:
                    doc_val = None
                    break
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

    async def count_documents(self, query=None, limit=None):
        return len([d for d in self._docs if self._matches(d, query)])


class _FakeDb(dict):
    pass


class Stage1UiQualityTests(unittest.TestCase):
    def test_transfer_market_includes_coc_pts_prev2(self):
        db = _FakeDb({
            "pk_athletes_prices": _FakeCollection([
                {
                    "_id": 1001,
                    "fis_code": 1001,
                    "full_name": "Jan Kowalski",
                    "country_code": "POL",
                    "price": 1.4,
                    "previous_price": 1.2,
                    "price_delta": 0.2,
                    "wc_bonus_flag": True,
                    "last_coc_points_avg": 32.5,
                }
            ]),
            "athletes": _FakeCollection([
                {"fis_code": 1001, "status": "Active", "isDisabled": False}
            ]),
            "sessions": _FakeCollection([
                {
                    "_id": "s_curr",
                    "season": "2027",
                    "category_code": "COC",
                    "session_type": "COMPETITION",
                    "type": "IND",
                    "gender": "M",
                    "results_data": {"results": [{"fis_code": 1001, "competition_points": 60}]},
                },
                {
                    "_id": "s_prev",
                    "season": "2026",
                    "category_code": "COC",
                    "session_type": "COMPETITION",
                    "type": "IND",
                    "gender": "M",
                    "results_data": {"results": [{"fis_code": 1001, "competition_points": 80}]},
                },
                {
                    "_id": "s_prev2",
                    "season": "2025",
                    "category_code": "COC",
                    "session_type": "COMPETITION",
                    "type": "IND",
                    "gender": "M",
                    "results_data": {"results": [{"fis_code": 1001, "competition_points": 45}]},
                },
            ]),
        })

        with (
            patch("app.services.fantasy_pk.club_service.get_cached_value", return_value=None),
            patch("app.services.fantasy_pk.club_service.set_cached_value"),
            patch("app.services.fantasy_pk.club_service.get_current_fis_season_code", return_value="2027"),
            patch("app.services.fantasy_pk.club_service.get_pk_gameweeks", new=AsyncMock(return_value=[])),
            patch("app.services.fantasy_pk.club_service.fetch_recent_form_map", new=AsyncMock(return_value={})),
        ):
            payload = asyncio.run(get_transfer_market(db))

        self.assertEqual(payload["season_current"], "2027")
        self.assertEqual(payload["season_prev"], "2026")
        self.assertEqual(payload["season_prev2"], "2025")
        self.assertEqual(len(payload["athletes"]), 1)
        ath = payload["athletes"][0]
        self.assertEqual(ath["coc_pts_current"], 60)
        self.assertEqual(ath["coc_pts_prev"], 80)
        self.assertEqual(ath["coc_pts_prev2"], 45)

    def test_qua_qualified_handles_ties_and_flying_cutoff(self):
        # 55 zawodników na dużej skoczni, remis na 50. miejscu ("50=" oraz None z identyczną notą) + DSQ
        rows_large = [
            {"rank": 1, "fis_code": 9001, "status": "DSQ", "total_points": 140.0},
        ]
        for i in range(1, 50):
            rows_large.append({"rank": i, "fis_code": 1000 + i, "total_points": 140.0 - i * 0.5})
        # Remis na 50. miejscu: jeden ma "50=", drugi ma rank=None ale identyczną notę 110.5!
        rows_large.append({"rank": "50=", "fis_code": 1050, "total_points": 110.5})
        rows_large.append({"rank": None, "fis_code": 1051, "total_points": 110.5})
        rows_large.append({"rank": 52, "fis_code": 1052, "total_points": 109.0})
        rows_large.append({"rank": 53, "fis_code": 1053, "total_points": 108.0})

        db_large = _FakeDb({
            "sessions": _FakeCollection([
                {
                    "_id": "qua_ober",
                    "event_place": "Oberstdorf",
                    "date": "2026-12-28",
                    "session_type": "QUA",
                    "category_code": "WC",
                    "hillType": "LARGE",
                    "hillSize": 137,
                    "results_data": {"results": rows_large},
                }
            ])
        })
        codes_large, label_large = asyncio.run(
            detect_qualified_fis_codes_from_qua(
                db_large,
                hill_place="Oberstdorf",
                target_date_str="2026-12-29",
                competition_type="WC",
                hill_type="LARGE",
            )
        )
        self.assertEqual(len(codes_large), 51)
        self.assertIn(1050, codes_large)
        self.assertIn(1051, codes_large)
        self.assertNotIn(9001, codes_large)
        self.assertNotIn(1052, codes_large)
        self.assertIn("TOP 50", label_large)

        # Loty (FLYING): TOP 40 z remisem "=40"
        rows_flying = []
        for i in range(1, 40):
            rows_flying.append({"rank": i, "fis_code": 2000 + i, "total_points": 200.0 - i})
        rows_flying.append({"rank": "=40", "fis_code": 2040, "total_points": 155.0})
        rows_flying.append({"rank": "40=", "fis_code": 2041, "total_points": 155.0})
        rows_flying.append({"rank": 42, "fis_code": 2042, "total_points": 154.0})

        db_flying = _FakeDb({
            "sessions": _FakeCollection([
                {
                    "_id": "qua_pla",
                    "event_place": "Planica",
                    "date": "2027-03-26",
                    "session_type": "QUA",
                    "category_code": "WC",
                    "hillType": "FLYING",
                    "hillSize": 240,
                    "results_data": {"results": rows_flying},
                }
            ])
        })
        codes_flying, label_flying = asyncio.run(
            detect_qualified_fis_codes_from_qua(
                db_flying,
                hill_place="Planica",
                target_date_str="2027-03-27",
                competition_type="WC",
                hill_type="FLYING",
            )
        )
        self.assertEqual(len(codes_flying), 41)
        self.assertIn(2040, codes_flying)
        self.assertIn(2041, codes_flying)
        self.assertNotIn(2042, codes_flying)
        self.assertIn("TOP 40", label_flying)

    def test_dashboard_and_live_convergence_oberstdorf_tcs(self):
        future_date = (datetime.date.today() + datetime.timedelta(days=2)).isoformat()
        # Use explicit TCS window date (2026-12-29) by mocking today/now in calendar_service if needed,
        # or test with 2026-12-29 directly when today <= 2026-12-29; let's check both!
        target_date = "2026-12-29"
        db = _FakeDb({
            "hills": _FakeCollection([
                {"_id": "OBERSTDORF_HS137", "place": "Oberstdorf", "country_code": "GER", "size": 137, "type": "LARGE", "is_current": True},
                {"_id": "OBERSTDORF_HS235", "place": "Oberstdorf", "country_code": "GER", "size": 235, "type": "FLYING", "is_current": True},
            ]),
            "sessions": _FakeCollection([
                {
                    "_id": "s_generic",
                    "event_id": "tcs-ober-2027",
                    "event_place": "FIS Four Hills Tournament",
                    "event_country": "FIS",
                    "category_code": "WC",
                    "session_type": "COMPETITION",
                    "type": "IND",
                    "title": "Individual Large Hill",
                    "date": target_date,
                    "time": "",
                    "season": "2027",
                },
                {
                    "_id": "s_real_comp",
                    "event_id": "tcs-ober-2027",
                    "event_place": "Oberstdorf",
                    "event_country": "GER",
                    "category_code": "WC",
                    "session_type": "COMPETITION",
                    "type": "IND",
                    "title": "Individual Large Hill",
                    "date": target_date,
                    "time": "16:30",
                    "season": "2027",
                },
            ]),
        })

        fake_now = datetime.datetime(2026, 12, 29, 9, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=1)))

        class _FakeDateTime(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return fake_now.astimezone(tz) if tz else fake_now

        with patch("app.services.prediction.calendar_service.datetime") as mock_dt:
            mock_dt.date = datetime.date
            mock_dt.timedelta = datetime.timedelta
            mock_dt.datetime = _FakeDateTime
            next_comp = asyncio.run(get_next_upcoming_competition(db, force_refresh=True))

        self.assertTrue(next_comp["found"])
        self.assertEqual(next_comp["place"], "Oberstdorf")
        self.assertEqual(next_comp["country_code"], "GER")
        self.assertEqual(next_comp["hill_size"], 137)
        self.assertEqual(next_comp["time"], "16:30")
        self.assertEqual(next_comp["tournament_tag"], "TCS")
        self.assertEqual(next_comp["tournament_season"], "2027")

        live_summary = asyncio.run(
            _resolve_session_display_summary(
                db,
                {
                    "_id": "s_generic",
                    "event_id": "tcs-ober-2027",
                    "event_place": "FIS Four Hills Tournament",
                    "event_country": "FIS",
                    "category_code": "WC",
                    "session_type": "COMPETITION",
                    "type": "IND",
                    "title": "Individual Large Hill",
                    "date": target_date,
                    "time": "",
                    "season": "2027",
                },
            )
        )
        self.assertEqual(live_summary["event_place"], next_comp["place"])
        self.assertEqual(live_summary["event_country"], next_comp["country_code"])
        self.assertEqual(live_summary["hill_size"], next_comp["hill_size"])
        self.assertEqual(live_summary["time"], next_comp["time"])
        self.assertEqual(live_summary["tournament_tag"], "TCS")
        self.assertEqual(live_summary["tournament_season"], "2027")


if __name__ == "__main__":
    unittest.main()
