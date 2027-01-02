import asyncio
import datetime
import unittest
from unittest.mock import AsyncMock, patch

from app.services.scrapers import live_results_service
from app.services.scrapers.live_results_service import (
    _confront_primary_and_fallback,
    _enrich_summary_with_fis_schedule,
    _extract_fis_schedule_info,
    _extract_hosts_from_server_list,
    _extract_status_label_from_html,
    _extract_trial_time_from_fis_html,
    _is_competition_context,
    _is_probe_worthy_snapshot,
    _merge_fis_judgetotal,
    _merge_r1_and_r2_entries,
    _parse_fallback_html_results,
    _parse_fallback_status_xml,
    _parse_primary_json,
    _recompute_live_rankings,
    _resolve_live_save_target_doc,
    _resolve_session_display_summary,
    evaluate_live_finish_eligibility,
    find_active_or_next_live_session,
    get_live_results_snapshot,
    get_live_status,
    is_live_session_complete,
)


class _FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, *args, **kwargs):
        return self

    def limit(self, n):
        self._docs = self._docs[:n]
        return self

    def batch_size(self, n):
        return self

    async def to_list(self, length=None):
        if length is None:
            return list(self._docs)
        return list(self._docs[:length])

    def __aiter__(self):
        self._iter = iter(self._docs)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class _FakeCollection:
    def __init__(self, docs):
        self._docs = list(docs)

    def find(self, query=None, projection=None):
        return _FakeCursor(self._docs)

    async def find_one(self, query=None, projection=None, sort=None):
        return None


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

    def test_confronts_primary_empty_with_fis_html_startlist_order(self):
        html = """
        <ul>
          <li><div class="col_rank"></div><div class="col_bib">26</div><div class="col_name">GRANERUD Halvor Egner</div><div class="col_nsa">NOR</div></li>
          <li><div class="col_rank"></div><div class="col_bib">25</div><div class="col_name">IMHOF Remo</div><div class="col_nsa">SUI</div></li>
          <li><div class="col_rank"></div><div class="col_bib">1</div><div class="col_name">LINDVIK Marius</div><div class="col_nsa">NOR</div></li>
        </ul>
        """
        fb_entries = _parse_fallback_html_results(html, {}, {}, False, False, "tr")
        self.assertEqual([e["bib"] for e in fb_entries], [26, 25, 1])

        merged = _confront_primary_and_fallback(
            {"entries": [], "startlist_count": 0, "state": "STARTING_SOON", "round_code": "tr"},
            {"entries": fb_entries, "startlist_count": 3, "next_jumper": fb_entries[0], "has_session_jumps": False},
        )
        self.assertEqual(len(merged["entries"]), 3)
        self.assertEqual(merged["next_jumper"]["bib"], 26)

    def test_r2_merges_eliminated_jumpers_from_r1_and_allows_finish(self):
        codex = "test9022"
        comp_sess = {"_id": "7830_22", "session_type": "COMPETITION", "type": "IND", "date": "2026-12-29"}
        r1_entries = [
            {
                "rank": idx,
                "bib": idx,
                "fis_code": str(2000 + idx),
                "name": f"JUMPER {idx}",
                "country": "AUT",
                "jumps": [{"round": 1, "distance": 135.0 - idx * 0.5, "points": 140.0 - idx}],
                "total_points": 140.0 - idx,
                "status": "OK",
            }
            for idx in range(1, 51)
        ]
        _merge_r1_and_r2_entries(
            codex,
            {"round_code": "r1", "has_session_jumps": True, "entries": r1_entries},
            comp_sess,
        )

        # W serii 2 FIS przysyła tylko 30 finalistów
        r2_entries = [
            {
                "rank": idx,
                "bib": idx,
                "fis_code": str(2000 + idx),
                "name": f"JUMPER {idx}",
                "country": "AUT",
                "jumps": [
                    {"round": 1, "distance": 135.0 - idx * 0.5, "points": 140.0 - idx},
                    {"round": 2, "distance": 136.0, "points": 142.0},
                ],
                "total_points": (140.0 - idx) + 142.0,
                "status": "OK",
            }
            for idx in range(1, 31)
        ]
        snap_r2 = _merge_r1_and_r2_entries(
            codex,
            {"round_code": "r2", "state": "LIVE", "has_session_jumps": True, "next_jumper": None, "entries": r2_entries},
            comp_sess,
        )
        self.assertEqual(len(snap_r2["entries"]), 50)
        self.assertFalse(snap_r2["entries"][0]["eliminated"])
        self.assertTrue(snap_r2["entries"][30]["eliminated"])
        self.assertEqual(snap_r2["entries"][30]["rank"], 31)

        ok, msg = evaluate_live_finish_eligibility(snap_r2, comp_sess)
        self.assertTrue(ok, msg)

    def test_trial_round_on_competition_codex_redirects_to_trial_session(self):
        class _EmptySessions:
            async def find_one(self, query):
                return None

        db = _FakeDb({"sessions": _EmptySessions()})
        comp_doc = {
            "_id": "7830_22",
            "raceId": "7830",
            "codex": "22",
            "event_id": "1234",
            "event_place": "Oberstdorf",
            "session_type": "COMPETITION",
            "date": "2026-12-29",
        }
        target, redirected, target_coll = asyncio.run(_resolve_live_save_target_doc(db, comp_doc, "tr"))
        self.assertTrue(redirected)
        self.assertEqual(target_coll, live_results_service.LIVE_PRELIM_COLLECTION)
        self.assertEqual(target["_id"], "7830_22_TRIAL")
        self.assertEqual(target["session_type"], "TRIAL")
        self.assertEqual(target["event_id"], "1234")

    def test_trial_round_on_competition_codex_uses_note_points_and_comp_awards_wc_live(self):
        comp_sess = {
            "_id": "7830_22",
            "session_type": "COMPETITION",
            "type": "IND",
            "date": "2026-12-29",
            "time": "16:30",
        }
        self.assertFalse(_is_competition_context(comp_sess, "tr", {}))
        self.assertTrue(_is_competition_context(comp_sess, "r1", {}))

        trial_snap = {
            "source_used": "fallback",
            "state": "LIVE",
            "round_code": "tr",
            "has_session_jumps": True,
            "entries": [{"bib": 26, "name": "TOMASIAK Kacper", "total_points": 82.4}],
        }
        self.assertTrue(_is_probe_worthy_snapshot(trial_snap))

        mid_comp = _parse_primary_json(
            {
                "data": {
                    "status": {"round": "r1", "label": "1st Round"},
                    "results": [
                        {"bib": 26, "name": "TOMASIAK Kacper", "nsa": "POL", "total": 144.2},
                        {"bib": 20, "name": "PREVC Domen", "nsa": "SLO", "total": 141.0},
                    ],
                }
            },
            "22",
            {},
            {},
            comp_sess,
        )
        self.assertEqual(mid_comp["entries"][0]["competition_points"], 100)
        self.assertEqual(mid_comp["entries"][1]["competition_points"], 80)

    def test_extract_trial_time_and_fallback_table_confrontation(self):
        fis_html = """
        <div class="table-row">
          <div>Trial Round</div>
          <div class="timezone-date" data-date="2026-12-29"></div>
          <div class="timezone-time" data-time="15:15" data-timezone="Europe/Berlin">15:15</div>
        </div>
        """
        trial = _extract_trial_time_from_fis_html(fis_html, fallback_date="2026-12-29")
        self.assertEqual(trial, {"trial_date": "2026-12-29", "trial_time": "15:15"})

        pda_html = """
        <h1>OBERSTDORF (GER) - Trial Round</h1>
        <table>
          <tr><th>Rk</th><th>Bib</th><th>Name</th><th>NSA</th><th>Dist</th><th>Total Pts</th><th>Diff</th></tr>
          <tr><td>1</td><td>26</td><td>TOMASIAK Kacper</td><td>POL</td><td>135.5</td><td>86.4</td><td>0.0</td></tr>
          <tr><td>2</td><td>20</td><td>PREVC Domen</td><td>SLO</td><td>133.0</td><td>82.1</td><td>-4.3</td></tr>
        </table>
        """
        fb_entries = _parse_fallback_html_results(pda_html, {}, {}, False, False, "tr")
        self.assertEqual(len(fb_entries), 2)
        self.assertEqual(fb_entries[0]["jumps"][0]["distance"], 135.5)
        self.assertEqual(fb_entries[0]["total_points"], 86.4)

        chosen = _confront_primary_and_fallback(
            {"state": "STARTING_SOON", "has_session_jumps": False, "entries": [{"bib": 26}], "messages": ["Gate 12"]},
            {"state": "LIVE", "has_session_jumps": True, "entries": fb_entries, "round_code": "tr"},
        )
        self.assertEqual(chosen["state"], "LIVE")
        self.assertEqual(chosen["round_code"], "tr")
        self.assertEqual(chosen["messages"], ["Gate 12"])

    def test_recompute_ranks_overwrites_frozen_ranks_handles_ties_and_rank_change(self):
        comp_sess = {
            "_id": "7830_22",
            "session_type": "COMPETITION",
            "type": "IND",
            "date": "2026-12-29",
        }
        payload = {
            "data": {
                "status": {"round": "r2", "label": "Competition completed"},
                "current": {"bib": 1, "name": "LINDVIK Marius", "distance": 137.0, "points": 168.7},
                "next": None,
                "results": [
                    {
                        "rank": 1,
                        "bib": 1,
                        "name": "LINDVIK Marius",
                        "nsa": "NOR",
                        "jumps": [{"round": 1, "points": 139.7}, {"round": 2, "points": 168.7}],
                        "total": 308.4,
                    },
                    {
                        "rank": 1,  # Zamrożony rank z momentu skoku w R2!
                        "bib": 20,
                        "name": "PREVC Domen",
                        "nsa": "SLO",
                        "jumps": [{"round": 1, "points": 138.6}, {"round": 2, "points": 155.9}],
                        "total": 294.5,
                    },
                    {
                        "rank": 1,  # Remis o 3. miejsce!
                        "bib": 12,
                        "name": "EMBACHER Stephan",
                        "nsa": "AUT",
                        "jumps": [{"round": 1, "points": 130.0}, {"round": 2, "points": 150.0}],
                        "total": 280.0,
                    },
                    {
                        "rank": 3,
                        "bib": 11,
                        "name": "DESCHWANDEN Gregor",
                        "nsa": "SUI",
                        "jumps": [{"round": 1, "points": 135.0}, {"round": 2, "points": 145.0}],
                        "total": 280.0,
                    },
                    {
                        "rank": 2,  # Po remisie na 3. kolejna pozycja MUSI być 5., nie 4.!
                        "bib": 8,
                        "name": "KOBAYASHI Ryoyu",
                        "nsa": "JPN",
                        "jumps": [{"round": 1, "points": 136.3}, {"round": 2, "points": 141.2}],
                        "total": 277.5,
                    },
                ],
            }
        }
        parsed = _parse_primary_json(payload, "22", {}, {}, comp_sess)
        self.assertIsNotNone(parsed)
        ranks = [e["rank"] for e in parsed["entries"]]
        self.assertEqual(ranks, [1, 2, 3, 3, 5])

        # R1 kolejność wg punktów R1: LINDVIK(1), PREVC(2), KOBAYASHI(3), DESCHWANDEN(4), EMBACHER(5)
        # R2 kolejność: LINDVIK(1 -> 0), PREVC(2 -> 0), EMBACHER(3 -> +2), DESCHWANDEN(3 -> +1), KOBAYASHI(5 -> -2)
        changes = {e["name"]: e["rank_change"] for e in parsed["entries"]}
        self.assertEqual(changes["LINDVIK Marius"], 0)
        self.assertEqual(changes["EMBACHER Stephan"], 2)
        self.assertEqual(changes["DESCHWANDEN Gregor"], 1)
        self.assertEqual(changes["KOBAYASHI Ryoyu"], -2)

        # Choć current_jumper nie jest None (zawiera ostatni oddany skok), sesja FINISHED musi dać się zakończyć
        self.assertEqual(parsed["state"], "FINISHED")
        self.assertTrue(is_live_session_complete(parsed))
        ok, msg = evaluate_live_finish_eligibility(parsed, comp_sess)
        self.assertTrue(ok, msg)

    def test_extracts_official_training_and_qualification_times_from_fis_event_html(self):
        event_html = """
        <div class="table-row">
          <div class="gender__item">M</div>
          <a class="g-lg-2 g-xs-2 justify-center hidden-sm-down">TRA</a>
          <div class="clip">Official Training</div>
          <div class="timezone-date" data-date="2026-12-31"></div>
          <div class="timezone-time" data-time="11:30" data-timezone="Europe/Berlin">11:30</div>
          <a href="/DB/general/results.html?sectorcode=JP&raceid=7831" data-ga-codex="329"></a>
        </div>
        <div class="table-row">
          <div class="gender__item">M</div>
          <a class="g-lg-2 g-xs-2 justify-center hidden-sm-down">QUA</a>
          <div class="clip">Qualification</div>
          <div class="timezone-date" data-date="2026-12-31"></div>
          <div class="timezone-time" data-time="14:00" data-timezone="Europe/Berlin">14:00</div>
        </div>
        """
        info = _extract_fis_schedule_info(
            event_html,
            session_type="QUA",
            fallback_date="2026-12-31",
            target_gender="M",
        )
        self.assertEqual(info.get("training_date"), "2026-12-31")
        self.assertEqual(info.get("training_time"), "11:30")
        self.assertEqual(info.get("training_codex"), "329")
        self.assertEqual(info.get("main_time"), "14:00")

    def test_wc_and_coc_queries_caches_channels_and_calendar_fallback_are_separated(self):
        class _RecordingSessionsCollection:
            def __init__(self, docs):
                self._docs = list(docs)
                self.queries = []

            def find(self, query=None, projection=None):
                self.queries.append(dict(query or {}))
                return _FakeCursor(self._docs)

            async def find_one(self, query=None, projection=None, sort=None):
                return None

        now_pl = datetime.datetime.now(live_results_service.WARSAW_TZ)
        active_date = now_pl.strftime("%Y-%m-%d")
        active_time = now_pl.strftime("%H:%M")

        coc_session = {
            "_id": "coc_1",
            "event_id": "9001",
            "event_place": "Engelberg",
            "event_country": "SUI",
            "category_code": "COC",
            "title": "Men's Continental Cup",
            "session_type": "COMPETITION",
            "type": "IND",
            "date": active_date,
            "time": active_time,
            "codex": "4501",
        }
        wc_session = {
            "_id": "wc_1",
            "event_id": "9002",
            "event_place": "Oberstdorf",
            "event_country": "GER",
            "category_code": "WC",
            "title": "Men's World Cup",
            "session_type": "COMPETITION",
            "type": "IND",
            "date": (now_pl + datetime.timedelta(days=2)).strftime("%Y-%m-%d"),
            "time": "16:30",
            "codex": "4502",
        }

        sessions_col = _RecordingSessionsCollection([coc_session, wc_session])
        db = _FakeDb({
            "sessions": sessions_col,
            "hills": _FakeCollection([]),
            "athletes": _FakeCollection([]),
            "system_events": _FakeCollection([]),
        })

        # 1. Separacja zapytań i wyników w find_active_or_next_live_session
        wc_sel = asyncio.run(find_active_or_next_live_session(db, category="WC"))
        coc_sel = asyncio.run(find_active_or_next_live_session(db, category="COC"))

        self.assertIsNone(wc_sel["active_session"])
        self.assertEqual(wc_sel["next_session"]["_id"], "wc_1")
        self.assertEqual(coc_sel["active_session"]["_id"], "coc_1")
        self.assertEqual(coc_sel["codex"], "4501")
        self.assertEqual(sessions_col.queries[0].get("category_code"), {"$nin": ["COC", "FC"]})
        self.assertEqual(sessions_col.queries[1].get("category_code"), "COC")

        # 2. Separacja cache snapshotu i statusu oraz pole channels w get_live_status
        live_results_service._LIVE_STATUS_CACHE.clear()
        live_results_service._get_live_cache().clear()

        async def _fake_fetch_uncached(db_arg, codex, session_doc):
            cat = (session_doc or {}).get("category_code") or "WC"
            return {
                "enabled": True,
                "state": "LIVE",
                "codex": codex,
                "event_place": (session_doc or {}).get("event_place"),
                "round_code": "r1",
                "status_label": f"{cat} Live",
                "entries": [{"bib": 1, "name": f"JUMPER {cat}", "total_points": 120.5, "jumps": [{"round": 1, "distance": 130.0, "points": 120.5}]}],
                "messages": [],
                "raceinfo": {"team": False},
                "source_used": "primary",
                "has_session_jumps": True,
            }

        with (
            patch.object(live_results_service.settings, "LIVE_ENABLED", True),
            patch.object(live_results_service.settings, "LIVE_PRIMARY_URL_TEMPLATE", "https://example.invalid/{codex}"),
            patch.object(live_results_service, "_fetch_live_snapshot_uncached", new=AsyncMock(side_effect=_fake_fetch_uncached)),
        ):
            nav_status = asyncio.run(get_live_status(db))
            wc_status = asyncio.run(get_live_status(db, category="WC"))
            coc_status = asyncio.run(get_live_status(db, category="COC"))

            # Zbiorczy status nawigacji świeci, gdy choćby COC ma transmisję LIVE
            self.assertEqual(nav_status["state"], "LIVE")
            self.assertEqual(nav_status["pulse_level"], "strong")
            self.assertEqual(nav_status["channels"]["WC"]["state"], "IDLE")
            self.assertEqual(nav_status["channels"]["COC"]["state"], "LIVE")
            self.assertEqual(nav_status["channels"]["COC"]["label"], "Engelberg")

            # Indywidualne statusy per cykl są odseparowane
            self.assertEqual(wc_status["state"], "IDLE")
            self.assertIsNone(wc_status["active_session"])
            self.assertEqual(wc_status["next_session"]["event_place"], "Oberstdorf")
            self.assertEqual(coc_status["state"], "LIVE")
            self.assertEqual(coc_status["active_session"]["event_place"], "Engelberg")

            # Osobne klucze w _LIVE_STATUS_CACHE i _LIVE_CACHE
            self.assertIn("status:ALL", live_results_service._LIVE_STATUS_CACHE)
            self.assertIn("status:WC", live_results_service._LIVE_STATUS_CACHE)
            self.assertIn("status:COC", live_results_service._LIVE_STATUS_CACHE)
            self.assertIn("snap:COC:4501", live_results_service._get_live_cache())

            # Współdzielenie tego samego codexu w dwóch kategoriach nie nadpisuje cache
            snap_wc = asyncio.run(get_live_results_snapshot(db, codex_override="4501", category="WC"))
            snap_coc = asyncio.run(get_live_results_snapshot(db, codex_override="4501", category="COC"))
            self.assertEqual(snap_wc["category"], "WC")
            self.assertEqual(snap_coc["category"], "COC")
            self.assertIn("snap:WC:4501", live_results_service._get_live_cache())
            self.assertIn("snap:COC:4501", live_results_service._get_live_cache())

        # 3. Fallback kalendarzowy dla COC odpytuje target_category="COC"
        live_results_service._LIVE_STATUS_CACHE.clear()
        empty_db = _FakeDb({
            "sessions": _RecordingSessionsCollection([]),
            "hills": _FakeCollection([]),
            "athletes": _FakeCollection([]),
            "system_events": _FakeCollection([]),
        })

        async def _fake_calendar(db_arg, target_category="WC", gender="M", force_refresh=False):
            return {
                "found": True,
                "place": "Klingenthal" if target_category == "COC" else "Bischofshofen",
                "country_code": "GER" if target_category == "COC" else "AUT",
                "competition_type": target_category,
                "session_type": "COMPETITION",
                "type": "IND",
                "date": "2027-01-10",
                "time": "14:00",
                "season": "2027",
                "event_id": "cal-1",
            }

        with (
            patch.object(live_results_service.settings, "LIVE_ENABLED", True),
            patch("app.services.prediction.calendar_service.get_next_upcoming_competition", new=AsyncMock(side_effect=_fake_calendar)) as cal_mock,
        ):
            coc_fallback_status = asyncio.run(get_live_status(empty_db, category="COC"))
            self.assertEqual(coc_fallback_status["next_session"]["event_place"], "Klingenthal")
            self.assertEqual(coc_fallback_status["next_session"]["category_code"], "COC")
            called_categories = [call.kwargs.get("target_category") for call in cal_mock.call_args_list]
            self.assertIn("COC", called_categories)
            self.assertIn("WC", called_categories)

    def test_parses_fis_pda_training_completed_with_dns_in_total_pts(self):
        # Dokładny format obserwowany na live.fis-ski.com/jp-0331/results-pda.htm (T2, DNS w kolumnie Total Pts)
        xml_raw = '<lt>a:3:{s:5:"runno";a:1:{i:0;i:1;}s:4:"live";a:4:{i:0;i:5;i:1;i:3495;i:2;s:2:"jp";i:3;i:1792;}s:5:"round";a:1:{i:0;s:2:"T2";}}</lt>'
        xml_info = _parse_fallback_status_xml(xml_raw)
        self.assertEqual(xml_info["round_code"], "t2")

        msg_htm = '<div class="status"><i>Official Training Jump <b>2</b> completed</i></div>'
        status_lbl = _extract_status_label_from_html(msg_htm)
        self.assertEqual(status_lbl, "Official Training Jump 2 completed")

        table_html = """
        <table>
          <tr><th>Rk</th><th>Bib</th><th>Name</th><th>NSA</th><th>Dist</th><th>Total Pts</th><th>Diff</th></tr>
          <tr><td>1</td><td>15</td><td>PREVC Domen</td><td>SLO</td><td>142.0</td><td>94.1</td><td></td></tr>
          <tr><td>2</td><td>2</td><td>LINDVIK Marius</td><td>NOR</td><td>140.0</td><td>92.1</td><td>-2.0</td></tr>
          <tr><td></td><td>14</td><td>TOMASIAK Kacper</td><td>POL</td><td></td><td>DNS</td><td></td></tr>
          <tr><td></td><td>5</td><td>KOBAYASHI Ryoyu</td><td>JPN</td><td></td><td>DNS</td><td></td></tr>
        </table>
        """
        entries = _parse_fallback_html_results(
            html_text=table_html,
            by_fis={},
            by_name_country={},
            is_competition=False,
            is_team=False,
            round_code="t2",
        )
        self.assertEqual(len(entries), 4)
        by_name = {e["name"]: e for e in entries}
        self.assertEqual(by_name["PREVC Domen"]["rank"], 1)
        self.assertEqual(by_name["PREVC Domen"]["total_points"], 94.1)
        self.assertEqual(by_name["TOMASIAK Kacper"]["status"], "DNS")
        self.assertIsNone(by_name["TOMASIAK Kacper"]["total_points"])
        self.assertEqual(by_name["KOBAYASHI Ryoyu"]["status"], "DNS")

        snap = {
            "enabled": True,
            "state": "FINISHED",
            "round_code": "t2",
            "status_label": status_lbl,
            "entries": entries,
            "startlist_count": 4,
            "has_session_jumps": True,
            "source_used": "fallback",
        }
        self.assertTrue(is_live_session_complete(snap))
        ok, err = evaluate_live_finish_eligibility(snap, {"_id": "gapa_qua", "session_type": "QUA"})
        self.assertTrue(ok, msg=err)

    def test_auto_saves_completed_training_before_returning_idle_for_qua(self):
        now_pl = datetime.datetime.now(live_results_service.WARSAW_TZ)
        qua_dt = now_pl + datetime.timedelta(hours=3)
        qua_doc = {
            "_id": "7914_0331",
            "event_id": "7914",
            "event_place": "Garmisch-Partenkirchen",
            "event_country": "GER",
            "category_code": "WC",
            "title": "Qualification",
            "session_type": "QUA",
            "type": "IND",
            "date": qua_dt.strftime("%Y-%m-%d"),
            "time": qua_dt.strftime("%H:%M"),
            "codex": "0331",
        }
        db = _FakeDb({
            "sessions": _FakeCollection([qua_doc]),
            "hills": _FakeCollection([]),
            "athletes": _FakeCollection([]),
            "system_events": _FakeCollection([]),
        })
        live_results_service._LIVE_STATUS_CACHE.clear()
        live_results_service._get_live_cache().clear()

        finished_t2_snap = {
            "enabled": True,
            "state": "FINISHED",
            "round_code": "t2",
            "status_label": "Official Training Jump 2 completed",
            "entries": [
                {"bib": 15, "name": "PREVC Domen", "country": "SLO", "rank": 1, "total_points": 94.1, "jumps": [{"round": 2, "distance": 142.0, "points": 94.1}]},
                {"bib": 5, "name": "KOBAYASHI Ryoyu", "country": "JPN", "rank": None, "status": "DNS", "total_points": None, "jumps": []},
            ],
            "startlist_count": 2,
            "has_session_jumps": True,
            "source_used": "fallback",
            "messages": [],
            "raceinfo": {"team": False},
        }

        with (
            patch.object(live_results_service.settings, "LIVE_ENABLED", True),
            patch.object(live_results_service.settings, "LIVE_PRIMARY_URL_TEMPLATE", "https://example.invalid/{codex}"),
            patch.object(live_results_service, "_fetch_live_snapshot_uncached", new=AsyncMock(return_value=finished_t2_snap)),
            patch.object(live_results_service, "persist_live_session_provisional", new=AsyncMock(return_value={"saved": True, "status": "saved_provisional"})) as persist_mock,
            patch.object(live_results_service, "_get_fis_event_schedule_info", new=AsyncMock(return_value={})),
        ):
            res = asyncio.run(get_live_results_snapshot(db, category="WC"))
            self.assertEqual(res["state"], "IDLE")
            self.assertGreaterEqual(persist_mock.await_count, 1)

    def test_extracts_bare_hosts_from_server_list_and_parses_fis_pda_subpoints(self):
        hosts = _extract_hosts_from_server_list({"servers": [["live.fis.novius.net", 20000, 0], ["https://o2.novius.net", 6000, 0]]})
        self.assertEqual(hosts, ["https://live.fis.novius.net", "https://o2.novius.net"])

        # Rzeczywista struktura FIS PDA 99 z col_subpoints dla treningu (bez not sędziów)
        tr_html = """
        <ul class="jp">
          <li class="tableheader">
            <div class="col_rank">Rk</div>
            <div class="col_quali"></div>
            <div class="col_bib">Bib</div>
            <div class="col_name">Name</div>
            <div class="col_nsa">NSA</div>
            <div class="col_subpoints currentround1">Speed</div>
            <div class="col_subpoints currentround1">Wind</div>
            <div class="col_subpoints currentround1">Wind<br/>Comp</div>
            <div class="col_subpoints currentround1">Gate</div>
            <div class="col_subpoints currentround1">Gate<br/>Comp</div>
            <div class="col_subpoints distance_points currentround1">D.Pts</div>
            <div class="col_subpoints col_rounddistance">Dist</div>
            <div class="col_points">Total<br/>Pts</div>
            <div class="col_pointsdiff">Diff</div>
          </li>
          <li class="SLO 7091">
            <div class="col_rank">1</div>
            <div class="col_quali"></div>
            <div class="col_bib">15</div>
            <div class="col_name col_athlete" data-fiscode="7091">PREVC Domen</div>
            <div class="col_nsa">SLO</div>
            <div class="col_subpoints currentround1">89.8</div>
            <div class="col_subpoints currentround1">0.03</div>
            <div class="col_subpoints currentround1">-0.3</div>
            <div class="col_subpoints currentround1">13</div>
            <div class="col_subpoints currentround1">3.8</div>
            <div class="col_subpoints distance_points currentround1">90.6</div>
            <div class="col_subpoints col_rounddistance">142.0</div>
            <div class="col_points">94.1</div>
            <div class="col_pointsdiff"></div>
          </li>
        </ul>
        """
        entries = _parse_fallback_html_results(tr_html, {}, {}, False, False, "t2")
        self.assertEqual(len(entries), 1)
        j = entries[0]["jumps"][0]
        self.assertEqual(j["speed"], 89.8)
        self.assertEqual(j["wind"], 0.03)
        self.assertEqual(j["wind_comp"], -0.3)
        self.assertEqual(j["gate"], 13)
        self.assertEqual(j["gate_comp"], 3.8)
        self.assertEqual(j["distance_points"], 90.6)
        self.assertEqual(j["distance"], 142.0)
        self.assertEqual(j["points"], 94.1)

    def test_parses_2round_pda_merges_judgetotal_and_enriches_primary(self):
        comp_html = """
        <ul class="jp">
          <li class="tableheader">
            <div class="col_rank">Rk</div>
            <div class="col_previous_rank">PR</div>
            <div class="col_bib">Bib</div>
            <div class="col_name">Name</div>
            <div class="col_nsa">NSA</div>
            <div class="col_multiplelines round1 currentround2">Round 1 Dist Pts Rk</div>
            <div class="col_subpoints currentround2">Speed</div>
            <div class="col_subpoints currentround2">Wind</div>
            <div class="col_subpoints currentround2">Wind Comp</div>
            <div class="col_subpoints currentround2">Gate</div>
            <div class="col_subpoints currentround2">Gate Comp</div>
            <div class="col_subpoints currentround2">J.Pts</div>
            <div class="col_subpoints distance_points currentround2">D.Pts</div>
            <div class="col_subpoints col_rounddistance">Dist</div>
            <div class="col_subpoints col_roundpoints">Rd Pts</div>
            <div class="col_points">Total Pts</div>
            <div class="col_pointsdiff">Diff</div>
          </li>
          <li class="SLO 8132">
            <div class="col_rank">1</div>
            <div class="col_previous_rank">2</div>
            <div class="col_bib">3</div>
            <div class="col_name col_athlete" data-fiscode="8132">PREVC Nika</div>
            <div class="col_nsa">SLO</div>
            <div class="round1 currentround2"><div class="col_subpoints">134.0</div><div class="col_subpoints">153.7</div><div class="col_rank_rd">1</div></div>
            <div class="col_subpoints currentround2">92.5</div>
            <div class="col_subpoints currentround2">-0.52</div>
            <div class="col_subpoints currentround2">8.4</div>
            <div class="col_subpoints currentround2">25</div>
            <div class="col_subpoints currentround2">4.0</div>
            <div class="col_subpoints currentround2">55.5</div>
            <div class="col_subpoints distance_points currentround2">80.7</div>
            <div class="col_subpoints col_rounddistance">131.5</div>
            <div class="col_subpoints col_roundpoints">148.6</div>
            <div class="col_points">302.3</div>
            <div class="col_pointsdiff"></div>
          </li>
        </ul>
        """
        entries = _parse_fallback_html_results(comp_html, {}, {}, True, False, "r2")
        judges_html = """
        <ul class="jp">
          <li class="SLO 8132">
            <div class="col_rank">1</div>
            <div class="col_multiplelines judges">
              <div class="line1">
                <div class="col_bib">3</div>
                <div class="col_name" data-fiscode="8132">PREVC Nika</div>
                <div class="col_nsa">SLO</div>
              </div>
              <div class="line2">
                <div class="col_bib judges">1</div>
                <div class="col_judgepoints">18.0</div>
                <div class="col_judgepoints discard">18.5</div>
                <div class="col_judgepoints">18.0</div>
                <div class="col_judgepoints">18.5</div>
                <div class="col_judgepoints discard">18.0</div>
                <div class="col_points judges">54.5</div>
              </div>
              <div class="line3">
                <div class="col_bib judges">2</div>
                <div class="col_judgepoints discard">18.0</div>
                <div class="col_judgepoints">18.5</div>
                <div class="col_judgepoints">18.5</div>
                <div class="col_judgepoints discard">19.0</div>
                <div class="col_judgepoints">18.5</div>
                <div class="col_points judges">55.5</div>
              </div>
            </div>
          </li>
        </ul>
        """
        _merge_fis_judgetotal(entries, judges_html, {}, {})
        self.assertEqual(len(entries[0]["jumps"]), 2)
        self.assertEqual(entries[0]["jumps"][0]["distance"], 134.0)
        self.assertEqual(entries[0]["jumps"][0]["judge_scores"], [18.0, 18.5, 18.0, 18.5, 18.0])
        self.assertEqual(entries[0]["jumps"][0]["judge_points"], 54.5)
        self.assertEqual(entries[0]["jumps"][1]["distance"], 131.5)
        self.assertEqual(entries[0]["jumps"][1]["judge_scores"], [18.0, 18.5, 18.5, 19.0, 18.5])
        self.assertEqual(entries[0]["jumps"][1]["speed"], 92.5)

        # Wzbogacenie niepełnych skoków primary o dane z fallbacku FIS
        partial_primary = {
            "state": "LIVE",
            "round_code": "r2",
            "has_session_jumps": True,
            "entries": [
                {
                    "rank": 1,
                    "bib": 3,
                    "fis_code": "8132",
                    "name": "PREVC Nika",
                    "country": "SLO",
                    "total_points": 302.3,
                    "jumps": [{"round": 1, "points": 153.7}, {"round": 2, "points": 148.6}],
                }
            ],
        }
        enriched = _confront_primary_and_fallback(
            partial_primary,
            {"state": "LIVE", "round_code": "r2", "has_session_jumps": True, "entries": entries},
        )
        self.assertEqual(enriched["entries"][0]["jumps"][1]["distance"], 131.5)
        self.assertEqual(enriched["entries"][0]["jumps"][1]["speed"], 92.5)
        self.assertEqual(enriched["entries"][0]["jumps"][1]["judge_scores"], [18.0, 18.5, 18.5, 19.0, 18.5])

    def test_clears_stale_next_jumper_detects_finished_and_orders_live_training_before_qua(self):
        qua_doc = {
            "_id": "7914_0331",
            "event_id": "7914",
            "raceId": "7914",
            "codex": "0331",
            "event_place": "Garmisch-Partenkirchen",
            "session_type": "QUA",
            "type": "IND",
            "date": "2026-12-31",
            "time": "16:30",
        }
        payload = {
            "data": {
                "status": {"round": "t2", "label": "Training 2"},
                "current": {"bib": 61, "name": "BAYER Ben", "distance": 126.0, "points": 59.5},
                "next": {"bib": 61, "name": "BAYER Ben"},
                "startlist": {
                    "jumpers": [
                        {"bib": 15, "name": "PREVC Domen", "nsa": "SLO"},
                        {"bib": 61, "name": "BAYER Ben", "nsa": "GER"},
                        {"bib": 5, "name": "KOBAYASHI Ryoyu", "nsa": "JPN"},
                    ]
                },
                "results": [
                    {"rank": 1, "bib": 15, "name": "PREVC Domen", "nsa": "SLO", "distance": 142.0, "total": 94.1},
                    {"rank": 2, "bib": 61, "name": "BAYER Ben", "nsa": "GER", "distance": 126.0, "total": 59.5},
                    {"bib": None, "name": "KOBAYASHI Ryoyu", "nsa": "JPN", "status": "DNS"},
                ],
            }
        }
        # Popraw bib dla KOBAYASHI aby mapował się 1:1 ze startlisty
        payload["data"]["results"][2]["bib"] = 5
        parsed = _parse_primary_json(payload, "0331", {}, {}, qua_doc)
        self.assertIsNotNone(parsed)
        self.assertIsNone(parsed["next_jumper"])
        self.assertEqual(parsed["state"], "FINISHED")
        ok, err = evaluate_live_finish_eligibility(parsed, qua_doc)
        self.assertTrue(ok, msg=err)

        # Nawet jeśli snapshot miałby zostawiony nieaktualny next_jumper mimo kompletu wyników, admin może zakończyć sesję
        forced_stale = dict(parsed, state="LIVE", next_jumper={"bib": 61, "name": "BAYER Ben"})
        ok2, err2 = evaluate_live_finish_eligibility(forced_stale, qua_doc)
        self.assertTrue(ok2, msg=err2)

        # Zapis Treningu 2 przed Treningiem 1 ustawia godzinę wcześniej niż Kwalifikacje (16:30)
        db = _FakeDb({"sessions": _FakeCollection([qua_doc]), "live_prelim_sessions": _FakeCollection([])})
        target_t2, redirected, target_coll = asyncio.run(_resolve_live_save_target_doc(db, qua_doc, "t2"))
        self.assertTrue(redirected)
        self.assertEqual(target_coll, live_results_service.LIVE_PRELIM_COLLECTION)
        self.assertEqual(target_t2["_id"], "7914_0331_TRAINING")
        self.assertEqual(target_t2["session_type"], "TRAINING")
        self.assertLess(target_t2["time"], "16:30")

    def test_completed_training_sibling_does_not_leak_fake_future_countdown_into_qua(self):
        today_str = datetime.datetime.now(live_results_service.WARSAW_TZ).strftime("%Y-%m-%d")
        qua_doc = {
            "_id": "7914_0331",
            "event_id": "7914",
            "event_place": "Garmisch-Partenkirchen",
            "category_code": "WC",
            "session_type": "QUA",
            "gender": "M",
            "date": today_str,
            "time": "16:30",
        }
        completed_tr_doc = {
            "_id": "7914_0331_TRAINING_2",
            "event_id": "7914",
            "event_place": "Garmisch-Partenkirchen",
            "category_code": "WC",
            "session_type": "TRAINING",
            "gender": "M",
            "date": today_str,
            "time": "14:30",
            "results_status": "PROVISIONAL",
            "results_source": "LIVE",
            "results_data": {"results": [{"rank": 1, "name": "PREVC Domen"}]},
        }
        db = _FakeDb({"sessions": _FakeCollection([qua_doc, completed_tr_doc])})
        summary = {"session_type": "QUA", "date": today_str, "time": "16:30", "event_id": "7914"}
        with patch.object(live_results_service, "_get_fis_event_schedule_info", new=AsyncMock(return_value={})):
            enriched = asyncio.run(_enrich_summary_with_fis_schedule(summary, qua_doc, db=db))
        self.assertIsNone(enriched.get("training_time"))

    def test_tcs_ko_round1_winners_5_lucky_losers_and_r2_cancelled_revert(self):
        comp_doc = {
            "_id": "7915_0332",
            "event_id": "7915",
            "event_place": "Garmisch-Partenkirchen",
            "category_code": "WC",
            "session_type": "COMPETITION",
            "type": "IND",
            "season": "2027",
            "date": "2027-01-01",
            "time": "14:00",
        }
        # 25 par (50 skoczków): dla par 1..20 wygrywa wyższy Bib (np. 122.0 vs 110.0),
        # dla par 21..25 (26..30 vs 25..21 -> nie: pary 21..25 to 46..50 vs 5..1):
        # wygrywa niższy Bib z wysoką notą (~145.0), a przegrany ma wysoką notę (131.0..135.0 -> 5 Lucky Loserów!),
        # dodatkowo w parze 20 (bib 45 vs 6) przegrany bib 6 ma 128.0 (6. przegrany -> NIE wchodzi do LL!),
        # mimo że ma więcej niż zwycięzca pary 1 (bib 26: 122.0)!
        results = []
        for pair_no in range(1, 26):
            high_bib = 25 + pair_no   # 26..50
            low_bib = 26 - pair_no    # 25..1
            if pair_no <= 19:
                pts_high = 122.0 + pair_no * 0.2   # 122.2 .. 125.8 (wygrywa)
                pts_low = 110.0 + pair_no * 0.2    # 110.2 .. 113.8 (przegrywa)
            elif pair_no == 20:
                pts_high = 129.0                   # bib 45 wygrywa parę
                pts_low = 128.0                    # bib 6 -> 6. przegrany (poza TOP 5 LL, mimo > 122.2!)
            else:
                pts_low = 140.0 + (pair_no - 20)   # bib 5..1 wygrywa mocno
                pts_high = 130.0 + (pair_no - 20)  # bib 46..50 -> 5 Lucky Loserów (131..135)!

            results.append({
                "rank": 1,
                "bib": high_bib,
                "name": f"JUMPER {high_bib}",
                "nsa": "AUT",
                "jumps": [{"round": 1, "distance": 130.0, "points": pts_high}],
                "total": pts_high,
            })
            results.append({
                "rank": 1,
                "bib": low_bib,
                "name": f"JUMPER {low_bib}",
                "nsa": "GER",
                "jumps": [{"round": 1, "distance": 130.0, "points": pts_low}],
                "total": pts_low,
            })

        payload_r1 = {
            "data": {
                "status": {"round": "r1", "label": "1st Round"},
                "results": results,
            }
        }
        parsed_r1 = _parse_primary_json(payload_r1, "0332", {}, {}, comp_doc)
        self.assertIsNotNone(parsed_r1)
        self.assertEqual(parsed_r1["ko_mode"], "ACTIVE")

        by_bib = {e["bib"]: e for e in parsed_r1["entries"]}
        # Bib 26 (122.2) WYGRAŁ swoją parę -> jest w Top 30 mimo że miał mniej pkt niż bib 6 (128.0)!
        self.assertEqual(by_bib[26]["ko_status"], "WON")
        self.assertTrue(by_bib[26]["ko_guaranteed"])
        self.assertLessEqual(by_bib[26]["rank"], 30)

        # Bib 46..50 to 5 Lucky Loserów (LL5..LL1) -> również w Top 30 i ko_guaranteed=True (koniec serii)
        for ll_rank, bib_id in enumerate([50, 49, 48, 47, 46], start=1):
            self.assertEqual(by_bib[bib_id]["ko_status"], "LL")
            self.assertEqual(by_bib[bib_id]["ko_ll_rank"], ll_rank)
            self.assertTrue(by_bib[bib_id]["ko_guaranteed"])
            self.assertLessEqual(by_bib[bib_id]["rank"], 30)

        # Bib 6 (128.0) jest 6. przegranym -> LOST i 31. miejsce!
        self.assertEqual(by_bib[6]["ko_status"], "LOST")
        self.assertFalse(by_bib[6]["ko_guaranteed"])
        self.assertEqual(by_bib[6]["rank"], 31)

        # Gdy 2. seria zostaje odwołana (konkurs jednoseryjny oficjalny), ranking koryguje się czysto po notach!
        payload_cancelled = {
            "data": {
                "status": {"round": "official", "label": "Official Results (2nd round cancelled)"},
                "results": results,
            }
        }
        parsed_cancelled = _parse_primary_json(payload_cancelled, "0332", {}, {}, comp_doc)
        self.assertIsNotNone(parsed_cancelled)
        self.assertEqual(parsed_cancelled["ko_mode"], "CANCELLED_R2_BY_NOTES")
        by_bib_c = {e["bib"]: e for e in parsed_cancelled["entries"]}
        # Po odwołaniu 2. serii bib 6 (128.0) wraca przed bib 26 (122.2) wg czystej noty!
        self.assertLess(by_bib_c[6]["rank"], by_bib_c[26]["rank"])
        self.assertIsNone(by_bib_c[6].get("ko_status"))


if __name__ == "__main__":
    unittest.main()
