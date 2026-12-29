import asyncio
import unittest

from app.services.scrapers.live_results_service import (
    _confront_primary_and_fallback,
    _extract_fis_schedule_info,
    _extract_trial_time_from_fis_html,
    _is_competition_context,
    _is_probe_worthy_snapshot,
    _merge_r1_and_r2_entries,
    _parse_fallback_html_results,
    _parse_primary_json,
    _recompute_live_rankings,
    _resolve_live_save_target_doc,
    _resolve_session_display_summary,
    evaluate_live_finish_eligibility,
    is_live_session_complete,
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
        target, redirected = asyncio.run(_resolve_live_save_target_doc(db, comp_doc, "tr"))
        self.assertTrue(redirected)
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


if __name__ == "__main__":
    unittest.main()
