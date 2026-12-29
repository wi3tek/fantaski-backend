import asyncio
import unittest
from unittest.mock import patch

import pymupdf

from app.controller.stats_controller import (
    _build_tcs_ko_classified,
    _pair_tcs_ko_from_qua,
    _select_tcs_ko_startlist_doc,
    _try_resolve_pairs_from_official_startlist,
)
from app.services.prediction.start_list_service import extract_ko_startlist_order_from_pdf


def _build_oberstdorf_50_qua_rows() -> list[dict]:
    """
    Tworzy 50 zakwalifikowanych skoczków wzorowanych na kwalifikacjach w Oberstdorfie (28.12.2026)
    z 5 dokładnymi remisami ex aequo, gdzie w tabeli QUA FIS wyższy Bib jest przed niższym Bib.
    """
    # Bazowe punkty malejące dla slotów 1..50
    rows_by_slot: dict[int, dict] = {}
    for slot in range(1, 51):
        pts = round(155.0 - slot * 1.1, 1)
        rows_by_slot[slot] = {
            "rank": slot,
            "bib": str(60 - slot),  # domyślnie różne biby
            "fis_code": str(7000 + slot),
            "name": f"JUMPER Slot{slot:02d}",
            "country": "AUT" if slot % 2 == 0 else "GER",
            "distance": round(140.0 - slot * 0.4, 1),
            "total_points": pts,
            "status": "Classified",
        }

    # 1) #10 ex aequo (133.9 pkt): SUNDAL (Bib 10) vs DESCHWANDEN (Bib 15)
    rows_by_slot[10].update({
        "rank": 10, "bib": "15", "fis_code": "7115",
        "name": "DESCHWANDEN Gregor", "country": "SUI", "total_points": 133.9, "distance": 131.5,
    })
    rows_by_slot[11].update({
        "rank": 10, "bib": "10", "fis_code": "7110",
        "name": "SUNDAL Kristoffer Eriksen", "country": "NOR", "total_points": 133.9, "distance": 132.0,
    })

    # 2) #17 ex aequo (125.3 pkt): FOUBERT (Bib 24) vs SATO (Bib 30)
    rows_by_slot[17].update({
        "rank": 17, "bib": "30", "fis_code": "7130",
        "name": "SATO Yukiya", "country": "JPN", "total_points": 125.3, "distance": 127.5,
    })
    rows_by_slot[18].update({
        "rank": 17, "bib": "24", "fis_code": "7124",
        "name": "FOUBERT Valentin", "country": "FRA", "total_points": 125.3, "distance": 128.0,
    })

    # 3) #21 ex aequo (124.3 pkt): KOUDELKA (Bib 25) vs FORFANG (Bib 29)
    rows_by_slot[21].update({
        "rank": 21, "bib": "29", "fis_code": "7129",
        "name": "FORFANG Johann Andre", "country": "NOR", "total_points": 124.3, "distance": 126.5,
    })
    rows_by_slot[22].update({
        "rank": 21, "bib": "25", "fis_code": "7125",
        "name": "KOUDELKA Roman", "country": "CZE", "total_points": 124.3, "distance": 126.0,
    })

    # 4) #27 ex aequo (120.0 pkt): COLBY (Bib 26) vs FRANTZ (Bib 32)
    rows_by_slot[27].update({
        "rank": 27, "bib": "32", "fis_code": "7132",
        "name": "FRANTZ Tate", "country": "USA", "total_points": 120.0, "distance": 124.0,
    })
    rows_by_slot[28].update({
        "rank": 27, "bib": "26", "fis_code": "7126",
        "name": "COLBY Jason", "country": "USA", "total_points": 120.0, "distance": 124.5,
    })

    # 5) #35 ex aequo (113.4 pkt): WĄSEK (Bib 31) vs ZOGRAFSKI (Bib 35)
    rows_by_slot[35].update({
        "rank": 35, "bib": "35", "fis_code": "7135",
        "name": "ZOGRAFSKI Vladimir", "country": "BUL", "total_points": 113.4, "distance": 121.0,
    })
    rows_by_slot[36].update({
        "rank": 35, "bib": "31", "fis_code": "7131",
        "name": "WĄSEK Paweł", "country": "POL", "total_points": 113.4, "distance": 121.5,
    })

    # Upewnij się, że pozostałe punkty są ściśle oddzielone od 5 remisów
    # (1..9 > 133.9; 12..16 między 133.9 a 125.3; 19..20 między 125.3 a 124.3;
    #  23..26 między 124.3 a 120.0; 29..34 między 120.0 a 113.4; 37..50 < 113.4)
    ranges = [
        (range(1, 10), 150.0, 1.0),
        (range(12, 17), 132.0, 1.0),
        (range(19, 21), 125.0, 0.3),
        (range(23, 27), 123.5, 0.7),
        (range(29, 35), 119.0, 0.8),
        (range(37, 51), 112.0, 0.8),
    ]
    for rng, start_pts, step in ranges:
        for offset, s in enumerate(rng):
            rows_by_slot[s]["total_points"] = round(start_pts - offset * step, 1)

    rows = [rows_by_slot[s] for s in range(1, 51)]
    # Dodaj DSQ przed Top 50 żeby sprawdzić wykluczenie
    rows.insert(0, {
        "rank": 1,
        "bib": "1",
        "fis_code": "9999",
        "name": "DISQUALIFIED Jumper",
        "country": "AUT",
        "total_points": 160.0,
        "status": "DSQ",
    })
    return rows


def _make_ko_startlist_pdf_bytes(pairs: list[dict], reverse_order: bool = False) -> bytes:
    """Generuje testowy PDF Start List 1. serii z parami w kolejności skoków."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 40
    page.insert_text((40, y), "FIS SKI JUMPING WORLD CUP - START LIST 1ST ROUND", fontsize=11)
    y += 16
    # Zmyłka w nagłówku (rekord skoczni nie powinien zaburzać kolejności pary #1)
    page.insert_text((40, y), "HILL RECORD: 143.5 m JUMPER Slot01 AUT", fontsize=9)
    y += 20

    def _pdf_safe(txt: str) -> str:
        # Domyślny font Type1 helv w PyMuPDF nie obsługuje polskich znaków diakrytycznych —
        # transliteracja sprawdza zarazem dopasowanie ASCII <-> UTF-8 (np. WASEK <-> WĄSEK).
        return (
            txt.replace("Ą", "A").replace("ą", "a")
            .replace("Ł", "L").replace("ł", "l")
            .replace("Ć", "C").replace("ć", "c")
            .replace("Ę", "E").replace("ę", "e")
            .replace("Ń", "N").replace("ń", "n")
            .replace("Ó", "O").replace("ó", "o")
            .replace("Ś", "S").replace("ś", "s")
            .replace("Ź", "Z").replace("ź", "z")
            .replace("Ż", "Z").replace("ż", "z")
        )

    iter_pairs = list(reversed(pairs)) if reverse_order else pairs
    for p in iter_pairs:
        if y > 780:
            page = doc.new_page(width=595, height=842)
            y = 40
        first, second = (p["favorite"], p["challenger"]) if reverse_order else (p["challenger"], p["favorite"])
        page.insert_text((40, y), f"Group {p['pair_no']}  {first['ko_seed']}  {_pdf_safe(first['name'])}  {first['country']}  {first['qua_points']:.1f}", fontsize=9)
        y += 13
        page.insert_text((40, y), f"         {second['ko_seed']}  {_pdf_safe(second['name'])}  {second['country']}  {second['qua_points']:.1f}", fontsize=9)
        y += 16

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class _FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, *args, **kwargs):
        return self

    async def to_list(self, length=None):
        return list(self._docs[:length]) if length is not None else list(self._docs)


class _FakeCollection:
    def __init__(self, docs):
        self._docs = list(docs)
        self.updated = []

    def find(self, query=None, projection=None):
        return _FakeCursor(self._docs)

    async def update_one(self, flt, update):
        self.updated.append((flt, update))


class TcsKoPairingsTests(unittest.TestCase):
    def test_oberstdorf_five_ties_resolve_by_bib_asc(self):
        rows = _build_oberstdorf_50_qua_rows()
        classified = _build_tcs_ko_classified(rows)
        self.assertEqual(len(classified), 50)
        self.assertTrue(all(item["name"] != "DISQUALIFIED Jumper" for item in classified))

        pairs = _pair_tcs_ko_from_qua(classified)
        self.assertEqual(len(pairs), 25)
        by_pair_no = {p["pair_no"]: p for p in pairs}

        # Kolejność skoków: Para 1 (#26 vs #25), Para 25 (#50 vs #1)
        self.assertEqual(by_pair_no[1]["challenger"]["ko_seed"], 26)
        self.assertEqual(by_pair_no[1]["favorite"]["ko_seed"], 25)
        self.assertEqual(by_pair_no[25]["challenger"]["ko_seed"], 50)
        self.assertEqual(by_pair_no[25]["favorite"]["ko_seed"], 1)

        # 1) #10 ex aequo: SUNDAL (Bib 10 -> slot #10, Para 16) przed DESCHWANDEN (Bib 15 -> slot #11, Para 15)
        self.assertEqual(by_pair_no[16]["favorite"]["name"], "SUNDAL Kristoffer Eriksen")
        self.assertEqual(by_pair_no[16]["favorite"]["ko_seed"], 10)
        self.assertEqual(by_pair_no[16]["challenger"]["ko_seed"], 41)
        self.assertEqual(by_pair_no[15]["favorite"]["name"], "DESCHWANDEN Gregor")
        self.assertEqual(by_pair_no[15]["favorite"]["ko_seed"], 11)
        self.assertEqual(by_pair_no[15]["challenger"]["ko_seed"], 40)

        # 2) #17 ex aequo: FOUBERT (Bib 24 -> slot #17, Para 9) przed SATO (Bib 30 -> slot #18, Para 8)
        self.assertEqual(by_pair_no[9]["favorite"]["name"], "FOUBERT Valentin")
        self.assertEqual(by_pair_no[9]["favorite"]["ko_seed"], 17)
        self.assertEqual(by_pair_no[9]["challenger"]["ko_seed"], 34)
        self.assertEqual(by_pair_no[8]["favorite"]["name"], "SATO Yukiya")
        self.assertEqual(by_pair_no[8]["favorite"]["ko_seed"], 18)
        self.assertEqual(by_pair_no[8]["challenger"]["ko_seed"], 33)

        # 3) #21 ex aequo: KOUDELKA (Bib 25 -> slot #21, Para 5) przed FORFANG (Bib 29 -> slot #22, Para 4)
        self.assertEqual(by_pair_no[5]["favorite"]["name"], "KOUDELKA Roman")
        self.assertEqual(by_pair_no[5]["favorite"]["ko_seed"], 21)
        self.assertEqual(by_pair_no[5]["challenger"]["ko_seed"], 30)
        self.assertEqual(by_pair_no[4]["favorite"]["name"], "FORFANG Johann Andre")
        self.assertEqual(by_pair_no[4]["favorite"]["ko_seed"], 22)
        self.assertEqual(by_pair_no[4]["challenger"]["ko_seed"], 29)

        # 4) #27 ex aequo: COLBY (Bib 26 -> slot #27, Para 2) przed FRANTZ (Bib 32 -> slot #28, Para 3)
        self.assertEqual(by_pair_no[2]["challenger"]["name"], "COLBY Jason")
        self.assertEqual(by_pair_no[2]["challenger"]["ko_seed"], 27)
        self.assertEqual(by_pair_no[2]["favorite"]["ko_seed"], 24)
        self.assertEqual(by_pair_no[3]["challenger"]["name"], "FRANTZ Tate")
        self.assertEqual(by_pair_no[3]["challenger"]["ko_seed"], 28)
        self.assertEqual(by_pair_no[3]["favorite"]["ko_seed"], 23)

        # 5) #35 ex aequo: WĄSEK (Bib 31 -> slot #35, Para 10) przed ZOGRAFSKI (Bib 35 -> slot #36, Para 11)
        self.assertEqual(by_pair_no[10]["challenger"]["name"], "WĄSEK Paweł")
        self.assertEqual(by_pair_no[10]["challenger"]["ko_seed"], 35)
        self.assertEqual(by_pair_no[10]["favorite"]["ko_seed"], 16)
        self.assertEqual(by_pair_no[11]["challenger"]["name"], "ZOGRAFSKI Vladimir")
        self.assertEqual(by_pair_no[11]["challenger"]["ko_seed"], 36)
        self.assertEqual(by_pair_no[11]["favorite"]["ko_seed"], 15)

    def test_select_startlist_doc_ignores_qualification_and_round2(self):
        comp_docs = [
            {
                "_id": "comp_1",
                "documents": [
                    {"type": "Start List Qualification", "url": "https://medias1.fis-ski.com/pdf/2027/JP/3123/2027JP3123SLQ.pdf"},
                    {"type": "Start List 2nd Round", "url": "https://medias1.fis-ski.com/pdf/2027/JP/3123/2027JP3123SLR2.pdf"},
                    {"type": "Start List 1st Round", "url": "https://medias1.fis-ski.com/pdf/2027/JP/3123/2027JP3123SLR1.pdf"},
                ],
            }
        ]
        selected = _select_tcs_ko_startlist_doc(comp_docs)
        self.assertIsNotNone(selected)
        doc, url, _sess = selected
        self.assertEqual(doc["type"], "Start List 1st Round")
        self.assertTrue(url.endswith("2027JP3123SLR1.pdf"))

    def test_official_startlist_pdf_parsing_and_resolution(self):
        rows = _build_oberstdorf_50_qua_rows()
        classified = _build_tcs_ko_classified(rows)
        qua_pairs = _pair_tcs_ko_from_qua(classified)
        pdf_bytes = _make_ko_startlist_pdf_bytes(qua_pairs)

        ordered = extract_ko_startlist_order_from_pdf(pdf_bytes, classified)
        self.assertEqual(len(ordered), 50)
        self.assertEqual(ordered[0]["ko_seed"] if "ko_seed" in ordered[0] else ordered[0]["name"], qua_pairs[0]["challenger"]["name"])
        self.assertEqual(ordered[-1]["name"], qua_pairs[-1]["favorite"]["name"])

        class _FakeResp:
            status_code = 200
            content = pdf_bytes

        comp_sess = {
            "_id": "comp_oberstdorf",
            "event_id": "59001",
            "session_type": "COMPETITION",
            "documents": [
                {
                    "type": "Start List 1st Round",
                    "filename_and_size": "Start List 1st Round",
                    "url": "https://medias1.fis-ski.com/pdf/2027/JP/3123/2027JP3123SLR1.pdf",
                }
            ],
        }
        fake_sessions = _FakeCollection([comp_sess])
        fake_db = {"sessions": fake_sessions}
        qua_doc = {"_id": "qua_oberstdorf", "event_id": "59001", "event_place": "Oberstdorf", "date": "2026-12-28"}

        with patch("app.controller.stats_controller.safe_get", return_value=_FakeResp()):
            resolved_pairs, resolved_url = asyncio.run(
                _try_resolve_pairs_from_official_startlist(fake_db, qua_doc, classified)
            )

        self.assertIsNotNone(resolved_pairs)
        self.assertEqual(len(resolved_pairs), 25)
        self.assertEqual(resolved_url, "https://medias1.fis-ski.com/pdf/2027/JP/3123/2027JP3123SLR1.pdf")
        self.assertEqual(resolved_pairs[15]["favorite"]["name"], "SUNDAL Kristoffer Eriksen")
        self.assertEqual(resolved_pairs[14]["favorite"]["name"], "DESCHWANDEN Gregor")
        self.assertEqual(len(fake_sessions.updated), 1)

    def test_invalid_non_ko_order_pdf_is_rejected(self):
        rows = _build_oberstdorf_50_qua_rows()
        classified = _build_tcs_ko_classified(rows)
        qua_pairs = _pair_tcs_ko_from_qua(classified)
        bad_pdf_bytes = _make_ko_startlist_pdf_bytes(qua_pairs, reverse_order=True)
        ordered = extract_ko_startlist_order_from_pdf(bad_pdf_bytes, classified)
        self.assertEqual(ordered, [])


if __name__ == "__main__":
    unittest.main()
