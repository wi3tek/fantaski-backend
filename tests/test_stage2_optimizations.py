import asyncio
import datetime
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
from starlette.requests import Request

from app.controller.admin_controller import (
    get_pending_session_reviews,
    get_season_missing_sessions,
)
from app.controller.prediction_controller import (
    PredictionRequest,
    get_available_athletes,
    get_model_info,
    predict_competition,
    resolve_historical_startlist_codes,
)
from app.controller.stats_controller import get_stats_form_data
from app.infrastructure.cache import clear_cache, get_cached_value
from app.services.prediction.feature_extractor import SkiFeatureExtractor
from app.services.prediction.ml_storage import (
    ensure_ml_reports_loaded,
    ensure_nn_artifacts_loaded,
    reset_ml_load_cache,
    save_json_artifact_to_db,
    save_nn_artifacts_to_db,
)
from app.services.prediction.neural_network import (
    INPUT_FEATURES_DIM,
    NumpySkiJumpingNN,
    PredictionModelManager,
)


class _RecordingCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, spec, *args, **kwargs):
        if isinstance(spec, list):
            for field, direction in reversed(spec):
                rev = direction == -1
                self._docs.sort(key=lambda d: str(d.get(field) or ""), reverse=rev)
        elif isinstance(spec, str):
            direction = args[0] if args else 1
            self._docs.sort(key=lambda d: str(d.get(spec) or ""), reverse=(direction == -1))
        return self

    def limit(self, n):
        self._docs = self._docs[:n]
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


class _RecordingCollection:
    def __init__(self, docs=None, distinct_values=None):
        self.docs = list(docs or [])
        self.distinct_values = distinct_values
        self.find_calls = []
        self.find_one_calls = []
        self.aggregate_calls = []
        self.distinct_calls = []

    def find(self, query=None, projection=None, sort=None):
        self.find_calls.append({"query": query, "projection": projection, "sort": sort})
        # Minimal matching for _id $in and status
        matched = []
        for d in self.docs:
            if query and "_id" in query and isinstance(query["_id"], dict) and "$in" in query["_id"]:
                if d.get("_id") not in query["_id"]["$in"]:
                    continue
            if query and "status" in query and d.get("status") != query["status"]:
                continue
            matched.append(dict(d))
        return _RecordingCursor(matched)

    async def find_one(self, query=None, projection=None, sort=None):
        self.find_one_calls.append({"query": query, "projection": projection, "sort": sort})
        for d in self.docs:
            if query and "_id" in query and d.get("_id") != query["_id"]:
                continue
            return dict(d)
        return None

    async def replace_one(self, query, doc, upsert=False):
        doc_id = query.get("_id")
        for i, existing in enumerate(self.docs):
            if existing.get("_id") == doc_id:
                self.docs[i] = dict(doc)
                return SimpleNamespace(acknowledged=True)
        if upsert:
            self.docs.append(dict(doc))
        return SimpleNamespace(acknowledged=True)

    def aggregate(self, pipeline):
        self.aggregate_calls.append(pipeline)
        return _RecordingCursor([])

    async def distinct(self, field, filter=None):
        self.distinct_calls.append(field)
        if self.distinct_values is not None:
            return list(self.distinct_values)
        return list({d.get(field) for d in self.docs if d.get(field) is not None})


class _FakeDb(dict):
    pass


def _make_request(db, dicts=None, method="GET"):
    return Request({
        "type": "http",
        "method": method,
        "path": "/",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "app": SimpleNamespace(
            database=db,
            state=SimpleNamespace(dicts=dicts or {}),
        ),
    })


def _make_sample_weights():
    rng = np.random.default_rng(123)
    return {
        "backbone.0.weight": rng.normal(scale=0.1, size=(64, INPUT_FEATURES_DIM)).astype(np.float32),
        "backbone.0.bias": np.zeros(64, dtype=np.float32),
        "backbone.1.weight": np.ones(64, dtype=np.float32),
        "backbone.1.bias": np.zeros(64, dtype=np.float32),
        "backbone.4.weight": rng.normal(scale=0.1, size=(32, 64)).astype(np.float32),
        "backbone.4.bias": np.zeros(32, dtype=np.float32),
        "backbone.5.weight": np.ones(32, dtype=np.float32),
        "backbone.5.bias": np.zeros(32, dtype=np.float32),
        "head.weight": rng.normal(scale=0.1, size=(2, 32)).astype(np.float32),
        "head.bias": np.zeros(2, dtype=np.float32),
    }


class Stage2OptimizationTests(unittest.TestCase):
    def setUp(self):
        clear_cache()
        reset_ml_load_cache()

    def tearDown(self):
        clear_cache()
        reset_ml_load_cache()

    def test_run_index_sync_on_startup_flag_defaults_false_in_production(self):
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env_prod = dict(os.environ)
        env_prod["APP_ENV"] = "production"
        env_prod["ENVIRONMENT"] = "production"
        proc_prod = subprocess.run(
            [
                sys.executable,
                "-c",
                "from app.config import settings; assert settings.RUN_INDEX_SYNC_ON_STARTUP is False, settings.RUN_INDEX_SYNC_ON_STARTUP",
            ],
            cwd=backend_dir,
            env=env_prod,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_prod.returncode, 0, msg=f"stderr={proc_prod.stderr}")

        env_dev = dict(os.environ)
        env_dev["APP_ENV"] = "development"
        env_dev["ENVIRONMENT"] = "development"
        proc_dev = subprocess.run(
            [
                sys.executable,
                "-c",
                "from app.config import settings; assert settings.RUN_INDEX_SYNC_ON_STARTUP is True, settings.RUN_INDEX_SYNC_ON_STARTUP",
            ],
            cwd=backend_dir,
            env=env_dev,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_dev.returncode, 0, msg=f"stderr={proc_dev.stderr}")

    def test_lifespan_skips_hills_aggregation_ml_load_and_optional_index_sync(self):
        import app.main as main_mod

        sessions_col = _RecordingCollection([])
        ml_col = _RecordingCollection([])
        fake_db = _FakeDb({
            "sessions": sessions_col,
            "ml_artifacts": ml_col,
            "prediction_hyperparams": _RecordingCollection([]),
        })

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __getitem__(self, name):
                return fake_db

            def close(self):
                pass

        async def _run_lifespan(run_indexes: bool):
            test_app = SimpleNamespace(state=SimpleNamespace())
            with patch.object(main_mod, "AsyncIOMotorClient", _FakeClient), \
                 patch.object(main_mod.settings, "ENVIRONMENT", "test"), \
                 patch.object(main_mod.settings, "RUN_INDEX_SYNC_ON_STARTUP", run_indexes), \
                 patch.object(main_mod.settings, "ENABLE_IN_PROCESS_SCHEDULER", False), \
                 patch("app.scripts.setup_indexes.ensure_all_indexes", new=AsyncMock()) as mock_indexes:
                async with main_mod.lifespan(test_app):
                    self.assertNotIn("hills", test_app.state.dicts)
                return mock_indexes

        mock_idx_false = asyncio.run(_run_lifespan(False))
        self.assertEqual(mock_idx_false.await_count, 0)
        self.assertEqual(sessions_col.aggregate_calls, [])
        self.assertEqual(ml_col.find_one_calls, [])

        mock_idx_true = asyncio.run(_run_lifespan(True))
        self.assertEqual(mock_idx_true.await_count, 1)
        self.assertEqual(sessions_col.aggregate_calls, [])
        self.assertEqual(ml_col.find_one_calls, [])

    def test_stats_form_data_lazy_hills_and_long_cache(self):
        hills_col = _RecordingCollection(distinct_values=["Zakopane", "Wisla", "Zakopane", " "])
        sessions_col = _RecordingCollection(distinct_values=["Planica"])
        db = _FakeDb({"hills": hills_col, "sessions": sessions_col})
        dicts = {
            "hill_type": {"LARGE": {"pl": "Duża"}},
            "categories": {"WC": {"pl": "PŚ"}},
            "sessions": {"COMPETITION": {"pl": "Konkurs"}},
        }
        req = _make_request(db, dicts=dicts)

        res1 = asyncio.run(get_stats_form_data(req))
        self.assertEqual(res1["places"], ["Wisla", "Zakopane"])
        self.assertEqual(hills_col.distinct_calls, ["place"])
        self.assertEqual(sessions_col.distinct_calls, [])
        self.assertIsNotNone(get_cached_value("long", "stats_form_data"))

        # Drugi strzał z cache 'long' bez zapytań do DB
        res2 = asyncio.run(get_stats_form_data(req))
        self.assertEqual(res2, res1)
        self.assertEqual(len(hills_col.distinct_calls), 1)

        # Fallback do sessions.distinct("event_place"), gdy kolekcja hills jest pusta
        clear_cache("long")
        empty_hills_col = _RecordingCollection(distinct_values=[])
        db_fb = _FakeDb({"hills": empty_hills_col, "sessions": sessions_col})
        res3 = asyncio.run(get_stats_form_data(_make_request(db_fb, dicts=dicts)))
        self.assertEqual(res3["places"], ["Planica"])
        self.assertEqual(sessions_col.distinct_calls, ["event_place"])

    def test_lazy_ml_loading_is_single_flight_with_asyncio_lock(self):
        pm = PredictionModelManager()
        pm.model = NumpySkiJumpingNN(_make_sample_weights())
        pm.feature_extractor = SkiFeatureExtractor()
        pm.feature_extractor.wc_athletes_fis.add("101")
        pm.metadata = {"trained_at": "2026-12-30T09:00:00", "input_dim": INPUT_FEATURES_DIM}
        pm.is_trained = True

        ml_col = _RecordingCollection()
        db = _FakeDb({"ml_artifacts": ml_col})
        asyncio.run(save_nn_artifacts_to_db(db, pm))
        asyncio.run(save_json_artifact_to_db(db, "backtest_results", {"overall": {"spearman_corr": 0.8}}))
        asyncio.run(save_json_artifact_to_db(db, "autotune_results", {"best_score": 12.3}))
        reset_ml_load_cache()
        ml_col.find_one_calls.clear()

        fresh_pm = PredictionModelManager()
        fresh_pm.model = None
        fresh_pm.is_trained = False
        fresh_pm.feature_extractor = SkiFeatureExtractor()

        async def _concurrent_loads():
            with patch("app.services.prediction.ml_storage.get_prediction_manager", return_value=fresh_pm):
                results = await asyncio.gather(*[ensure_nn_artifacts_loaded(db) for _ in range(8)])
                self.assertTrue(all(results))
                # Kolejne wywołanie też trafia w fast-path bez ponownego odczytu
                self.assertTrue(await ensure_nn_artifacts_loaded(db))

        asyncio.run(_concurrent_loads())
        self.assertTrue(fresh_pm.is_trained)
        self.assertIn("101", fresh_pm.feature_extractor.wc_athletes_fis)
        # Tylko 2 zapytania find_one (nn_weights + feature_extractor_state) mimo 8 równoległych wywołań!
        self.assertEqual(len(ml_col.find_one_calls), 2)

        # Sprawdź też leniwe doczytywanie raportów
        ml_col.find_one_calls.clear()
        fresh_bt = SimpleNamespace(results=None, _load_cached=lambda: None)
        fresh_tuner = SimpleNamespace(results=None, _load_cached=lambda: None)
        with patch("app.services.prediction.backtester.get_walk_forward_backtester", return_value=fresh_bt), \
             patch("app.services.prediction.auto_tuner.get_auto_tuner_manager", return_value=fresh_tuner):
            asyncio.run(ensure_ml_reports_loaded(db))
            asyncio.run(ensure_ml_reports_loaded(db))
        self.assertEqual(fresh_bt.results, {"overall": {"spearman_corr": 0.8}})
        self.assertEqual(fresh_tuner.results, {"best_score": 12.3})
        self.assertEqual(len(ml_col.find_one_calls), 2)

    def test_available_athletes_cache_invalidation_and_projections(self):
        sessions_col = _RecordingCollection([
            {
                "_id": "comp1",
                "date": "2026-12-29",
                "session_type": "COMPETITION",
                "results_data": {"results": [{"fis_code": 101, "rank": 5}]},
            }
        ])
        athletes_col = _RecordingCollection([
            {"fis_code": 101, "full_name": "Kraft Stefan", "country_code": "AUT", "price": 3.2, "status": "Active"},
            {"fis_code": 102, "full_name": "Zyla Piotr", "country_code": "POL", "price": 1.8, "status": "Active"},
        ])
        db = _FakeDb({"sessions": sessions_col, "athletes": athletes_col})
        req = _make_request(db)

        fake_pm = SimpleNamespace(
            is_trained=True,
            feature_extractor=SimpleNamespace(wc_athletes_fis={"101"}),
        )

        with patch("app.controller.prediction_controller.ensure_nn_artifacts_loaded", new=AsyncMock(return_value=True)), \
             patch("app.controller.prediction_controller.get_prediction_manager", return_value=fake_pm):
            res1 = asyncio.run(get_available_athletes(req, competition_type="WC"))
            self.assertEqual(len(res1), 2)
            self.assertTrue(res1[0]["scored_current_season"])
            self.assertTrue(res1[0]["has_wc"])
            self.assertEqual(len(sessions_col.find_calls), 2)
            self.assertEqual(sessions_col.find_calls[0]["projection"], {"_id": 0, "date": 1})
            self.assertEqual(
                sessions_col.find_calls[1]["projection"],
                {"_id": 0, "results_data.results.rank": 1, "results_data.results.fis_code": 1},
            )
            self.assertEqual(
                athletes_col.find_calls[0]["projection"],
                {"_id": 0, "fis_code": 1, "full_name": 1, "country_code": 1, "price": 1},
            )

            # Drugie wywołanie leci z cache 'medium'
            res2 = asyncio.run(get_available_athletes(req, competition_type="WC"))
            self.assertEqual(res2, res1)
            self.assertEqual(len(sessions_col.find_calls), 2)
            self.assertEqual(len(athletes_col.find_calls), 1)

            # clear_cache unieważnia cache
            clear_cache("medium")
            asyncio.run(get_available_athletes(req, competition_type="WC"))
            self.assertEqual(len(sessions_col.find_calls), 4)
            self.assertEqual(len(athletes_col.find_calls), 2)

    def test_mongodb_projections_in_admin_and_prediction_endpoints(self):
        # 1. admin_controller: /seasons-summary/{season}/missing
        sessions_missing_col = _RecordingCollection([
            {
                "_id": "s_miss",
                "season": "2027",
                "event_place": "Wisla",
                "date": "2026-12-06",
                "results_data": {"results": []},
            }
        ])
        missing_res = asyncio.run(get_season_missing_sessions(_make_request(_FakeDb({"sessions": sessions_missing_col})), "2027"))
        self.assertEqual(missing_res["missing_count"], 1)
        proj_missing = sessions_missing_col.find_calls[0]["projection"]
        self.assertIsInstance(proj_missing, dict)
        self.assertEqual(proj_missing.get("results_data.results"), {"$slice": 1})
        self.assertNotIn("weather", proj_missing)

        # 2. admin_controller: /reviews/sessions (projekcja bez weather + batch $in)
        reviews_col = _RecordingCollection([
            {"_id": "r1", "date": "2026-12-29", "title": "Review 1"},
            {"_id": "r2", "date": "2026-12-28", "title": "Review 2"},
        ])
        orig_sessions_col = _RecordingCollection([
            {"_id": "r1", "title": "Orig 1"},
        ])
        rev_res = asyncio.run(get_pending_session_reviews(_make_request(_FakeDb({
            "sessions_review": reviews_col,
            "sessions": orig_sessions_col,
        }))))
        self.assertEqual(len(rev_res), 2)
        self.assertEqual(reviews_col.find_calls[0]["projection"], {"weather": 0})
        self.assertEqual(len(orig_sessions_col.find_one_calls), 0)
        self.assertEqual(len(orig_sessions_col.find_calls), 1)
        self.assertEqual(orig_sessions_col.find_calls[0]["projection"], {"weather": 0})

        # 3. prediction_controller: resolve_historical_startlist_codes (mode="weekend")
        anchor_col = _RecordingCollection([
            {
                "_id": "comp_anchor",
                "event_id": "ev1",
                "event_place": "Oberstdorf",
                "date": "2026-12-29",
                "category_code": "WC",
                "results_data": {"results": [{"fis_code": 101, "status": "Classified"}]},
            }
        ])
        codes, _ = asyncio.run(resolve_historical_startlist_codes(_FakeDb({"sessions": anchor_col}), "comp_anchor", "weekend"))
        self.assertEqual(codes, ["101"])
        anchor_proj = anchor_col.find_one_calls[0]["projection"]
        self.assertIsInstance(anchor_proj, dict)
        self.assertNotIn("results_data.results.fis_code", anchor_proj)
        self.assertNotIn("results_data", anchor_proj)

        # 4. prediction_controller: predict_competition (weekend_query projection)
        wk_sessions_col = _RecordingCollection([])
        ath_col = _RecordingCollection([
            {"fis_code": 101, "full_name": "Kraft", "country_code": "AUT", "price": 3.0, "status": "Active"}
        ])
        pred_db = _FakeDb({"sessions": wk_sessions_col, "athletes": ath_col})
        fake_pm = SimpleNamespace(
            is_trained=True,
            metadata={"trained_at": "2026-12-30"},
            predict=lambda **kwargs: [{"fis_code": 101, "predicted_rank": 1, "predicted_points": 250.0}],
        )
        payload = PredictionRequest(
            hill_place="Oberstdorf",
            hill_size=137.0,
            hill_type="LARGE",
            date="2026-12-30",
            time="16:30",
            weather={"headwind_component": 0.1, "wind_speed": 1.0, "wind_gusts": 2.0},
            use_official_start_list=False,
        )
        with patch("app.controller.prediction_controller.ensure_nn_artifacts_loaded", new=AsyncMock(return_value=True)), \
             patch("app.controller.prediction_controller.get_prediction_manager", return_value=fake_pm):
            pred_res = asyncio.run(predict_competition(_make_request(pred_db, method="POST"), payload))
        self.assertEqual(pred_res["total_athletes"], 1)
        wk_proj = wk_sessions_col.find_calls[0]["projection"]
        self.assertIsInstance(wk_proj, dict)
        self.assertNotIn("weather", wk_proj)
        self.assertNotIn("documents", wk_proj)
        self.assertIn("results_data.results.fis_code", wk_proj)

    def test_model_info_triggers_lazy_nn_load(self):
        db = _FakeDb()
        fake_pm = SimpleNamespace(
            is_trained=True,
            model=object(),
            metadata={"trained_at": "2026-12-30"},
            get_training_status=lambda: {"is_training": False},
            feature_extractor=SimpleNamespace(athlete_history={"101": []}, wc_athletes_fis={"101"}),
        )
        with patch("app.controller.prediction_controller.ensure_nn_artifacts_loaded", new=AsyncMock(return_value=True)) as mock_load, \
             patch("app.controller.prediction_controller.get_prediction_manager", return_value=fake_pm), \
             patch("app.controller.prediction_controller.get_model_retrain_state", new=AsyncMock(return_value={"needs_retrain": False})):
            info = asyncio.run(get_model_info(_make_request(db)))
        self.assertEqual(mock_load.await_count, 1)
        self.assertTrue(info["is_trained"])
        self.assertEqual(info["wc_athletes_count"], 1)


if __name__ == "__main__":
    unittest.main()
