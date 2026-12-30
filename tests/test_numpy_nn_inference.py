import asyncio
import datetime
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from starlette.requests import Request

from app.controller.prediction_controller import (
    trigger_autotune,
    trigger_backtest,
    trigger_retrain,
)
from app.services.prediction.feature_extractor import SkiFeatureExtractor
from app.services.prediction.ml_storage import (
    load_ml_artifacts_from_db,
    save_nn_artifacts_to_db,
)
from app.services.prediction.neural_network import (
    INPUT_FEATURES_DIM,
    MODEL_PATH,
    NumpySkiJumpingNN,
    PredictionModelManager,
    TorchUnavailableError,
    fit_ski_jumping_nn,
    load_state_dict_from_pt_bytes,
)


class _FakeMlCollection:
    def __init__(self):
        self.docs = {}

    async def find_one(self, query):
        return self.docs.get(query.get("_id"))

    async def replace_one(self, query, doc, upsert=False):
        self.docs[query.get("_id")] = doc
        return SimpleNamespace(acknowledged=True)


class _FakeDb(dict):
    pass


def _make_dummy_request(db):
    return Request({
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "app": SimpleNamespace(database=db),
    })


class NumpyInferenceTests(unittest.TestCase):
    def test_app_main_import_does_not_import_torch(self):
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import app.main; assert 'torch' not in sys.modules, 'torch was imported!'",
            ],
            cwd=backend_dir,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_numpy_forward_matches_pytorch_on_random_and_saved_weights(self):
        import torch
        from app.services.prediction.neural_network import SkiJumpingNN

        # 1. Losowe wagi + różne rozmiary batcha (w tym 1D/single sample oraz wartości ekstremalne)
        torch.manual_seed(7)
        torch_model = SkiJumpingNN(input_dim=INPUT_FEATURES_DIM, dropout=0.12)
        torch_model.eval()
        np_model = NumpySkiJumpingNN.from_torch_state_dict(torch_model.state_dict())

        rng = np.random.default_rng(2026)
        X = rng.normal(loc=0.0, scale=2.5, size=(64, INPUT_FEATURES_DIM)).astype(np.float32)

        with torch.no_grad():
            torch_out = torch_model(torch.tensor(X, dtype=torch.float32)).numpy()
        np_out = np_model(X)

        self.assertEqual(np_out.shape, (64, 2))
        self.assertTrue(np.allclose(torch_out, np_out, atol=1e-5, rtol=1e-5))
        self.assertTrue(np.all((np_out[:, 0] > 0.0) & (np_out[:, 0] < 1.0)))

        # 2. Round-trip JSON + zapisany plik ski_jumping_nn.pt
        json_out = NumpySkiJumpingNN.from_weights_dict(json.loads(json.dumps(np_model.to_weights_dict())))(X)
        self.assertTrue(np.allclose(np_out, json_out, atol=1e-6))

        if MODEL_PATH.exists():
            pt_bytes = MODEL_PATH.read_bytes()
            pt_state_torch = torch.load(MODEL_PATH, map_location=torch.device("cpu"), weights_only=True)
            pt_state_np = load_state_dict_from_pt_bytes(pt_bytes)
            for key, tensor in pt_state_torch.items():
                self.assertIn(key, pt_state_np)
                self.assertTrue(np.allclose(tensor.numpy(), pt_state_np[key], atol=0.0, rtol=0.0))

            saved_torch = SkiJumpingNN(input_dim=INPUT_FEATURES_DIM, dropout=0.12)
            saved_torch.load_state_dict(pt_state_torch)
            saved_torch.eval()
            saved_np = NumpySkiJumpingNN(pt_state_np)
            with torch.no_grad():
                saved_torch_out = saved_torch(torch.tensor(X, dtype=torch.float32)).numpy()
            saved_np_out = saved_np(X)
            self.assertTrue(np.allclose(saved_torch_out, saved_np_out, atol=1e-5, rtol=1e-5))

    def test_inference_and_ml_storage_work_without_torch(self):
        rng = np.random.default_rng(99)
        sample_weights = {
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

        pm = PredictionModelManager()
        pm.model = NumpySkiJumpingNN(sample_weights)
        pm.feature_extractor = SkiFeatureExtractor()
        pm.metadata = {"trained_at": "2026-12-30T09:00:00", "input_dim": INPUT_FEATURES_DIM}
        pm.is_trained = True

        db = _FakeDb({"ml_artifacts": _FakeMlCollection()})

        with patch.dict(sys.modules, {"torch": None}):
            saved = asyncio.run(save_nn_artifacts_to_db(db, pm))
            self.assertTrue(saved)
            self.assertIn("weights_json", db["ml_artifacts"].docs["nn_weights"])
            self.assertNotIn("weights", db["ml_artifacts"].docs["nn_weights"])

            # Symulacja czystego startu API bez torch — ładowanie z MongoDB (weights_json)
            fresh_pm = PredictionModelManager()
            fresh_pm.model = None
            fresh_pm.is_trained = False
            with patch("app.services.prediction.ml_storage.get_prediction_manager", return_value=fresh_pm):
                asyncio.run(load_ml_artifacts_from_db(db))

            self.assertTrue(fresh_pm.is_trained)
            self.assertIsInstance(fresh_pm.model, NumpySkiJumpingNN)

            preds = fresh_pm.predict(
                athletes=[
                    {"fis_code": "101", "full_name": "Test Skier A", "country_code": "POL", "price": 2.0},
                    {"fis_code": "102", "full_name": "Test Skier B", "country_code": "AUT", "price": 1.5},
                ],
                hill_size=137.0,
                hill_type="LARGE",
                place="Oberstdorf",
                weather={"headwind_component": 0.2, "wind_speed": 1.2},
                target_date=datetime.date(2026, 12, 30),
                num_simulations=50,
            )
            self.assertEqual(len(preds), 2)
            self.assertEqual({p["predicted_rank"] for p in preds}, {1, 2})

            # Próba treningu bez torch rzuca TorchUnavailableError (ImportError)
            with self.assertRaises(TorchUnavailableError):
                fit_ski_jumping_nn(
                    np.zeros((60, INPUT_FEATURES_DIM), dtype=np.float32),
                    np.zeros((60, 2), dtype=np.float32),
                    np.ones(60, dtype=np.float32),
                )

    def test_training_endpoints_return_409_when_torch_missing(self):
        db = _FakeDb()
        req = _make_dummy_request(db)
        bg = SimpleNamespace(add_task=lambda *a, **kw: None)
        admin = {"role": "admin", "email": "admin@fantaski.pl"}

        with patch("app.controller.prediction_controller.is_torch_available", return_value=False):
            for endpoint in (trigger_retrain, trigger_backtest, trigger_autotune):
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(endpoint(req, bg, admin))
                self.assertEqual(ctx.exception.status_code, 409)
                self.assertIn("PyTorch", ctx.exception.detail)


if __name__ == "__main__":
    unittest.main()
