import asyncio
import datetime
import gzip
import io
import json
import logging
import weakref
from typing import Any, Dict, Optional, Set, Tuple

from bson import Binary

from app.services.prediction.neural_network import (
    BACKTEST_PATH,
    FEATURE_EXTRACTOR_PATH,
    INPUT_FEATURES_DIM,
    META_PATH,
    MODEL_PATH,
    WEIGHTS_JSON_PATH,
    NumpySkiJumpingNN,
    get_prediction_manager,
    is_torch_available,
    load_state_dict_from_pt_bytes,
)

logger = logging.getLogger(__name__)

ML_ARTIFACTS_COLLECTION = "ml_artifacts"

_ml_load_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()
_nn_loaded_keys: Set[Tuple[int, int]] = set()
_reports_loaded_keys: Set[Tuple[int, int, int]] = set()


def _get_ml_load_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _ml_load_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _ml_load_locks[loop] = lock
    return lock


def reset_ml_load_cache() -> None:
    """Czyści znaczniki leniwego ładowania artefaktów ML (przydatne w testach i po retrainie)."""
    _nn_loaded_keys.clear()
    _reports_loaded_keys.clear()


def _extract_weights_json(model: Any) -> Dict[str, Any]:
    if isinstance(model, NumpySkiJumpingNN):
        return model.to_weights_dict()
    if hasattr(model, "state_dict"):
        return NumpySkiJumpingNN.from_torch_state_dict(model.state_dict()).to_weights_dict()
    raise TypeError(f"Nieobsługiwany typ modelu przy eksportowaniu wag JSON: {type(model)!r}")


def _serialize_nn_state_bytes(model: Any) -> Optional[bytes]:
    if not is_torch_available():
        return None
    import torch

    buf = io.BytesIO()
    if isinstance(model, NumpySkiJumpingNN):
        tensor_state = {k: torch.from_numpy(v) for k, v in model.weights.items()}
        torch.save(tensor_state, buf)
    else:
        torch.save(model.state_dict(), buf)
    return buf.getvalue()


def _serialize_nn_artifacts(model: Any, feature_extractor_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bytes], bytes]:
    weights_json = _extract_weights_json(model)
    weights_bytes = _serialize_nn_state_bytes(model)
    fe_gz = _compress_json_dict(feature_extractor_dict)
    return weights_json, weights_bytes, fe_gz


def _compress_json_dict(data: Dict[str, Any]) -> bytes:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw, compresslevel=6)


def _decompress_json_dict(blob: bytes) -> Dict[str, Any]:
    raw = gzip.decompress(blob)
    return json.loads(raw.decode("utf-8"))


async def save_nn_artifacts_to_db(db, manager=None) -> bool:
    """Zapisuje wagi sieci neuronowej (JSON + opcjonalnie .pt), metadane i stan ekstraktora cech (gzip) do MongoDB."""
    if db is None:
        return False
    pm = manager or get_prediction_manager()
    if not pm.is_trained or pm.model is None:
        return False

    try:
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        weights_json, weights_bytes, fe_gz = await asyncio.to_thread(
            lambda: _serialize_nn_artifacts(pm.model, pm.feature_extractor.to_dict())
        )

        doc: Dict[str, Any] = {
            "_id": "nn_weights",
            "updated_at": now_iso,
            "input_dim": INPUT_FEATURES_DIM,
            "meta": pm.metadata or {},
            "weights_json": weights_json,
        }
        if weights_bytes is not None:
            doc["weights"] = Binary(weights_bytes)

        await db[ML_ARTIFACTS_COLLECTION].replace_one(
            {"_id": "nn_weights"},
            doc,
            upsert=True,
        )

        # Dokument BSON ma limit 16 MB; po gzip ~3.8 MB mieści się z dużym zapasem.
        if len(fe_gz) < 14 * 1024 * 1024:
            await db[ML_ARTIFACTS_COLLECTION].replace_one(
                {"_id": "feature_extractor_state"},
                {
                    "_id": "feature_extractor_state",
                    "updated_at": now_iso,
                    "encoding": "gzip_json",
                    "size_bytes": len(fe_gz),
                    "data": Binary(fe_gz),
                },
                upsert=True,
            )
        else:
            logger.warning(
                "Stan feature_extractor po kompresji przekracza 14 MB (%d B) — pominięto zapis w 1 dokumencie MongoDB.",
                len(fe_gz),
            )

        logger.info("Zapisano artefakty modelu SkiJumpingNN do MongoDB (%d KB fe_gz).", len(fe_gz) // 1024)
        _nn_loaded_keys.add((id(db), id(pm)))
        return True
    except Exception as exc:
        logger.warning("Nie udało się zapisać artefaktów NN do MongoDB: %s", exc)
        return False


async def save_json_artifact_to_db(db, artifact_id: str, payload: Optional[Dict[str, Any]]) -> bool:
    """Zapisuje raport JSON (np. backtest_results, autotune_results) do kolekcji ml_artifacts w MongoDB."""
    if db is None or not payload:
        return False
    try:
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        await db[ML_ARTIFACTS_COLLECTION].replace_one(
            {"_id": artifact_id},
            {
                "_id": artifact_id,
                "updated_at": now_iso,
                "payload": payload,
            },
            upsert=True,
        )
        return True
    except Exception as exc:
        logger.warning("Nie udało się zapisać artefaktu %s do MongoDB: %s", artifact_id, exc)
        return False


def _restore_numpy_model_from_doc(nn_doc: Dict[str, Any]) -> NumpySkiJumpingNN:
    if isinstance(nn_doc.get("weights_json"), dict):
        return NumpySkiJumpingNN.from_weights_dict(nn_doc["weights_json"])

    raw_weights = nn_doc.get("weights")
    if isinstance(raw_weights, (bytes, bytearray)):
        pt_bytes = bytes(raw_weights)
        try:
            return NumpySkiJumpingNN(load_state_dict_from_pt_bytes(pt_bytes))
        except Exception:
            if is_torch_available():
                import torch

                state = torch.load(io.BytesIO(pt_bytes), map_location=torch.device("cpu"), weights_only=True)
                return NumpySkiJumpingNN.from_torch_state_dict(state)
            raise

    raise ValueError("Dokument nn_weights w MongoDB nie zawiera ani weights_json ani weights.")


async def _load_nn_artifacts_from_db(db) -> bool:
    """Ładuje model NN (NumPy) i stan ekstraktora cech z MongoDB (z opcjonalnym backfillem z dysku)."""
    if db is None:
        return False
    if isinstance(db, dict) and ML_ARTIFACTS_COLLECTION not in db:
        return get_prediction_manager().is_trained

    pm = get_prediction_manager()
    try:
        nn_doc = await db[ML_ARTIFACTS_COLLECTION].find_one({"_id": "nn_weights"})
        fe_doc = await db[ML_ARTIFACTS_COLLECTION].find_one({"_id": "feature_extractor_state"})

        has_nn_payload = bool(
            nn_doc
            and (
                isinstance(nn_doc.get("weights_json"), dict)
                or isinstance(nn_doc.get("weights"), (bytes, bytearray))
            )
        )
        if has_nn_payload:
            meta = nn_doc.get("meta") or {}
            saved_dim = meta.get("input_dim") or meta.get("input_features") or nn_doc.get("input_dim")
            if saved_dim == INPUT_FEATURES_DIM:
                def _restore():
                    model = _restore_numpy_model_from_doc(nn_doc)
                    model.eval()
                    fe_dict = None
                    if fe_doc and isinstance(fe_doc.get("data"), (bytes, bytearray)):
                        fe_dict = _decompress_json_dict(bytes(fe_doc["data"]))
                    return model, fe_dict

                model, fe_dict = await asyncio.to_thread(_restore)
                pm.model = model
                pm.metadata = meta
                if fe_dict:
                    pm.feature_extractor.from_dict(fe_dict)
                pm.is_trained = True
                logger.info("Załadowano model SkiJumpingNN (NumPy) z MongoDB (wytrenowany: %s).", meta.get("trained_at"))
            else:
                logger.info("Model w MongoDB ma inną liczbę cech (%s vs %s).", saved_dim, INPUT_FEATURES_DIM)
        else:
            # Backfill z lokalnych plików jeśli istnieją na dysku (np. po pierwszym deployu)
            if (WEIGHTS_JSON_PATH.exists() or MODEL_PATH.exists()) and META_PATH.exists() and FEATURE_EXTRACTOR_PATH.exists():
                loaded = await asyncio.to_thread(pm.load_model)
                if loaded:
                    await save_nn_artifacts_to_db(db, pm)
        _nn_loaded_keys.add((id(db), id(pm)))
        return pm.is_trained
    except Exception as exc:
        logger.warning("Błąd ładowania modelu NN z MongoDB: %s", exc)
        return pm.is_trained


async def _load_ml_reports_from_db(db) -> None:
    """Ładuje raporty backtestu i auto-tunera z MongoDB (z opcjonalnym backfillem z dysku)."""
    if db is None:
        return
    if isinstance(db, dict) and ML_ARTIFACTS_COLLECTION not in db:
        return

    try:
        from app.services.prediction.backtester import get_walk_forward_backtester
        from app.services.prediction.auto_tuner import AUTOTUNE_PATH, get_auto_tuner_manager

        bt = get_walk_forward_backtester()
        bt_doc = await db[ML_ARTIFACTS_COLLECTION].find_one({"_id": "backtest_results"})
        if bt_doc and isinstance(bt_doc.get("payload"), dict):
            bt.results = bt_doc["payload"]
        elif bt.results is None and BACKTEST_PATH.exists():
            await asyncio.to_thread(bt._load_cached)
            if bt.results:
                await save_json_artifact_to_db(db, "backtest_results", bt.results)
        elif bt.results:
            await save_json_artifact_to_db(db, "backtest_results", bt.results)

        tuner = get_auto_tuner_manager()
        at_doc = await db[ML_ARTIFACTS_COLLECTION].find_one({"_id": "autotune_results"})
        if at_doc and isinstance(at_doc.get("payload"), dict):
            tuner.results = at_doc["payload"]
        elif tuner.results is None and AUTOTUNE_PATH.exists():
            await asyncio.to_thread(tuner._load_cached)
            if tuner.results:
                await save_json_artifact_to_db(db, "autotune_results", tuner.results)
        elif tuner.results:
            await save_json_artifact_to_db(db, "autotune_results", tuner.results)

        _reports_loaded_keys.add((id(db), id(bt), id(tuner)))
    except Exception as exc:
        logger.warning("Błąd ładowania raportów backtest/autotuner z MongoDB: %s", exc)


async def ensure_nn_artifacts_loaded(db) -> bool:
    """
    Leniwie ładuje artefakty NN z MongoDB przy pierwszym wywołaniu endpointu predykcji,
    chronione lockiem asyncio.Lock przed równoczesnym wielokrotnym pobieraniem.
    """
    pm = get_prediction_manager()
    if db is None:
        return pm.is_trained

    key = (id(db), id(pm))
    if key in _nn_loaded_keys:
        return pm.is_trained

    lock = _get_ml_load_lock()
    async with lock:
        pm = get_prediction_manager()
        key = (id(db), id(pm))
        if key in _nn_loaded_keys:
            return pm.is_trained
        return await _load_nn_artifacts_from_db(db)


async def ensure_ml_reports_loaded(db) -> None:
    """
    Leniwie ładuje raporty backtest/auto-tuner z MongoDB przy pierwszym wywołaniu endpointu statusu,
    chronione lockiem asyncio.Lock.
    """
    if db is None:
        return

    from app.services.prediction.backtester import get_walk_forward_backtester
    from app.services.prediction.auto_tuner import get_auto_tuner_manager

    bt = get_walk_forward_backtester()
    tuner = get_auto_tuner_manager()
    key = (id(db), id(bt), id(tuner))
    if key in _reports_loaded_keys:
        return

    lock = _get_ml_load_lock()
    async with lock:
        bt = get_walk_forward_backtester()
        tuner = get_auto_tuner_manager()
        key = (id(db), id(bt), id(tuner))
        if key in _reports_loaded_keys:
            return
        await _load_ml_reports_from_db(db)


async def ensure_ml_artifacts_loaded(db, include_reports: bool = False) -> bool:
    """Jednolity punkt leniwego ładowania artefaktów ML z MongoDB pod lockiem asyncio.Lock."""
    trained = await ensure_nn_artifacts_loaded(db)
    if include_reports:
        await ensure_ml_reports_loaded(db)
    return trained


async def load_ml_artifacts_from_db(db) -> None:
    """
    Ładuje model NN (w czystym NumPy), stan ekstraktora cech, backtest i raport auto-tunera z MongoDB.
    Jeśli w MongoDB nie ma jeszcze artefaktów, a istnieją na dysku lokalnym, automatycznie wykonuje jednorazowy backfill.
    """
    if db is None:
        return
    lock = _get_ml_load_lock()
    async with lock:
        await _load_nn_artifacts_from_db(db)
        await _load_ml_reports_from_db(db)
