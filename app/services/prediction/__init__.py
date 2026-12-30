from app.services.prediction.feature_extractor import SkiFeatureExtractor
from app.services.prediction.neural_network import (
    NumpySkiJumpingNN,
    PredictionModelManager,
    get_prediction_manager,
)

__all__ = [
    "SkiFeatureExtractor",
    "NumpySkiJumpingNN",
    "SkiJumpingNN",
    "PredictionModelManager",
    "get_prediction_manager",
]


def __getattr__(name: str):
    if name == "SkiJumpingNN":
        from app.services.prediction import neural_network
        return neural_network.SkiJumpingNN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
