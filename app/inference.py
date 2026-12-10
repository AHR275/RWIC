"""Model loading and inference boundary."""

from pathlib import Path
from typing import Protocol

from PIL import Image

CLASSES = ("plastic", "paper", "metal", "glass")


class Predictor(Protocol):
    def predict(self, image: Image.Image) -> dict[str, float]:
        """Return a score for each supported class."""


class ModelUnavailable(RuntimeError):
    """Raised when no trained model artifact is available."""


class UnavailablePredictor:
    """Placeholder until the training pipeline produces a model artifact."""

    def predict(self, image: Image.Image) -> dict[str, float]:
        del image
        raise ModelUnavailable("No trained model is installed yet. See the training instructions.")

    @property
    def is_loaded(self) -> bool:
        return False


def load_predictor(model_path: Path | None = None) -> Predictor:
    """Load a trained model when available; otherwise expose an explicit unavailable state."""
    del model_path
    return UnavailablePredictor()
