"""Model loading and inference boundary."""

import os
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

CLASSES = ("plastic", "paper", "metal", "glass")


class Predictor(Protocol):
    @property
    def is_loaded(self) -> bool:
        """Whether a trained model is available for inference."""

    def predict(self, image: Image.Image) -> dict[str, float]:
        """Return a score for each supported class."""


class ModelUnavailable(RuntimeError):
    """Raised when no trained model artifact is available."""


class UnavailablePredictor:
    """Explicit state used when the model checkpoint is absent."""

    @property
    def is_loaded(self) -> bool:
        return False

    def predict(self, image: Image.Image) -> dict[str, float]:
        del image
        raise ModelUnavailable(
            "No trained model is installed. Set RWIC_MODEL_PATH or train the baseline first."
        )


class MobileNetPredictor:
    """Loaded MobileNetV3 model and matching evaluation preprocessing."""

    def __init__(self, model: Any, transform: Any, device: Any) -> None:
        self.model = model
        self.transform = transform
        self.device = device

    @property
    def is_loaded(self) -> bool:
        return True

    def predict(self, image: Image.Image) -> dict[str, float]:
        import torch

        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0].cpu().tolist()
        return {label: float(score) for label, score in zip(CLASSES, probabilities)}


def _default_model_path() -> Path:
    configured = os.getenv("RWIC_MODEL_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / "models" / "best_model.pt"


def load_predictor(model_path: Path | None = None) -> Predictor:
    """Load a trained checkpoint, or return an explicit unavailable state if it is absent."""
    checkpoint_path = model_path or _default_model_path()
    if not checkpoint_path.is_file():
        return UnavailablePredictor()

    import torch
    from torch import nn
    from torchvision import transforms
    from torchvision.models import mobilenet_v3_small

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid RWIC checkpoint format: {checkpoint_path}")
    if checkpoint.get("architecture") != "mobilenet_v3_small":
        raise ValueError("Checkpoint architecture must be 'mobilenet_v3_small'.")
    if checkpoint.get("classes") != list(CLASSES):
        raise ValueError(f"Checkpoint classes must be in this order: {CLASSES}")

    image_size = int(checkpoint["image_size"])
    normalization = checkpoint["normalization"]
    mean = normalization["mean"]
    std = normalization["std"]
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("Checkpoint normalization metadata must contain three channels.")

    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return MobileNetPredictor(model=model, transform=transform, device=device)
