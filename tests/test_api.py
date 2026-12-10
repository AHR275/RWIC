from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.inference import CLASSES, UnavailablePredictor
from app.main import app


@pytest.fixture(autouse=True)
def disable_local_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.load_predictor", lambda: UnavailablePredictor())


def test_homepage_serves_frontend() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "What is it made of?" in response.text


def test_health_reports_service_and_model_state() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is False


def test_invalid_image_is_rejected() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
        )
    assert response.status_code == 400


def test_valid_image_reports_unavailable_model() -> None:
    buffer = BytesIO()
    Image.new("RGB", (16, 16), color="white").save(buffer, format="PNG")

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("sample.png", buffer.getvalue(), "image/png")},
        )

    assert response.status_code == 503
    assert "No trained model" in response.json()["detail"]


def test_prediction_returns_class_scores_with_fake_predictor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePredictor:
        is_loaded = True

        def predict(self, image: Image.Image) -> dict[str, float]:
            assert image.mode == "RGB"
            scores = (0.1, 0.6, 0.2, 0.1)
            return dict(zip(CLASSES, scores))

    monkeypatch.setattr("app.main.load_predictor", lambda: FakePredictor())
    buffer = BytesIO()
    Image.new("RGB", (16, 16), color="white").save(buffer, format="PNG")

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("sample.png", buffer.getvalue(), "image/png")},
        )

    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": "paper",
        "scores": {"plastic": 0.1, "paper": 0.6, "metal": 0.2, "glass": 0.1},
    }


def test_oversized_upload_is_rejected() -> None:
    content = b"x" * (8 * 1024 * 1024 + 1)

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("large.png", content, "image/png")},
        )

    assert response.status_code == 413
