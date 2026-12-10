from fastapi.testclient import TestClient

from app.main import app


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
        response = client.post("/predict", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
    assert response.status_code == 400
