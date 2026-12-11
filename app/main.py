"""HTTP API and frontend for RWIC."""

import json
import math
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.inference import ModelUnavailable, load_predictor

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
DRIFT_WINDOW_SIZE = int(os.getenv("RWIC_DRIFT_WINDOW_SIZE", "100"))
DRIFT_PSI_THRESHOLD = float(os.getenv("RWIC_DRIFT_PSI_THRESHOLD", "0.2"))
DRIFT_CLASSES = ("plastic", "paper", "metal", "glass")
DRIFT_BASELINE = {"plastic": 337, "paper": 415, "metal": 287, "glass": 350}


def log_prediction_event(event: str, **fields: object) -> None:
    """Write one structured log entry without recording uploaded image contents."""
    record = {"severity": "INFO", "event": event, **fields}
    print(json.dumps(record, separators=(",", ":")), flush=True)


class PredictionMixMonitor:
    """Emit a one-time prediction-mix shift event per full in-memory window."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()

    def observe(self, predicted_class: str) -> None:
        self.counts[predicted_class] += 1
        if sum(self.counts.values()) < DRIFT_WINDOW_SIZE:
            return

        smoothing = 0.5
        baseline_total = sum(DRIFT_BASELINE.values()) + smoothing * len(DRIFT_CLASSES)
        observed_total = sum(self.counts.values()) + smoothing * len(DRIFT_CLASSES)
        psi = 0.0
        expected = {}
        observed = {}
        for label in DRIFT_CLASSES:
            expected_rate = (DRIFT_BASELINE[label] + smoothing) / baseline_total
            observed_rate = (self.counts[label] + smoothing) / observed_total
            expected[label] = round(expected_rate, 6)
            observed[label] = round(observed_rate, 6)
            psi += (observed_rate - expected_rate) * math.log(observed_rate / expected_rate)

        if psi >= DRIFT_PSI_THRESHOLD:
            log_prediction_event(
                "rwic_prediction_mix_drift",
                sample_count=sum(self.counts.values()),
                psi=round(psi, 6),
                psi_threshold=DRIFT_PSI_THRESHOLD,
                baseline_distribution=expected,
                observed_distribution=observed,
                interpretation=(
                    "Prediction-class mix shift proxy; investigate input data and class mix "
                    "before acting."
                ),
            )
        self.counts.clear()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = load_predictor()
    app.state.prediction_mix_monitor = PredictionMixMonitor()
    yield


app = FastAPI(
    title="RWIC",
    description="Plastic, paper, metal, or glass image classification API",
    lifespan=lifespan,
)
FRONTEND_DIR = Path(__file__).parent / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    with (FRONTEND_DIR / "index.html").open(encoding="utf-8") as page:
        return page.read()


@app.get("/health")
def health(request: Request) -> dict[str, str | bool]:
    return {"status": "ok", "model_loaded": request.app.state.predictor.is_loaded}


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)) -> dict[str, object]:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 8 MB upload limit.")
    try:
        image = Image.open(BytesIO(content)).convert("RGB")
        image.load()
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Please upload a valid image file.") from exc

    started_at = time.perf_counter()
    try:
        scores = request.app.state.predictor.predict(image)
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    predicted_class = max(scores, key=scores.get)
    request.app.state.prediction_mix_monitor.observe(predicted_class)
    log_prediction_event(
        "rwic_prediction",
        predicted_class=predicted_class,
        confidence=round(scores[predicted_class], 6),
        scores={label: round(score, 6) for label, score in scores.items()},
        image_bytes=len(content),
        inference_latency_ms=round((time.perf_counter() - started_at) * 1000, 3),
    )
    return {"predicted_class": predicted_class, "scores": scores}
