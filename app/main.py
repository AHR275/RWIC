"""HTTP API and frontend for RWIC."""

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.inference import ModelUnavailable, load_predictor

MAX_UPLOAD_BYTES = 8 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = load_predictor()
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

    try:
        scores = request.app.state.predictor.predict(image)
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"predicted_class": max(scores, key=scores.get), "scores": scores}
