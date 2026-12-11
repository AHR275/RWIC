# Recyclable Waste Image Classifier (RWIC)

A small ML application that classifies an uploaded image as **plastic**, **paper**, **metal**, or **glass**. The repository includes a trained MobileNetV3 baseline, a FastAPI service, and a minimal upload page. See [`docs/CLOUD.md`](docs/CLOUD.md) for the optional Google Cloud deployment and monitoring path.

## Environment setup

Requires Python 3.11 or newer. On Windows, use `python` if it is on PATH. If you have multiple Python versions, use the full path to the Python 3.11 executable. The commands below call the virtual environment's Python directly, so activation is optional.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,data]"
.\.venv\Scripts\python.exe -m pytest
```

## Prepare the dataset

After obtaining the dataset and arranging its plastic, paper, metal, and glass folders under `data/raw/`, generate deterministic split manifests:

```powershell
python scripts/prepare_data.py --data-dir data/raw --output-dir data/splits --seed 42 --check-integrity
```

Dataset source, handling notes, and limitations are documented in [`docs/DATA.md`](docs/DATA.md). Dataset images and model weights are excluded from Git.

## Train and evaluate the baseline

First generate the Stage 2 manifests, then install the training dependencies and run the configured transfer-learning pipeline:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,data,train]"
.\.venv\Scripts\python.exe scripts\prepare_data.py --data-dir data\raw --output-dir data\splits --seed 42 --check-integrity
.\.venv\Scripts\python.exe scripts\train.py
```

The first training run downloads MobileNetV3 Small's pretrained weights. Training uses CUDA when available and CPU otherwise. Hydra settings live in `configs/train.yaml`; for example, override the epoch count with `.\.venv\Scripts\python.exe scripts\train.py training.epochs=3`. The best validation checkpoint is written to `models/best_model.pt`; test metrics and the per-class confusion matrix are written to `reports/generated/test_metrics.json`.

## Run the application

Install the inference extra so the service can load the trained checkpoint:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[inference]"
```

By default the service loads `models/best_model.pt`. Set `RWIC_MODEL_PATH` if the checkpoint is stored elsewhere. Without a checkpoint, the API still starts, `/health` reports `model_loaded: false`, and `/predict` responds with HTTP 503.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the upload page or http://127.0.0.1:8000/docs for API documentation. The health endpoint reports whether the checkpoint loaded.

## Build and run with Docker

Install Docker Desktop with Compose support. The checkpoint is mounted read-only from `models/` at runtime; it is excluded from the image and Git. Make sure `models/best_model.pt` exists before starting the container.

```powershell
docker compose up --build -d
docker compose ps
docker compose logs -f rwic
```

Open http://localhost:8000. The container health check turns healthy after the checkpoint loads. Stop the service with `docker compose down`. Rebuild with `docker compose up --build -d` after changing the application.

## Optional Google Cloud deployment (Stage 8)

Stage 8 includes a private-by-default Cloud Run deployment script, Cloud Storage model artifact setup, Cloud Monitoring alert policies, and prediction-mix monitoring. Prerequisites, deployment steps, and cost controls are in [`docs/CLOUD.md`](docs/CLOUD.md). Deployment creates billable cloud resources in your selected project.

## Checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
```

## Repository layout

- `app/`: API, inference boundary, and frontend.
- `configs/`: training, data preparation, and cloud monitoring defaults.
- `scripts/`: data preparation, training, cloud deployment, and drift review tools.
- `tests/`: API and data preparation tests.
- `docs/`: dataset provenance and preparation procedure.
