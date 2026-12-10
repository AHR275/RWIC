# Recyclable Waste Image Classifier (RWIC)

A small ML application that classifies an uploaded image as **plastic**, **paper**, **metal**, or **glass**. The repository includes a FastAPI service and a minimal upload page. Training and inference integration will be completed in the next stages.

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

## Run the application

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the upload page or http://127.0.0.1:8000/docs for API documentation. Prediction responds with HTTP 503 until a trained model artifact is available.

## Checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
```

## Repository layout

- `app/`: API, inference boundary, and frontend.
- `configs/`: data preparation defaults.
- `scripts/`: data inspection and split generation.
- `tests/`: API and data preparation tests.
- `docs/`: dataset provenance and preparation procedure.

