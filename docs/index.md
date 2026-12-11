# RWIC: Recyclable Waste Image Classifier

RWIC is a small image-classification application that predicts whether an uploaded image shows plastic, paper, metal, or glass. It combines a MobileNetV3 Small model, a FastAPI service, and a browser upload interface.

## Run locally

From the repository root, install the project and inference dependencies, then start the API:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[inference]"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the app. The API reference is available at `/docs`, and `/health` reports whether the model checkpoint loaded.

## Project guides

- [Architecture](architecture.md) explains the data, training, and prediction flows.
- [API reference](api.md) documents the model-loading and HTTP functions.
- [Dataset notes](DATA.md) describes source, preparation, and limitations.
- [Render deployment](RENDER.md) explains the Docker Blueprint deployment.
- [Google Cloud option](CLOUD.md) documents the prepared Cloud Run and monitoring path.

The model has a held-out test accuracy of 85.7% on the recorded dataset split. This is a baseline result on controlled-background images, not a guarantee of performance on arbitrary real-world waste photographs.
