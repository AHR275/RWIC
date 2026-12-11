# System architecture

```mermaid
flowchart LR
    subgraph Prep[Offline data and training]
        RAW[Class folders: plastic, paper, metal, glass] --> SPLIT[scripts/prepare_data.py]
        SPLIT --> CSV[Train, validation, test CSV manifests]
        CSV --> TRAIN[scripts/train.py: MobileNetV3 Small]
        TRAIN --> CKPT[models/best_model.pt]
        TRAIN --> METRICS[Training history and test metrics]
    end

    subgraph Runtime[Web application]
        USER[Browser user] --> UI[HTML, CSS, JavaScript frontend]
        UI -->|POST image| API[FastAPI /predict]
        API --> VALIDATE[Size check and image decoding]
        VALIDATE --> MODEL[Loaded MobileNetPredictor]
        CKPT -. loaded at service startup .-> MODEL
        MODEL --> RESPONSE[Predicted class and four scores]
        RESPONSE --> UI
        API --> LOGS[Structured prediction logs]
        API --> MIX[Prediction-class mix monitor]
        MIX -->|shift event| LOGS
    end

    subgraph Hosting[Hosting options]
        DOCKER[Docker image contains app and checkpoint]
        RENDER[Render Blueprint]
        DOCKER --> RENDER
        DOCKER --> RUN[Optional Cloud Run deployment]
        GCS[Private Cloud Storage model object] -. optional mounted model .-> RUN
        LOGS --> MON[Cloud Logging and configured alert policies]
    end
```

## Flow explanation

The offline pipeline starts with four class folders. `prepare_data.py` checks image paths and creates deterministic, stratified CSV manifests for training, validation, and testing. `train.py` reads those manifests, trains the classifier layer on MobileNetV3 Small, chooses a checkpoint based on validation accuracy, then evaluates that checkpoint once on the held-out test split. It writes the selected weights and evaluation metrics.

When the web service starts, `app/inference.py` loads the checkpoint into memory. A browser sends an image to FastAPI's `/predict` endpoint. The API validates the file, converts it to RGB, and calls the predictor. The model returns a score for each class; FastAPI chooses the highest-scoring class and responds with the label and scores. The request is logged without storing the uploaded image. A per-container prediction-mix monitor periodically compares recent predicted class proportions with the training distribution and logs a possible shift. That signal is a proxy and should be investigated with representative data and labels.

The Docker image packages both application code and the selected checkpoint. The Render Blueprint runs that image without a persistent disk. The optional Cloud Run script instead uploads the checkpoint to a private Cloud Storage bucket and mounts it into the service, then Cloud Logging and Monitoring can collect events and evaluate alert policies. Google Cloud resources are not created by the repository itself.
