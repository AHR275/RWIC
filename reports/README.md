# Project report: 1413211011 MLOps and AI Systems Engineering

This is the RWIC project report. The numbered questions and headings are kept from the course template
for assessment; answers below describe the current project and flag details that need team confirmation.

For any question asking for a screenshot, save the image under `reports/figures/` and reference it as:

```markdown
![description](figures/<image>.png)
```

## Overall project checklist

This checklist is *exhaustive*: nobody is expected to check every box. This is a condensed version
for quick reference while filling out the report.

* [x] Repository set up with Git, branching strategy, CI, pre-commit, Docker, Hydra (M2-M3, M5, Sprint A)
* [x] Debugging, profiling, and logging used during development (M4) — training metrics and class counts were logged; no separate debugger/profiler session was recorded.
* [ ] Model trained on Google Cloud, deployed end-to-end (M6, M7)
* [ ] Monitoring instrumented on the deployed application (M8)
* [ ] Experiments tracked / hyperparameters searched (M4, M10)
* [ ] Report filled out and submitted (Sprint B)

## Group information

### Question 1: Group members

> List the group number and the student/member ID for each team member.

TODO: enter the group number and student/member IDs for both team members.

### Question 2: Third-party frameworks

> Did you use any open-source frameworks or packages not covered in the course? Which ones, and how
> did they help?
>
> _Recommended length: 0-200 words._

RWIC uses FastAPI and Uvicorn for the API, PyTorch and torchvision for model training and inference, Pillow for image processing, Hydra for training configuration, and scikit-learn for stratified splitting. The frontend uses standard HTML, CSS, and JavaScript. Please confirm which frameworks were outside the course coverage.

## Version control and repository setup

### Question 3: Dependency management

> How did you manage dependencies? What would a new team member need to do to get an exact copy of
> your environment?
>
> _Recommended length: 100-200 words._

Dependencies are declared in pyproject.toml in optional groups for development, inference, training, data preparation, and documentation. Python 3.11 or newer is required. A new member creates a virtual environment and installs the needed groups, for example `python -m pip install -e ".[dev,data,train]"`. Version ranges are specified, but there is no fully pinned lockfile, so this does not guarantee an identical environment down to every package version.

### Question 4: Project structure

> What template (if any) did you scaffold your project from? What did you keep, remove, or add?
>
> _Recommended length: 100-200 words._

The repository was built incrementally for RWIC rather than from a Cookiecutter template. It separates the API, inference code, frontend, configuration, data/training scripts, tests, and documentation. Raw images and generated outputs are excluded from Git. The selected model checkpoint is tracked so the Render Docker build can include it.

### Question 5: Branching and collaboration

> Did your workflow use branches and pull requests? How did you divide work across the group?
>
> _Recommended length: 100-200 words._

We used stage-specific branches, including `stage-8-cloud-monitoring` and `deploy`. The `deploy` branch contains the current Render configuration and model. Work was coordinated through the repository and chat. TODO: identify both members and accurately state how tasks were divided.

### Question 6: Continuous integration

> Describe your CI setup: what runs (tests, linting, formatting), on what triggers, and on how many
> OS/language versions? Link one of your workflow runs.
>
> _Recommended length: 200-300 words._

GitHub Actions runs on pushes and pull requests on Ubuntu with Python 3.11. It installs the development dependencies, runs pre-commit hooks, Ruff, and pytest. It covers one operating system and one Python version. The workflow is `.github/workflows/ci.yml`; the Actions page is https://github.com/AHR275/RWIC/actions. TODO: add a specific successful run link after checking the run page.

## Docker and reproducibility

### Question 7: Docker usage

> How did you use Docker in your project? Include how to run your image(s) and a link to one of your
> Dockerfiles.
>
> _Recommended length: 100-200 words._

The Docker image contains the FastAPI app, inference dependencies, and `models/best_model.pt`. Run `docker compose up --build -d`, open `http://localhost:8000`, and stop it with `docker compose down`. The Dockerfile is https://github.com/AHR275/RWIC/blob/deploy/Dockerfile. Render uses the same image and reads its configured port.

### Question 8: Reproducibility

> How did you ensure your experiments were reproducible (config management, seeds, logged
> hyperparameters)?
>
> _Recommended length: 100-200 words._

Reproducibility uses seed 42, deterministic class-stratified manifests, and a Hydra configuration for class order, image size, batch size, learning rate, weight decay, and epochs. The training history stores per-epoch loss and accuracy; the test report stores the selected checkpoint configuration and metrics. Dependencies are not locked to exact versions.

## The Cloud (Module 6)

### Question 9: Cloud setup

> Did you set up a Google Cloud project for your work? If yes, describe what you used it for. If not,
> explain what you would have used it for.
>
> _Recommended length: 100-200 words._

We did not create a Google Cloud project. Instead, we prepared an optional Cloud Run deployment path; the selected model was trained locally on CPU. The course project checklist says it is exhaustive, so not every item is required unless the instructor specifically asks for Google Cloud.

### Question 10: Cloud services used

> Which Google Cloud services did you use (e.g. Compute Engine, Cloud Storage, Cloud Build, Artifact
> Registry)? What was each one responsible for?
>
> _Recommended length: 100-200 words._

No Google Cloud services have actually been provisioned. The repository contains deployment configuration for Cloud Run, Cloud Storage, Cloud Build, Artifact Registry, Cloud Logging, and Cloud Monitoring, but those are prepared instructions, not used services. Render is the hosting target.

### Question 11: Training in the cloud

> Did you manage to train your model in the cloud? If yes, how; if not, why not?
>
> _Recommended length: 100-200 words._

The model was trained on a local CPU, not in the cloud. The five-epoch baseline selected a checkpoint by validation accuracy and reached 85.7% on 258 of 301 held-out test images. This result describes the chosen split of controlled-background TrashNet images.

### Question 12: Cloud screenshots

> Include 1-2 screenshots showing your cloud resources (storage bucket, artifact registry, build
> history, or equivalent).

TODO: include screenshots of the Render service and successful deploy, if it is live. There are no Google Cloud resources to screenshot. Add the service URL and a prediction/health screenshot after verifying it.

## Debugging, profiling, and logging (Module 4)

### Question 13: Debugging, profiling, and logging

> Describe a bug you tracked down with a debugger, a bottleneck you found with a profiler, or what
> you logged during training and why it mattered.
>
> _Recommended length: 100-200 words._

Training logs include class counts and training/validation loss and accuracy for each epoch. These values showed how learning progressed and were used to select a checkpoint using validation accuracy. The final test report also records class precision, recall, F1, and a confusion matrix. No debugger or profiler session was recorded; the question also accepts useful training logs.

## Deployment and testing (Module 7)

### Question 14: API

> Did you write an API for your model? How, and with what framework?
>
> _Recommended length: 100-200 words._

FastAPI provides `GET /health` for service/model readiness and `POST /predict` for image classification. The prediction route validates and decodes the upload, calls the loaded predictor, and returns the predicted class and scores. FastAPI generates the interactive OpenAPI page at `/docs`.

### Question 15: Deployment

> Did you deploy your API (locally or in the cloud)? How do you invoke it?
>
> _Recommended length: 100-200 words._

The project has been run locally in Docker and includes a Render Blueprint on `deploy`. The Blueprint configures the Docker service, port 10000, and `/health` check. TODO: provide the live Render URL and confirm that it returns a prediction; the YAML file alone does not prove a successful deployment.

### Question 16: Testing

> Did you write functional and/or load tests for your API? What were the results?
>
> _Recommended length: 100-200 words._

The user previously reported 12 passing pytest tests and one Starlette/httpx deprecation warning. Tests cover API behavior and data preparation. No load tests were written. That test result predates the latest deployment/documentation changes; record the latest CI result before submission.

## Monitoring (Module 8)

### Question 17: Monitoring

> Did you implement monitoring for your deployed model? What does it track, and how would it help the
> longevity of the application if not implemented?
>
> _Recommended length: 100-200 words._

The API writes structured logs with predicted class, scores, confidence, image size, and inference latency, without logging image contents. A per-container monitor compares each 100 predictions with training-class proportions and logs a possible PSI shift at 0.2. This is a prediction mix proxy, not proof of input drift or reduced accuracy. Google Cloud alert policies are prepared but not provisioned.

## Experiment tracking (Module 4 / Module 10)

### Question 18: Experiment tracking

> Did you use an experiment tracker (e.g. W&B) or a hyperparameter search tool (e.g. Optuna)? Include
> 1-3 screenshots of your tracked experiments.
>
> _Recommended length: 100-200 words + screenshots._

We have not used W&B, MLflow, or Optuna and have not run a hyperparameter sweep. The project saves a baseline configuration, epoch history, and test metrics locally, but that is not a dedicated experiment tracker. This optional checklist item remains incomplete unless an experiment tracker or sweep is added and run.

## Overall discussion

### Question 19: Architecture diagram

> Include a diagram of your overall system architecture and explain the steps in it.
>
> _Recommended length: 200-400 words + diagram._

The system diagram follows. `prepare_data.py` creates deterministic CSV manifests from the four class folders. `train.py` trains the MobileNetV3 Small classifier, selects the checkpoint using validation accuracy, then evaluates it on the held-out test split. At service startup, `app/inference.py` loads the checkpoint. The browser sends an image to FastAPI `/predict`; the API validates and decodes it, calls the predictor, and returns class scores and the winning class. It also emits structured logs and a possible prediction-mix shift event. The Docker image bundles app and checkpoint. Render runs that image without a persistent disk. The optional Cloud Run path stores the checkpoint in private Cloud Storage and mounts it.

```mermaid
flowchart LR
    RAW[Four image class folders] --> PREP[prepare_data.py]
    PREP --> SPLITS[Train, validation, test CSV manifests]
    SPLITS --> TRAIN[train.py: MobileNetV3 Small]
    TRAIN --> MODEL[best_model.pt]
    TRAIN --> REPORT[Training history and test metrics]
    USER[Browser] --> FRONTEND[HTML, CSS, JavaScript]
    FRONTEND -->|image upload| API[FastAPI /predict]
    MODEL -. loaded at startup .-> PREDICTOR[MobileNetPredictor]
    API --> VALIDATE[Validate and decode image]
    VALIDATE --> PREDICTOR
    PREDICTOR --> API
    API -->|class and scores| FRONTEND
    API --> LOGS[Structured prediction logs]
    API --> DRIFT[Prediction-mix monitor]
    DRIFT -->|shift event| LOGS
    MODEL --> DOCKER[Docker image with app and model]
    DOCKER --> RENDER[Render Blueprint]
    DOCKER --> RUN[Optional Cloud Run]
    GCS[Private Cloud Storage model] -. optional mount .-> RUN
```

### Question 20: Struggles

> What were the biggest struggles in the project, and how did you address them?
>
> _Recommended length: 200-400 words._

Key challenges were keeping the class order consistent across dataset manifests, training, checkpoint metadata, and API output; preparing a repeatable split; and making the model available to a deployed container without uploading the raw image dataset. The code uses a shared four-class order and saves architecture, class names, image size, normalization, and weights in the checkpoint. Docker now packages that checkpoint for Render, while the optional Cloud Run path uploads it to private Cloud Storage. The dataset has controlled backgrounds, so the test score may not transfer to ordinary photos; the documentation calls out this limitation. TODO: add any additional struggles your team encountered firsthand.

### Question 21: Contributions and AI tool usage

> State each team member's individual contributions. Additionally, state if/how you used generative
> AI tools (ChatGPT, Copilot, etc.) in the project.
>
> _Recommended length: 50-300 words._

ChatGPT was used to assist with implementation, explain code, and prepare documentation and deployment steps. The user selected the project direction, obtained the image classes, ran model training and tests, and operated Docker/GitHub. TODO: identify both members and describe their individual contributions accurately; revise this answer before submission.

### Question 22: Extras

> Did you implement anything not covered by the questions above (a frontend, extra monitoring, a
> Kubernetes cluster, etc.)? What, and why?
>
> _Recommended length: 0-200 words._

Extra features include an English/Turkish interface, light/dark/system themes, image preview, input validation, health checks, structured prediction logs, prediction-mix shift signaling, and a Render Blueprint. These support the demonstration and operation of the baseline. It is trained on controlled-background data and should not be presented as a guarantee for all real-world recycling images.
