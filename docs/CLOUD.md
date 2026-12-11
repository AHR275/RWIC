# Stage 8: Google Cloud deployment and monitoring

This optional stage deploys the trained RWIC API to Cloud Run, stores the checkpoint in a private Cloud Storage bucket, and configures Cloud Monitoring alerts. It does not upload the image dataset or store uploaded images. Cloud resources incur charges according to your Google Cloud account and usage.

## What is included

- `scripts/deploy_cloud_run.ps1` uploads `models/best_model.pt` to Cloud Storage, grants the Cloud Run runtime service account read-only object access, and deploys the existing Dockerfile to Cloud Run.
- `configs/cloud_run_5xx_alert.json` defines an alert for HTTP 5xx responses.
- `configs/cloud_run_drift_alert.json` defines an alert for prediction-mix shift events.
- The API writes structured prediction logs with predicted label, class scores, confidence, image byte count, and inference latency. It never logs image contents.
- The API evaluates a rolling, per-container prediction-class mix window (100 predictions by default). A Population Stability Index (PSI) of 0.2 or higher emits a drift event. The baseline is the four-class training split in `configs/drift_baseline.json`.
- `scripts/analyze_prediction_drift.py` can separately review prediction logs exported from Cloud Logging.

Prediction-class mix shift is only a drift proxy. Different customer traffic can naturally have a different class mix; investigate input data and obtain labels before changing or retraining the model. The live window is held in memory and resets when Cloud Run replaces or scales a container, so it is a lightweight alert rather than a centralized statistical monitor.

## Prerequisites

1. Install and initialize the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) with an account allowed to manage Cloud Run, Cloud Storage, service accounts, and Monitoring.
2. Select or create a Google Cloud project with billing enabled. Stage 8 does not create a project or configure billing.
3. Ensure the selected `models/best_model.pt` checkpoint is present in the repository checkout. The Cloud Run script uploads this checkpoint to your selected private bucket; Render instead uses the checkpoint packaged in the Docker image.
4. Choose a globally unique Cloud Storage bucket name. The script creates a regional bucket with uniform bucket-level access if it does not already exist.

## Deploy from Windows PowerShell

Run from the repository root, replacing the project ID and bucket with your own values:

```powershell
gcloud auth login
gcloud init
.\scripts\deploy_cloud_run.ps1 -ProjectId "YOUR_PROJECT_ID" -BucketName "YOUR_UNIQUE_BUCKET_NAME" -Region "europe-west1"
```

The service is private by default. Grant `roles/run.invoker` to the intended caller to access it. To make it publicly callable, pass `-AllowUnauthenticated`; anyone with the URL can then submit images. The script enables required APIs, creates the bucket and runtime service account as needed, uploads the model, and builds/deploys from the checked-in Dockerfile. It uses two CPUs, 2 GiB memory, zero minimum instances, and two maximum instances to bound idle and scaling behavior. Review current Google Cloud pricing before deployment.

The service health endpoint is `/health`. Retrieve the deployed URL with:

```powershell
gcloud run services describe rwic --project YOUR_PROJECT_ID --region europe-west1 --format="value(status.url)"
```

## Create Cloud Monitoring alerts

After deploying, create the 5xx alert:

```powershell
gcloud monitoring policies create --project YOUR_PROJECT_ID --policy-from-file configs/cloud_run_5xx_alert.json
```

Create the drift event alert:

```powershell
gcloud monitoring policies create --project YOUR_PROJECT_ID --policy-from-file configs/cloud_run_drift_alert.json
```

Both policies start with an empty `notificationChannels` list: incidents appear in Cloud Monitoring, but no email or other notification is sent. Create a notification channel in the Cloud Monitoring console and add its resource name to each JSON file's `notificationChannels` list if notifications are wanted.

## Review prediction mix from Cloud Logging

Export recent prediction events, then compare their class mix with the training baseline:

```powershell
New-Item -ItemType Directory -Force reports/generated | Out-Null
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="rwic" AND jsonPayload.event="rwic_prediction"' --project YOUR_PROJECT_ID --freshness=7d --format=json | Set-Content -Encoding utf8 reports/generated/prediction_logs.json
.\.venv\Scripts\python.exe scripts\analyze_prediction_drift.py --predictions reports/generated/prediction_logs.json --baseline configs/drift_baseline.json
```

The command exits with code 0 when the measured PSI is below the selected threshold, 1 when a shift is detected, and 2 when there are fewer than 100 valid predictions. Override `--min-samples` or `--psi-threshold` for a deliberate review. Exported logs may include operational metadata and class scores; keep them local and do not commit them.

## Remove cloud resources

To stop the service and delete the Cloud Storage bucket when Stage 8 is no longer needed:

```powershell
gcloud run services delete rwic --project YOUR_PROJECT_ID --region europe-west1
gcloud storage rm --recursive gs://YOUR_UNIQUE_BUCKET_NAME
```

Deleting the bucket removes its model artifact. The script-created service account, enabled APIs, Artifact Registry repository, and alert policies may remain; review the project in Cloud Console and remove resources you no longer use.
