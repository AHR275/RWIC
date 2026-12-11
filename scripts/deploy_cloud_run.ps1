param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,
    [Parameter(Mandatory = $true)]
    [string]$BucketName,
    [string]$Region = "europe-west1",
    [string]$ServiceName = "rwic",
    [switch]$AllowUnauthenticated
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "Google Cloud CLI (gcloud) is required. Install it, run 'gcloud init', then retry."
}
if (-not (Test-Path "models/best_model.pt" -PathType Leaf)) {
    throw "Missing models/best_model.pt. Train the model before deployment."
}
if ($BucketName -notmatch '^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$') {
    throw "BucketName must be a valid 3-63 character Cloud Storage bucket name."
}

$services = @(
    "run.googleapis.com",
    "storage.googleapis.com",
    "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com"
)
gcloud services enable @services --project $ProjectId
if ($LASTEXITCODE -ne 0) { throw "Could not enable required Google Cloud APIs." }

$bucketUri = "gs://$BucketName"
gcloud storage buckets describe $bucketUri --project $ProjectId *> $null
if ($LASTEXITCODE -ne 0) {
    gcloud storage buckets create $bucketUri --project $ProjectId --location $Region --uniform-bucket-level-access
    if ($LASTEXITCODE -ne 0) { throw "Could not create bucket $BucketName." }
}

gcloud storage cp "models/best_model.pt" "$bucketUri/models/best_model.pt" --project $ProjectId
if ($LASTEXITCODE -ne 0) { throw "Could not upload the model checkpoint." }

$accountName = "rwic-runtime"
$accountEmail = "$accountName@$ProjectId.iam.gserviceaccount.com"
gcloud iam service-accounts describe $accountEmail --project $ProjectId *> $null
if ($LASTEXITCODE -ne 0) {
    gcloud iam service-accounts create $accountName --project $ProjectId --display-name "RWIC Cloud Run runtime"
    if ($LASTEXITCODE -ne 0) { throw "Could not create runtime service account." }
}
gcloud storage buckets add-iam-policy-binding $bucketUri --member "serviceAccount:$accountEmail" --role "roles/storage.objectViewer" --project $ProjectId
if ($LASTEXITCODE -ne 0) { throw "Could not grant model read access to the runtime service account." }

$deployArgs = @(
    "run", "deploy", $ServiceName,
    "--source", ".",
    "--project", $ProjectId,
    "--region", $Region,
    "--platform", "managed",
    "--service-account", $accountEmail,
    "--add-volume", "mount-path=/mnt/models,type=cloud-storage,bucket=$BucketName,readonly=true,mount-options=only-dir=models",
    "--set-env-vars", "RWIC_MODEL_PATH=/mnt/models/best_model.pt",
    "--cpu", "2",
    "--memory", "2Gi",
    "--concurrency", "10",
    "--min", "0",
    "--max", "2",
    "--timeout", "60",
    "--port", "8000",
    "--quiet"
)
if ($AllowUnauthenticated) {
    $deployArgs += "--allow-unauthenticated"
} else {
    $deployArgs += "--no-allow-unauthenticated"
}
& gcloud @deployArgs
if ($LASTEXITCODE -ne 0) { throw "Cloud Run deployment failed." }

Write-Host "Deployment finished. Get the service URL with: gcloud run services describe $ServiceName --project $ProjectId --region $Region --format='value(status.url)'"
if (-not $AllowUnauthenticated) {
    Write-Host "The service is private. Grant run.invoker to users or services that should call it."
}
