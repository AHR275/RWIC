# Deploy RWIC on Render

The repository includes a Render Blueprint (`render.yaml`) for deploying the Docker web service. The selected model checkpoint is committed at `models/best_model.pt` and copied into the Docker image, so the service does not need a persistent disk or a separate model download step.

## Deploy

1. Push the repository branch containing `render.yaml` and `models/best_model.pt` to GitHub.
2. In the Render Dashboard, create a new Blueprint and connect the RWIC GitHub repository.
3. Select the `stage-8-cloud-monitoring` branch (or the branch where these changes have been merged), then apply the Blueprint.
4. Wait for the Docker build and deploy to finish. Render assigns the service an `onrender.com` address. Open that address to use the upload page; `/health` reports whether the checkpoint loaded.

The Blueprint sets `PORT=10000`; the Docker command reads that value and binds to `0.0.0.0`. It also configures `/health` as the Render health check and points `RWIC_MODEL_PATH` to the model bundled inside the image.

## Plan and access notes

The Blueprint selects Render's Free web service plan and Frankfurt region. Free services can spin down while idle and restart when Render needs to reclaim resources. They cannot use persistent disks or SSH. The service URL is public, and the application currently has no sign-in or request rate limit, so anyone who visits it can submit images.

The Free plan has limited CPU and memory. PyTorch model loading or inference may exceed available memory and cause the service to restart. If deployment logs show out-of-memory errors or health-check failures, select a larger web service plan in Render. Review Render's [free service limitations](https://render.com/docs/free) before relying on it for a presentation or ongoing use.

## Updating the model

After retraining, replace `models/best_model.pt` with the selected checkpoint, commit and push the updated file, then let Render rebuild the image. The model is about 6 MB. Do not commit the raw dataset, environment files, or cloud credentials.
