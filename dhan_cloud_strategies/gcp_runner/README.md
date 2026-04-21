# Google Cloud Run Strategy Runner

This package runs your Dhan live strategy on Google Cloud Run, triggered by Cloud Scheduler, so you are not limited by Dhan Cloud run-count caps.

## What this includes

- `app.py`: lightweight HTTP service with `/healthz` and `/run`
- `strategy_executor.py`: executes the strategy file with injected Dhan credentials
- `Dockerfile`: production container image
- `deploy_cloud_run.sh`: build + deploy Cloud Run + attach secrets
- `create_scheduler_jobs.sh`: create weekday IST schedule jobs

## Strategy currently wired

- `strategies/multi_tf_micro_pullback_v2_live.py`

Change `STRATEGY_PATH` in `deploy_cloud_run.sh` env vars if you want a different file.

## Prerequisites

- `gcloud` CLI authenticated
- Billing-enabled GCP project
- APIs enabled:
  - Cloud Run API
  - Cloud Build API
  - Artifact Registry API (optional if you switch from `gcr.io`)
  - Cloud Scheduler API
  - Secret Manager API

## Secrets

Create two secrets (recommended names):

- `dhan-client-id`
- `dhan-access-token`

Example:

```bash
echo -n "YOUR_CLIENT_ID" | gcloud secrets create dhan-client-id --data-file=-
echo -n "YOUR_ACCESS_TOKEN" | gcloud secrets create dhan-access-token --data-file=-
```

If secrets already exist, use `gcloud secrets versions add ...`.

## Deploy

```bash
cd /Users/mac/sksoopenalgo/dhan_cloud_strategies/gcp_runner

export PROJECT_ID="your-project-id"
export REGION="asia-south1"
export SERVICE_NAME="mtf-micro-pullback-runner"
export DHAN_CLIENT_ID_SECRET="dhan-client-id"
export DHAN_ACCESS_TOKEN_SECRET="dhan-access-token"

./deploy_cloud_run.sh
```

## Scheduler (IST weekdays)

Create a service account for scheduler invocations, e.g.:

```bash
gcloud iam service-accounts create scheduler-invoker \
  --display-name="Cloud Scheduler Run Invoker"
```

Then:

```bash
export SCHEDULER_REGION="asia-south1"
export RUNNER_URL="https://<your-cloud-run-url>"
export INVOKER_SA_EMAIL="scheduler-invoker@${PROJECT_ID}.iam.gserviceaccount.com"

./create_scheduler_jobs.sh
```

Jobs created:

- 09:35, 09:50 IST
- 10:05, 10:20, 10:35, 10:50 ... 13:50 IST
- 14:05, 14:20, 14:35 IST
- 15:15 IST square-off

## Manual trigger

```bash
curl -X POST "${RUNNER_URL}/run"
```

If Cloud Run is private (default in script), use an identity token:

```bash
curl -X POST "${RUNNER_URL}/run" \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)"
```

