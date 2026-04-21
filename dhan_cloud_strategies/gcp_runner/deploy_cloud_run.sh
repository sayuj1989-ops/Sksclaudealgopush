#!/usr/bin/env bash
set -euo pipefail

# Required inputs (export before running):
#   PROJECT_ID, REGION, SERVICE_NAME
#   DHAN_CLIENT_ID_SECRET, DHAN_ACCESS_TOKEN_SECRET
#
# Optional:
#   IMAGE_NAME (default: strategy-runner)
#   STRATEGY_PATH (default: strategies/multi_tf_micro_pullback_v2_live.py)

: "${PROJECT_ID:?Set PROJECT_ID}"
: "${REGION:?Set REGION (e.g. asia-south1)}"
: "${SERVICE_NAME:?Set SERVICE_NAME (e.g. mtf-micro-pullback-runner)}"
: "${DHAN_CLIENT_ID_SECRET:?Set DHAN_CLIENT_ID_SECRET}"
: "${DHAN_ACCESS_TOKEN_SECRET:?Set DHAN_ACCESS_TOKEN_SECRET}"

IMAGE_NAME="${IMAGE_NAME:-strategy-runner}"
STRATEGY_PATH="${STRATEGY_PATH:-strategies/multi_tf_micro_pullback_v2_live.py}"
IMAGE_URI="gcr.io/${PROJECT_ID}/${IMAGE_NAME}:latest"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

gcloud config set project "${PROJECT_ID}" >/dev/null

echo "[1/3] Building image ${IMAGE_URI}"
gcloud builds submit "${SCRIPT_DIR}" --tag "${IMAGE_URI}"

echo "[2/3] Deploying Cloud Run service ${SERVICE_NAME}"
gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --platform managed \
  --no-allow-unauthenticated \
  --cpu 1 \
  --memory 512Mi \
  --concurrency 1 \
  --max-instances 1 \
  --timeout 900 \
  --set-env-vars "STRATEGY_PATH=${STRATEGY_PATH}" \
  --set-secrets "DHAN_CLIENT_ID=${DHAN_CLIENT_ID_SECRET}:latest,DHAN_ACCESS_TOKEN=${DHAN_ACCESS_TOKEN_SECRET}:latest"

echo "[3/3] Fetching service URL"
SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --region "${REGION}" --format='value(status.url)')"
echo "Cloud Run URL: ${SERVICE_URL}"
echo "Next: run ./create_scheduler_jobs.sh with RUNNER_URL=${SERVICE_URL}"
