#!/usr/bin/env bash
set -euo pipefail

# Required inputs:
#   PROJECT_ID, REGION, SCHEDULER_REGION, SERVICE_NAME
#   RUNNER_URL (Cloud Run base URL, e.g. https://<service>-<hash>-uc.a.run.app)
#   INVOKER_SA_EMAIL (service account allowed to invoke Cloud Run)
#
# Creates 4 scheduler jobs (IST weekdays):
#   1) 09:35, 09:50
#   2) 10:05..13:50 every 15m
#   3) 14:05, 14:20, 14:35
#   4) 15:15 square-off

: "${PROJECT_ID:?Set PROJECT_ID}"
: "${REGION:?Set REGION (Cloud Run region)}"
: "${SCHEDULER_REGION:?Set SCHEDULER_REGION (e.g. asia-south1)}"
: "${SERVICE_NAME:?Set SERVICE_NAME}"
: "${RUNNER_URL:?Set RUNNER_URL}"
: "${INVOKER_SA_EMAIL:?Set INVOKER_SA_EMAIL}"

TZ_NAME="Asia/Kolkata"
TARGET_URL="${RUNNER_URL%/}/run"

gcloud config set project "${PROJECT_ID}" >/dev/null

# Make sure scheduler API is enabled.
gcloud services enable cloudscheduler.googleapis.com >/dev/null

# Grant invoker role to scheduler caller service account.
gcloud run services add-iam-policy-binding "${SERVICE_NAME}" \
  --region "${REGION}" \
  --member "serviceAccount:${INVOKER_SA_EMAIL}" \
  --role "roles/run.invoker" >/dev/null

upsert_job() {
  local job_name="$1"
  local cron_expr="$2"

  if gcloud scheduler jobs describe "${job_name}" --location "${SCHEDULER_REGION}" >/dev/null 2>&1; then
    gcloud scheduler jobs update http "${job_name}" \
      --location "${SCHEDULER_REGION}" \
      --schedule "${cron_expr}" \
      --time-zone "${TZ_NAME}" \
      --uri "${TARGET_URL}" \
      --http-method POST \
      --oidc-service-account-email "${INVOKER_SA_EMAIL}" \
      --oidc-token-audience "${RUNNER_URL}" \
      --attempt-deadline "900s" >/dev/null
    echo "Updated ${job_name}"
  else
    gcloud scheduler jobs create http "${job_name}" \
      --location "${SCHEDULER_REGION}" \
      --schedule "${cron_expr}" \
      --time-zone "${TZ_NAME}" \
      --uri "${TARGET_URL}" \
      --http-method POST \
      --oidc-service-account-email "${INVOKER_SA_EMAIL}" \
      --oidc-token-audience "${RUNNER_URL}" \
      --attempt-deadline "900s" >/dev/null
    echo "Created ${job_name}"
  fi
}

upsert_job "${SERVICE_NAME}-entry-opening" "35,50 9 * * 1-5"
upsert_job "${SERVICE_NAME}-entry-core" "5,20,35,50 10-13 * * 1-5"
upsert_job "${SERVICE_NAME}-entry-close" "5,20,35 14 * * 1-5"
upsert_job "${SERVICE_NAME}-squareoff" "15 15 * * 1-5"

echo "Scheduler setup complete for ${SERVICE_NAME}"
