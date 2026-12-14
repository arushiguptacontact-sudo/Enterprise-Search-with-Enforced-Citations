#!/usr/bin/env bash
# Deploy the API to Cloud Run (built remotely by Cloud Build; no local Docker needed).
#
#   scripts/deploy_cloudrun.sh <gcp-project-id> [region]
#
# Needs: gcloud installed and logged in (gcloud auth login), billing enabled on the project,
# and in .env: OPENROUTER_API_KEY, ES_CLOUD_QDRANT_URL, ES_CLOUD_QDRANT_API_KEY.
# API keys for callers come from api_keys.json (hashes only; issue with `python -m es.api.auth`).
# Secret values are read from files and piped to Secret Manager; they are never echoed.
set -euo pipefail
PROJECT="${1:?usage: scripts/deploy_cloudrun.sh <gcp-project-id> [region]}"
REGION="${2:-us-central1}"
SERVICE="enterprise-search"
SA="${SERVICE}-run@${PROJECT}.iam.gserviceaccount.com"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

env_value() { grep -E "^$1=" .env | tail -1 | cut -d= -f2- | tr -d '"'"'"; }
for v in OPENROUTER_API_KEY ES_CLOUD_QDRANT_URL ES_CLOUD_QDRANT_API_KEY; do
  [[ -n "$(env_value "$v")" ]] || { echo "missing $v in .env" >&2; exit 1; }
done
[[ -s api_keys.json ]] || { echo "api_keys.json is empty: issue a key with python -m es.api.auth add" >&2; exit 1; }

gcloud config set project "$PROJECT" >/dev/null
echo "== enabling services"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com --quiet

put_secret() {  # name, then the value on stdin
  if gcloud secrets describe "$1" >/dev/null 2>&1; then
    gcloud secrets versions add "$1" --data-file=- >/dev/null
  else
    gcloud secrets create "$1" --replication-policy=automatic --data-file=- >/dev/null
  fi
  echo "   secret $1 updated"
}
echo "== secrets"
env_value OPENROUTER_API_KEY      | tr -d '\n' | put_secret es-openrouter-api-key
env_value ES_CLOUD_QDRANT_URL     | tr -d '\n' | put_secret es-qdrant-url
env_value ES_CLOUD_QDRANT_API_KEY | tr -d '\n' | put_secret es-qdrant-api-key
put_secret es-api-keys-json < api_keys.json

echo "== service account (can read these secrets, nothing else)"
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "${SERVICE}-run" --display-name="Enterprise search API"
for s in es-openrouter-api-key es-qdrant-url es-qdrant-api-key es-api-keys-json; do
  gcloud secrets add-iam-policy-binding "$s" --member="serviceAccount:$SA" \
    --role=roles/secretmanager.secretAccessor --quiet >/dev/null
done

echo "== build and deploy (Cloud Build, a few minutes)"
# Scale to zero; at most 2 instances so a traffic spike can't run up model costs.
# Public ingress, because callers authenticate with the app's own API keys.
gcloud run deploy "$SERVICE" --source . --region "$REGION" \
  --service-account "$SA" \
  --min-instances 0 --max-instances 2 --concurrency 8 \
  --cpu 2 --memory 2Gi --timeout 120 \
  --set-secrets "OPENROUTER_API_KEY=es-openrouter-api-key:latest,ES_QDRANT_URL=es-qdrant-url:latest,ES_QDRANT_API_KEY=es-qdrant-api-key:latest,/secrets/api_keys.json=es-api-keys-json:latest" \
  --allow-unauthenticated --quiet

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
echo "== deployed: $URL"
echo "== healthz"; curl -s "$URL/healthz"; echo
echo "== unauthenticated /ask must be 401: $(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/ask" -H 'content-type: application/json' -d '{"question":"x"}')"
