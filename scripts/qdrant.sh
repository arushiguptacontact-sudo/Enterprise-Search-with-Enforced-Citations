#!/usr/bin/env bash
# Run Qdrant natively (no Docker). Downloads the official release binary on first use.
#   scripts/qdrant.sh            # start on :6333 (REST) / :6334 (gRPC), storage in ./.qdrant-server
set -euo pipefail
VERSION="${QDRANT_VERSION:-v1.20.3}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/bin/qdrant"

if [[ ! -x "$BIN" ]]; then
  arch="$(uname -m)"; [[ "$arch" == "arm64" ]] && arch="aarch64"
  asset="qdrant-${arch}-apple-darwin.tar.gz"
  mkdir -p "$ROOT/bin" && tmp="$(mktemp -d)"
  echo "Downloading $asset ($VERSION) from github.com/qdrant/qdrant releases"
  gh release download "$VERSION" -R qdrant/qdrant -p "$asset" -D "$tmp"
  tar -xzf "$tmp/$asset" -C "$tmp" && mv "$tmp/qdrant" "$BIN" && chmod +x "$BIN"
  rm -rf "$tmp"
fi

mkdir -p "$ROOT/.qdrant-server"
cd "$ROOT/.qdrant-server"
export QDRANT__STORAGE__STORAGE_PATH="$ROOT/.qdrant-server/storage"
export QDRANT__STORAGE__SNAPSHOTS_PATH="$ROOT/.qdrant-server/snapshots"
export QDRANT__TELEMETRY_DISABLED=true
# Bind to localhost only by default; override with QDRANT_HOST to expose deliberately.
export QDRANT__SERVICE__HOST="${QDRANT_HOST:-127.0.0.1}"

# Enforce the same API key the app uses (ES_QDRANT_API_KEY from env or .env). The value is
# read without being echoed. With no key set, the server runs unauthenticated (localhost only).
key="${ES_QDRANT_API_KEY:-}"
if [[ -z "$key" && -f "$ROOT/.env" ]]; then
  key="$(grep -E '^ES_QDRANT_API_KEY=' "$ROOT/.env" | tail -1 | cut -d= -f2- | tr -d '"'"'"' ')"
fi
if [[ -n "$key" ]]; then
  export QDRANT__SERVICE__API_KEY="$key"
  echo "Qdrant: API key auth enabled"
else
  echo "Qdrant: no API key set; unauthenticated, bound to $QDRANT__SERVICE__HOST"
fi
unset key
exec "$BIN"
