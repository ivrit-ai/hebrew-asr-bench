#!/usr/bin/env bash
# Upload the eval audio and this checkout's code to the bucket. Run it on your own machine, before vm_setup.sh.
#   PYTHON=<venv python> scripts/upload_to_gcs.sh [--code-only]
# The audio comes from the local Hugging Face cache (downloaded if missing): only the splits that are scored.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh
PYTHON="${PYTHON:-python}"
EXPORT_DIR="${EXPORT_DIR:-$HOME/.cache/hebrew-asr-bench/eval-data}"  # outside the (synced) checkout

if [ "${1:-}" != "--code-only" ]; then
    "$PYTHON" scripts/export_datasets.py --output "$EXPORT_DIR"
    log "Uploading audio to $GCS_ROOT/data"
    gcloud storage rsync --recursive --delete-unmatched-destination-objects "$EXPORT_DIR" "$GCS_ROOT/data"
fi

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# Tracked files plus new ones that are not ignored, so .env is never included. No results: the VM makes its own.
git ls-files -z --cached --others --exclude-standard -- . ':!results' ':!site' > "$tmp/files"
git ls-files -z -- results/models.yaml >> "$tmp/files"
modified=false; [ -z "$(git status --porcelain --untracked-files=no)" ] || modified=true
printf '{"commit": "%s", "modified": %s}\n' "$(git rev-parse HEAD)" "$modified" > "$tmp/code_version.json"
tar --null -T "$tmp/files" -cf "$tmp/repo.tar"
tar -rf "$tmp/repo.tar" -C "$tmp" code_version.json
if tar -tf "$tmp/repo.tar" | grep -qE '(^|/)\.env$'; then die ".env would be uploaded; stopping"; fi
gzip "$tmp/repo.tar"
gcloud storage cp "$tmp/repo.tar.gz" "$GCS_ROOT/code/repo.tar.gz"
log "Uploaded code to $GCS_ROOT/code/repo.tar.gz"
