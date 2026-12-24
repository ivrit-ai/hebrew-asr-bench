#!/usr/bin/env bash
# Copy only HF_TOKEN from .env to ~/.hf_token on the VM; the paid API keys in .env stay here.
#   ZONE=us-central1-a scripts/gcp_copy_token.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh
[ -n "${ZONE:-}" ] || die "set ZONE to the VM's zone (gcp_create_vm.sh prints it)"

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
(umask 077; sed -n 's/^HF_TOKEN=//p' .env | head -1 | tr -d "\"'\r\n " > "$tmp/hf_token")
[ -s "$tmp/hf_token" ] || die "no HF_TOKEN in .env"
cd "$tmp"  # a relative path: scp on Windows reads "C:" as a host name
gcloud compute scp hf_token "$VM_NAME:.hf_token" --project="$PROJECT_ID" --zone="$ZONE"
gcloud compute ssh "$VM_NAME" --project="$PROJECT_ID" --zone="$ZONE" --command='chmod 600 ~/.hf_token'
log "HF_TOKEN copied to $VM_NAME:~/.hf_token"
