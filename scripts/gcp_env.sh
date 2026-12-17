# Settings shared by the GCP scripts; sourced, not run. Override any of them in the environment.
PROJECT_ID="${PROJECT_ID:-project-71583fab-5cd0-4bba-a6f}"
VM_NAME="${VM_NAME:-asr-eval-vm}"
# Tried in order until one has an L4 free.
ZONES="${ZONES:-us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b}"
BUCKET="${BUCKET:-hebrew-asr-bench-dataset}"
GCS_ROOT="${GCS_ROOT:-gs://$BUCKET/asr-eval}"   # data/ code/ results/full/ results/dry-run/

# On the VM
WORK_DIR="${WORK_DIR:-$HOME/asr-eval}"          # data/ results/
VENV_ROOT="${VENV_ROOT:-$HOME/venvs}"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
