#!/usr/bin/env bash
# Prepare the VM: check the GPU, build one virtualenv per dependency group, copy the audio from the bucket.
# Run it on the VM from the repo folder. Safe to run again.
#   scripts/vm_setup.sh [model list ...]    default: scripts/gpu_models.txt
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh
[ $# -gt 0 ] || set -- scripts/gpu_models.txt
for file in "$@"; do [ -f "$file" ] || die "no such file: $file"; done

log "Waiting for the GPU driver"
for _ in $(seq 30); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
nvidia-smi || die "no working NVIDIA driver after 5 minutes; check: sudo journalctl -u google-startup-scripts"

log "System packages"
# python3-dev: Triton (used by NeMo) compiles a C helper against Python.h on first use.
sudo apt-get -o DPkg::Lock::Timeout=600 update -qq
sudo apt-get -o DPkg::Lock::Timeout=600 install -y -qq tmux ffmpeg libsndfile1 build-essential python3-dev curl >/dev/null

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

mkdir -p "$VENV_ROOT" "$WORK_DIR/data" "$WORK_DIR/results"
for group in $(awk '!/^#/ && NF {print $2}' "$@" | sort -u); do
    log "Environment: $group"
    venv="$VENV_ROOT/$group"
    [ -x "$venv/bin/python" ] || uv venv -q --python 3.12 "$venv"
    uv pip install -q --python "$venv/bin/python" --group core --group "$group"
    uv pip freeze -q --python "$venv/bin/python" > "$WORK_DIR/results/packages-$group.txt"
    "$venv/bin/python" -c 'import torch; assert torch.cuda.is_available(), "torch cannot use the GPU"; print("torch", torch.__version__, torch.cuda.get_device_name(0))'
done

# CTranslate2 (faster-whisper) is built for CUDA 12 and loads libcublas.so.12, but torch now installs CUDA 13
# libraries. Its own folder, so that nothing in the environment is replaced; run_all_evals.sh puts it on the path.
if [ -d "$VENV_ROOT/local" ]; then
    log "CUDA 12 cuBLAS for faster-whisper, and a test transcription"
    uv pip install -q --python "$VENV_ROOT/local/bin/python" --target "$VENV_ROOT/cuda12" nvidia-cublas-cu12
    LD_LIBRARY_PATH="$VENV_ROOT/cuda12/nvidia/cublas/lib" "$VENV_ROOT/local/bin/python" - <<'PY'
import faster_whisper
import numpy

model = faster_whisper.WhisperModel("tiny", device="cuda")
noise = numpy.random.default_rng(0).normal(0, 0.01, 16000 * 3).astype("float32")
list(model.transcribe(noise, language="he")[0])
print("faster-whisper works on the GPU")
PY
fi

# About 2 GB: the boot disk is enough, since reading it once keeps it in RAM (this machine type has no local SSD).
log "Audio"
gcloud storage rsync --recursive --delete-unmatched-destination-objects "$GCS_ROOT/data" "$WORK_DIR/data"
[ -f "$WORK_DIR/data/manifest.json" ] || die "no manifest.json in $GCS_ROOT/data; run scripts/upload_to_gcs.sh first"
find "$WORK_DIR/data" -type f -exec cat {} + > /dev/null
du -sh "$WORK_DIR/data"

[ -s "$HOME/.hf_token" ] || log "WARNING: no ~/.hf_token; gated models will fail (scripts/gcp_copy_token.sh)"
log "Setup done. Next: tmux new -s eval, then scripts/run_all_evals.sh --dry-run --no-shutdown"
