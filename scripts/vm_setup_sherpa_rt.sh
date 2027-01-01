#!/usr/bin/env bash
# The environment for engines/sherpa_onnx_rt_engine.py on the VM: the CUDA build of sherpa-onnx, the CUDA 12 runtime
# libraries it loads, and a check that the recognizer really runs on the GPU (onnxruntime falls back to the CPU with
# only a warning). Run after scripts/vm_setup.sh, from the repo folder. Safe to run again.
#   scripts/vm_setup_sherpa_rt.sh
# Then, in tmux:  source "$VENV_ROOT/sherpa-rt/env.sh" and run scripts/zipformer_rt_sweep.py (README).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh
export PATH="$HOME/.local/bin:$PATH"

# Wheels listed at https://k2-fsa.github.io/sherpa/onnx/cuda.html; the same version as the CPU wheel from PyPI.
SHERPA_VERSION="${SHERPA_VERSION:-2.0.4+cuda12.cudnn9.onnxruntime1.32.0}"
venv="$VENV_ROOT/sherpa-rt"

log "Environment: sherpa-rt (sherpa-onnx $SHERPA_VERSION)"
[ -x "$venv/bin/python" ] || uv venv -q --python 3.12 "$venv"
uv pip install -q --python "$venv/bin/python" --torch-backend cpu --group core psutil tabulate websockets onnxruntime
uv pip install -q --python "$venv/bin/python" "sherpa-onnx==$SHERPA_VERSION" -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
uv pip install -q --python "$venv/bin/python" nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 \
    nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cuda-nvrtc-cu12

site=$("$venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')
libs=$(find "$site/nvidia" -maxdepth 2 -type d -name lib | paste -sd: -)
cat > "$venv/env.sh" <<EOF
source "$venv/bin/activate"
export LD_LIBRARY_PATH="$libs\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
EOF
uv pip freeze -q --python "$venv/bin/python" > "$WORK_DIR/results/packages-sherpa-rt.txt"

log "Check: the recognizer runs on the GPU"
source "$venv/env.sh"
python - <<'PY'
import importlib.util, os, subprocess
import numpy as np

spec = importlib.util.spec_from_file_location("rt", "engines/sherpa_onnx_rt_engine.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
transcribe = rt.create_app(device="cuda")  # loads and warms up one recognizer
noise = np.random.default_rng(0).normal(0, 0.01, 16000 * 2).astype("float32")
transcribe([{"audio": {"array": noise, "sampling_rate": 16000}}])
apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout
assert str(os.getpid()) in apps, f"this process is not on the GPU, so onnxruntime fell back to the CPU:\n{apps}"
print("sherpa-onnx runs on", rt.hardware_name("cuda", 0))
PY
log "sherpa-rt ready"
