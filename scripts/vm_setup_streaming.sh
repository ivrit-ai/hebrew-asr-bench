#!/usr/bin/env bash
# The environments for the real-time Whisper comparison (docs/streaming-whisper-plan.md, section 7): one per framework,
# each with the same faster-whisper and CTranslate2, the framework installed from git at a pinned commit, CPU torch
# (only VAD and helpers use it) and the CUDA 12 libraries CTranslate2 loads. Also downloads the two models at their
# pinned revisions, so runs can use HF_HUB_OFFLINE=1. Run on the VM from the repo folder after scripts/vm_setup.sh.
# Safe to run again.
#   scripts/vm_setup_streaming.sh [wl] [wlk] [rstt]     default: all three
# Then: source "$VENV_ROOT/streaming-wl/env.sh"
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh
export PATH="$HOME/.local/bin:$PATH"
[ $# -gt 0 ] || set -- wl wlk rstt

# Pinned upstreams (2026-12). Change them only together with the plan's table.
WL_COMMIT=eb72694a99bc6d401f4e5e8554330d236f74ed5d     # collabora/WhisperLive 0.11.0
WLK_COMMIT=d2fd9307a39c1327553c881a77efe6124ff28725    # QuentinFuxa/WhisperLiveKit
RSTT_COMMIT=0fc5ffbdbc70068e88009b69f536957b0efdb99d   # KoljaB/RealtimeSTT 1.2.0
# The same faster-whisper and CTranslate2 as the VM's local env, which made the leaderboard rows and the offline reference.
COMMON=("faster-whisper==1.2.1" "ctranslate2==4.9.4" "av<19" "numpy<2.5" psutil nvidia-ml-py)
CUDA12=(nvidia-cublas-cu12 nvidia-cudnn-cu12)
MODELS=("ivrit-ai/whisper-large-v3-turbo-ct2@72ad623a37947395efcc3933132353790e5a12f5"
        "ivrit-ai/whisper-large-v3-ct2@e9ed4a4a98d761b0f617d668303de2c514236c66")

make_env() {  # name, then extra pip arguments
    local name=$1; shift
    local venv="$VENV_ROOT/streaming-$name"
    log "Environment: streaming-$name"
    [ -x "$venv/bin/python" ] || uv venv -q --python 3.12 "$venv"
    uv pip install -q --python "$venv/bin/python" --torch-backend cpu --group core "${COMMON[@]}" "${CUDA12[@]}" "$@"
    local site libs
    site=$("$venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')
    libs=$(find "$site/nvidia" -maxdepth 2 -type d -name lib | paste -sd: -)
    cat > "$venv/env.sh" <<EOF
source "$venv/bin/activate"
export LD_LIBRARY_PATH="$libs\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
EOF
    uv pip freeze -q --python "$venv/bin/python" > "$WORK_DIR/results/packages-streaming-$name.txt"
}

for name in "$@"; do
    case $name in
        wl)  # setup.py pins faster-whisper 1.2.0 and pulls openvino/openai-whisper: install it alone, deps listed here
            make_env wl websockets tokenizers tqdm
            uv pip install -q --python "$VENV_ROOT/streaming-wl/bin/python" --no-deps \
                "whisper_live @ git+https://github.com/collabora/WhisperLive@$WL_COMMIT" ;;
        wlk)  # its own dependencies are compatible; onnxruntime gives the ONNX Silero VAC
            make_env wlk onnxruntime \
                "whisperlivekit @ git+https://github.com/QuentinFuxa/WhisperLiveKit@$WLK_COMMIT" ;;
        rstt)  # no PyAudio (no microphone), no Porcupine or openWakeWord (wake words are off)
            make_env rstt torchaudio webrtcvad-wheels "scipy==1.17.1" "websockets==16.0" websocket-client halo colorama \
                "silero-vad[onnx-cpu]>=6.2.1"
            uv pip install -q --python "$VENV_ROOT/streaming-rstt/bin/python" --no-deps \
                "RealtimeSTT @ git+https://github.com/KoljaB/RealtimeSTT@$RSTT_COMMIT" ;;
        *) die "unknown framework: $name (wl, wlk, rstt)" ;;
    esac
    "$VENV_ROOT/streaming-$name/bin/python" -c 'import ctranslate2; n = ctranslate2.get_cuda_device_count(); assert n, "CTranslate2 sees no GPU"; print("CTranslate2", ctranslate2.__version__, "GPUs:", n, sorted(ctranslate2.get_supported_compute_types("cuda")))'
done

log "Models at their pinned revisions"
for spec in "${MODELS[@]}"; do
    "$VENV_ROOT/streaming-$1/bin/python" -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], revision=sys.argv[2]))" "${spec%@*}" "${spec#*@}"
done
log "Streaming environments ready"
