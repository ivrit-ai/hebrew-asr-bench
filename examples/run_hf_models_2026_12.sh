#!/usr/bin/env bash
# run_bench.py commands for the Hugging Face models added in 2026-12 (see "Hugging Face models added 2026-12" in
# the README). Each model needs the dependency group in brackets, in its own environment; run one block per env.
# Gated models (portal-daf-yomi, Hebrish) need HF_TOKEN from an account granted access on the model page.
# DEVICE defaults to auto (GPU when available); set DEVICE=cpu to force CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-auto}"

status=0
run() {  # run <engine file> <model id> <output dir name>
    # run_bench.py exits 1 when a dataset is missing: still run the other models, and fail at the end.
    python run_bench.py --engine "engines/$1" --model "$2" --output-dir "results/$3" --device "$DEVICE" || status=1
}

case "${1:-}" in
    local)      # [local]
        run faster_whisper_engine.py showf/hebstt-he-v11-ct2 hebstt-he-v11-ct2
        run faster_whisper_engine.py Mighty1234/whisper-small-hebrew/ct2 mighty1234-whisper-small-hebrew
        ;;
    hf-new)     # [hf-new], gated
        run transformers_pipeline_engine.py portal-daf-yomi/whisper-large-v3-turbo portal-daf-yomi-whisper-turbo
        ;;
    nemo)       # [nemo], gated
        run nemo_engine.py Hebrish/Nemotron-Speech-Streaming-EN-0.6B-English-Hebrew-Codeswitching hebrish-nemotron-0.6b-codeswitch
        ;;
    kolstream)  # [kolstream]
        run kolstream_engine.py MaorB/embeddinggemma-2-asr-hebrew-english-streaming kolstream-embeddinggemma-2
        ;;
    *)
        echo "usage: $0 local|hf-new|nemo|kolstream" >&2
        exit 2
        ;;
esac
exit "$status"
