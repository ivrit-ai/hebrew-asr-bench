#!/usr/bin/env bash
# The environment for engines/tinyasr_engine.py and engines/tinyasr_rt_engine.py: TinyASR built from source at a
# pinned commit as a shared library (upstream builds only a static one), and a check on two seconds of silence.
# Works on the VM and on any Linux x86-64 with Python and a C linker; no GPU. Run from the repo folder. Safe to run again.
#   scripts/vm_setup_tinyasr.sh
# Then:  source "$VENV_ROOT/tinyasr/env.sh" and run run_bench.py (README).
# CC_LINKER names another linker driver, for a machine without cc.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# The commit of 2027-01-01. Its API version must match API_VERSION in engines/tinyasr_common.py.
TINYASR_COMMIT="${TINYASR_COMMIT:-caecfc07cc1ebc5cc13337642ae7641c56455a6d}"
venv="$VENV_ROOT/tinyasr"
src="$venv-src"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal

log "Environment: tinyasr"
[ -x "$venv/bin/python" ] || uv venv -q --python 3.12 "$venv"
uv pip install -q --python "$venv/bin/python" --torch-backend cpu --group core websockets

lib="$venv/libtinyasr-${TINYASR_COMMIT:0:8}.so"  # the commit in the name ends up in the results (engine_library)
if [ ! -f "$lib" ]; then
    log "Building TinyASR ${TINYASR_COMMIT:0:8}"
    [ -d "$src/.git" ] || git clone -q https://github.com/dkaraush/tinyasr.git "$src"
    git -C "$src" fetch -q origin
    git -C "$src" checkout -q "$TINYASR_COMMIT"
    (cd "$src" && CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="${CC_LINKER:-cc}" \
        cargo rustc --release --features c-api --crate-type cdylib)
    cp "$src/target/release/libtinyasr.so" "$lib"
fi
cat > "$venv/env.sh" <<EOF
source "$venv/bin/activate"
export TINYASR_LIB="$lib"
EOF

log "Check: the library loads the Hebrew model"
source "$venv/env.sh"
python - <<'PY'
import sys

import numpy as np

sys.path.insert(0, "engines")
import tinyasr_common

models = tinyasr_common.Models()
assert models.transcribe_file(np.zeros(32000, dtype="float32")) == []
print(models.details())
PY
log "tinyasr ready"
