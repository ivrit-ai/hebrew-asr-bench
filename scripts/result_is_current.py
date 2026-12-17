#!/usr/bin/env python3
"""Exit 0 if a *_metrics.json of gpu_eval.py covers exactly the datasets and revisions of the exported manifest, else 1.

    python scripts/result_is_current.py <name>_metrics.json data/manifest.json

run_all_evals.sh uses it to find finished models that lack a dataset added or changed since. Standard library only.
"""

import json
import sys
from pathlib import Path


def is_current(metrics: dict, manifest: dict) -> bool:
    scored = {label: d.get("revision") for label, d in metrics.get("datasets", {}).items()}
    return scored == {label: info["revision"] for label, info in manifest.items()}


if __name__ == "__main__":
    metrics, manifest = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:3])
    sys.exit(0 if is_current(metrics, manifest) else 1)
