#!/usr/bin/env python3
"""Export the suite's eval splits to one folder, so a GPU machine needs neither the full datasets nor access to them.

Writes <output>/<label>/ (datasets.save_to_disk, audio bytes as published) and <output>/manifest.json: per dataset the
Hub id, commit, split and text column, and every clip's duration, which gpu_eval.py sorts by.
"""

import argparse
import io
import json
import os
import shutil
import sys
from pathlib import Path

import datasets
import soundfile
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluate_model  # noqa: E402
import run_bench  # noqa: E402


def clip_seconds(audio: dict) -> float:
    return soundfile.info(io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]).duration


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--force", action="store_true", help="Export again even if the Hub commit is unchanged")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for ds_path, config, label in run_bench.DATASETS:
        hf_id, split, text_column = ds_path.split(":")
        revision = run_bench.dataset_revision(hf_id)
        if revision is None:
            raise SystemExit(f"Can't read {hf_id} on the Hub: check the connection and HF_TOKEN")
        if not args.force and manifest.get(label, {}).get("revision") == revision and (out / label).is_dir():
            print(f"{label}: already exported at {revision[:8]}")
            continue

        ds = evaluate_model.load_eval_dataset(hf_id, config, split, revision)
        durations = [round(clip_seconds(a), 3) for a in ds.cast_column("audio", datasets.Audio(decode=False))["audio"]]
        manifest.pop(label, None)
        shutil.rmtree(out / label, ignore_errors=True)
        ds.save_to_disk(str(out / label))
        manifest[label] = {
            "hf_id": hf_id,
            "config": config,
            "split": split,
            "text_column": text_column,
            "revision": revision,
            "durations_s": durations,
        }
        temp = manifest_path.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        os.replace(temp, manifest_path)
        print(f"{label}: {len(ds)} clips, {sum(durations) / 3600:.2f} h, {revision[:8]}")


if __name__ == "__main__":
    main()
