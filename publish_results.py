#!/usr/bin/env python3
"""Stage per-clip results for the public HF results repo, and optionally upload them.

    python publish_results.py --results-dir results --stage publish/          # build and check, no upload
    python publish_results.py --results-dir results --stage publish/ --push ivrit-ai/hebrew-asr-bench-results

The ivrit.ai test sets are private: their reference transcripts must never be published,
or the test set leaks. For those sets:
  * default: no per-clip file at all, only the aggregate WER (already in summary.json);
  * --private-outputs: per-clip model outputs, without references, error counts or metadata.
Every staged file is checked against these rules before anything is uploaded.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas

PRIVATE_HF_IDS = {"ivrit-ai/eval-whatsapp", "ivrit-ai/eval-d1"}
PRIVATE_LABELS = {"ivrit_ai_eval_whatsapp", "ivrit_ai_eval_d1"}

# Columns that may be published for a private set (with --private-outputs).
PRIVATE_ALLOWED = ["id", "predicted_text", "norm_predicted_text", "audio_duration", "transcription_time",
                   "model", "engine", "dataset", "dataset_split", "dataset_revision"]
# Never published for a private set, whatever the flags.
PRIVATE_FORBIDDEN_PREFIXES = ("reference_text", "norm_reference_text", "metadata_", "wer", "wil",
                              "substitutions", "deletions", "insertions", "hits")


def is_private(csv_path: Path, df: pandas.DataFrame | None = None) -> bool:
    if csv_path.stem in PRIVATE_LABELS:
        return True
    if df is not None and "dataset" in df and df["dataset"].astype(str).isin(PRIVATE_HF_IDS).any():
        return True
    return False


def private_view(df: pandas.DataFrame) -> pandas.DataFrame:
    cols = [c for c in PRIVATE_ALLOWED if c in df.columns]
    cols += [c for c in df.columns if c.startswith("engine_") and c not in cols]
    return df[cols]


def check_staged(stage: Path) -> None:
    """Refuse to continue if any staged file of a private set carries references, scores or metadata."""
    for csv in stage.rglob("*.csv"):
        df = pandas.read_csv(csv, nrows=5)
        if not is_private(csv, df):
            continue
        leaked = [c for c in df.columns if c.startswith(PRIVATE_FORBIDDEN_PREFIXES)]
        if leaked:
            raise SystemExit(f"Refusing to publish {csv}: private set with columns {leaked}")


def stage_results(results_dir: Path, stage: Path, private_outputs: bool) -> dict:
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    manifest = {"runs": {}}
    for run_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        files = {}
        for csv in sorted(run_dir.glob("*.csv")):
            try:
                df = pandas.read_csv(csv)
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: skipping {csv}: {exc}", file=sys.stderr)
                continue
            out = stage / run_dir.name / csv.name
            if is_private(csv, df):
                if not private_outputs:
                    files[csv.stem] = "aggregate only (private test set)"
                    continue
                df = private_view(df)
                files[csv.stem] = "model outputs only (private test set)"
            else:
                files[csv.stem] = "per-clip"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False, encoding="utf-8")
        if files:
            if (run_dir / "run.json").exists():
                (stage / run_dir.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_dir / "run.json", stage / run_dir.name / "run.json")
            manifest["runs"][run_dir.name] = files
    for name in ("summary.json", "models.yaml", "pricing.yaml"):
        if (results_dir / name).exists():
            shutil.copy2(results_dir / name, stage / name)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (stage / "README.md").write_text(DATASET_CARD, encoding="utf-8")
    check_staged(stage)
    return manifest


DATASET_CARD = """---
license: cc-by-4.0
language: [he]
tags: [asr, hebrew, benchmark, leaderboard]
---
# Hebrew ASR benchmark results

Per-clip outputs behind the [ivrit.ai Hebrew transcription leaderboard](https://huggingface.co/spaces/ivrit-ai/hebrew-transcription-leaderboard),
produced by [ivrit-ai/hebrew-asr-bench](https://github.com/ivrit-ai/hebrew-asr-bench).

- `<run>/<dataset>.csv`: one row per clip (reference, prediction, normalized texts, WER counts, timings).
- `<run>/run.json`: model, engine, date and the Hub revision of each dataset scored.
- `summary.json`: the leaderboard numbers (WER with 95% bootstrap CI per dataset).

The ivrit.ai test sets (`ivrit-ai/eval-d1`, `ivrit-ai/eval-whatsapp`) are private: their references are never
published here. See `manifest.json` for what each run includes.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--stage", default="publish")
    parser.add_argument("--private-outputs", action="store_true",
                        help="Include model outputs (no references) for the private ivrit.ai test sets")
    parser.add_argument("--push", metavar="REPO_ID", help="Upload the staged folder to this HF dataset repo")
    args = parser.parse_args()

    stage = Path(args.stage)
    manifest = stage_results(Path(args.results_dir), stage, args.private_outputs)
    print(f"Staged {len(manifest['runs'])} runs in {stage}; privacy check passed")

    if args.push:
        from huggingface_hub import HfApi

        HfApi().upload_folder(folder_path=str(stage), repo_id=args.push, repo_type="dataset",
                              commit_message="Update benchmark results")
        print(f"Uploaded to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
