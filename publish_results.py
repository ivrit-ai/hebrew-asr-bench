#!/usr/bin/env python3
"""Stage per-clip results for the public HF results repo, and optionally upload them.

    python publish_results.py --results-dir results --stage publish/          # stage only, no upload
    python publish_results.py --results-dir results --stage publish/ --push ivrit-ai/hebrew-asr-bench-results
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas


def stage_results(results_dir: Path, stage: Path) -> dict:
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    manifest = {"runs": {}}
    for run_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        files = []
        for csv in sorted(run_dir.glob("*.csv")):
            try:
                pandas.read_csv(csv)
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: skipping {csv}: {exc}", file=sys.stderr)
                continue
            out = stage / run_dir.name / csv.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(csv, out)
            files.append(csv.stem)
        if files:
            if (run_dir / "run.json").exists():
                shutil.copy2(run_dir / "run.json", stage / run_dir.name / "run.json")
            manifest["runs"][run_dir.name] = files
    for name in ("summary.json", "models.yaml", "pricing.yaml"):
        if (results_dir / name).exists():
            shutil.copy2(results_dir / name, stage / name)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (stage / "README.md").write_text(DATASET_CARD, encoding="utf-8")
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

See `manifest.json` for the datasets each run includes.

The reference texts in `huji_corpus.csv` come from the HUJI Corpus of Spoken Hebrew. For their license see the corpus
license on the website: https://huji-corpus.huji.ac.il

The reference texts in `reversim.csv` come from the podcast Reversim (https://www.reversim.com), used with permission.
They were transcribed by Ofer Forer.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--stage", default="publish")
    parser.add_argument("--push", metavar="REPO_ID", help="Upload the staged folder to this HF dataset repo")
    args = parser.parse_args()

    stage = Path(args.stage)
    manifest = stage_results(Path(args.results_dir), stage)
    print(f"Staged {len(manifest['runs'])} runs in {stage}")

    if args.push:
        from huggingface_hub import HfApi

        HfApi().upload_folder(folder_path=str(stage), repo_id=args.push, repo_type="dataset",
                              commit_message="Update benchmark results")
        print(f"Uploaded to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
