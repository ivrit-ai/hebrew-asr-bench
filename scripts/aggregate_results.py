#!/usr/bin/env python3
"""Build a comparison table (Markdown and CSV) from the *_metrics.json files of scripts/gpu_eval.py.

    python scripts/aggregate_results.py                               # the full run, from the bucket
    python scripts/aggregate_results.py --source results/some-folder  # local files

Ranked by the mean WER over all the datasets; the leaderboard's mean covers only those marked active in
site/datasets.yaml. Models that lack a dataset another one has are listed last, without a rank. For a dry run it also estimates how long the full run takes.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_SOURCE = "gs://hebrew-asr-bench-dataset/asr-eval/results/full"


def read_metrics(source: str) -> list[dict]:
    if source.startswith("gs://"):
        gcloud = shutil.which("gcloud")
        if not gcloud:
            raise SystemExit("gcloud is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            # File names are unique per model, so they can share one folder.
            pattern = f"{source.rstrip('/')}/*/*_metrics.json"
            if subprocess.run([gcloud, "storage", "cp", "--quiet", pattern, tmp]).returncode:
                raise SystemExit(f"Could not download {pattern}")
            return read_metrics(tmp)
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(source).rglob("*_metrics.json"))]


def rank(runs: list[dict]) -> tuple[list[dict], list[str]]:
    labels = list(dict.fromkeys(label for run in runs for label in run["datasets"]))
    for run in runs:
        run["complete"] = set(run["datasets"]) == set(labels) and run["wer_mean"] is not None
    runs = sorted(runs, key=lambda r: (not r["complete"], r["wer_mean"] if r["wer_mean"] is not None else float("inf")))
    for position, run in enumerate(runs, 1):
        run["rank"] = position if run["complete"] else None
    return runs, labels


def estimated_full_s(run: dict) -> float:
    """Inference time for all clips, from each dataset's speed on the clips that were run."""
    return sum(d["rtf"] * d["full_audio_s"] for d in run["datasets"].values())


def table(runs: list[dict], labels: list[str]) -> tuple[list[str], list[list]]:
    header = ["rank", "name", "model", "wer_mean_%", *(f"wer_{label}_%" for label in labels), "wer_pooled_%",
              "cer_mean_%", "rtf", "inference_min", "wall_min", "peak_gpu_gb", "batch_size", "precision", "clips"]

    def percent(value):
        return "" if value is None else f"{100 * value:.2f}"

    rows = []
    for r in runs:
        memory = r.get("peak_gpu_memory_mb")
        rows.append([
            r["rank"] or "-", r["name"], r["model"], percent(r["wer_mean"]),
            *(percent(r["datasets"].get(label, {}).get("wer")) for label in labels),
            percent(r["wer_pooled"]), percent(r["cer_mean"]), f"{r['rtf']:.4f}",
            f"{r['total_inference_time_s'] / 60:.1f}", f"{r['wall_time_s'] / 60:.1f}",
            f"{memory / 1024:.1f}" if memory else "", r["batch_size"], r["precision"],
            sum(d["n_utterances"] for d in r["datasets"].values()),
        ])
    return header, rows


def markdown(runs: list[dict], header: list[str], rows: list[list]) -> str:
    lines = ["# ASR evaluation", ""]
    if any(r.get("limit") for r in runs):
        hours = sum(estimated_full_s(r) for r in runs) / 3600
        lines += ["**Dry run on a few clips: the WERs mean nothing.** Estimated inference time of the full run for the "
                  f"{len(runs)} models below: {hours:.1f} h, plus loading and downloads.", ""]
    lines += ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    lines += ["", "Ranked by the mean WER over datasets. RTF is inference time / audio time, so lower is faster; it depends "
              "on the batch size, and engines with batch size 1 transcribe one clip at a time. Wall time covers the last "
              "session only, if a run was resumed."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="gs:// or local folder that holds the model folders")
    parser.add_argument("--output", default="comparison", help="Output path without extension")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    runs = read_metrics(args.source)
    if not runs:
        raise SystemExit(f"No *_metrics.json under {args.source}")
    runs, labels = rank(runs)
    header, rows = table(runs, labels)
    text = markdown(runs, header, rows)
    Path(f"{args.output}.md").write_text(text, encoding="utf-8")
    with open(f"{args.output}.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(text)


if __name__ == "__main__":
    main()
