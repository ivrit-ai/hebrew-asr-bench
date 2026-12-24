#!/usr/bin/env python3
"""Stage per-clip results for the public HF results repo, and optionally upload them.

    python publish_results.py --results-dir results --stage publish/          # stage only, no upload
    python publish_results.py --results-dir results --stage publish/ --push ivrit-ai/hebrew-asr-bench-results

Staged layout:
    predictions/<set>/<run>.csv|json   one model on one test set, one row per clip, WER recomputed with the current
                                       normalizer (as summarize.py does)
    predictions/<set>.csv              every model on one set: id, reference, then one column of output per run
    raw/<run>/<set>.csv, run.json      the run's CSVs as evaluate_model.py wrote them
    summary.json, models.yaml, pricing.yaml, manifest.json, README.md

The runs are those in summary.json (so not the ones models.yaml marks same_as); without a summary, every run directory.
"""

import argparse
import collections
import json
import shutil
import sys
from pathlib import Path

import pandas

import evaluate_model
import summarize

CLIP_COLUMNS = ["id", "reference", "prediction", "norm_reference", "norm_prediction", "wer", "substitutions",
                "deletions", "insertions", "ref_words", "audio_duration_s"]


def summary_runs(results_dir: Path) -> dict[str, dict] | None:
    path = results_dir / "summary.json"
    if not path.exists():
        return None
    runs = json.loads(path.read_text(encoding="utf-8")).get("runs")
    if runs is None:
        return None
    return {r["run"]: r for r in runs}


def model_info(run: str, meta: dict | None) -> dict:
    meta = meta or {}
    return {
        "run": run,
        "model": meta.get("model"),
        "name": meta.get("display_name") or meta.get("model") or run,
        "engine": meta.get("engine"),
        "category": meta.get("category"),
        "superseded": bool(meta.get("superseded", False)),
        "archived": bool(meta.get("archived", False)),
    }


def word_counts(ref: str, pred: str, normalizer) -> tuple[str, str, int, int, int, int]:
    """Normalized texts, S, D, I and reference words, counted as summarize.per_utterance_counts counts them."""
    import jiwer

    ref, pred = normalizer(str(ref)), normalizer(str(pred))
    if not ref.split():
        return ref, pred, 0, 0, len(pred.split()), 0
    out = jiwer.process_words(ref, pred)
    return ref, pred, out.substitutions, out.deletions, out.insertions, out.substitutions + out.deletions + out.hits


def wer_of(errors, ref_words) -> float | None:
    return errors / ref_words if ref_words else None


def clip_table(df: pandas.DataFrame, set_name: str, normalizer, clean: set[str] | None) -> pandas.DataFrame:
    """One row per clip: texts, recomputed counts and WER, and the extra references summarize.py scores this set on."""
    refs = df["reference_text"].fillna("").astype(str)
    preds = df["predicted_text"].fillna("").astype(str)
    rows = [word_counts(r, p, normalizer) for r, p in zip(refs, preds)]
    out = pandas.DataFrame(
        {
            "id": df["id"] if "id" in df else range(len(df)),
            "reference": refs,
            "prediction": preds,
            "norm_reference": [r[0] for r in rows],
            "norm_prediction": [r[1] for r in rows],
            "wer": [wer_of(s + d + i, n) for _, _, s, d, i, n in rows],
            "substitutions": [r[2] for r in rows],
            "deletions": [r[3] for r in rows],
            "insertions": [r[4] for r in rows],
            "ref_words": [r[5] for r in rows],
            "audio_duration_s": df["audio_duration"] if "audio_duration" in df else None,
        }
    )
    for name, column in summarize.SECOND_REFERENCES.items():
        if column in df:
            second = df[column].fillna("").astype(str)
            out[f"reference_{name}"] = second
            counts = (word_counts(r, p, normalizer) for r, p in zip(second, preds))
            out[f"wer_{name}"] = [wer_of(s + d + i, n) for _, _, s, d, i, n in counts]
    if set_name == "hanna" and "metadata_id" in df:
        try:
            digits = summarize.digit_references(df).fillna("").astype(str)
        except ValueError as exc:
            print(f"Warning: {set_name}: {exc}, so no reference_numbers column", file=sys.stderr)
        else:
            # As summarize.score_reference with an alternative: the fewer errors of the two spellings, over the words
            # of the original reference.
            out["reference_numbers"] = digits
            alt = [word_counts(r, p, normalizer) for r, p in zip(digits, preds)]
            out["wer_numbers"] = [
                wer_of(min(s + d + i, a[2] + a[3] + a[4]), n) for (_, _, s, d, i, n), a in zip(rows, alt)
            ]
    if clean and "metadata_path" in df:
        out["in_clean"] = summarize.clip_files(df).isin(clean).to_numpy()
    return out


def stage_predictions(results_dir: Path, stage: Path, runs: dict[str, dict | None]) -> dict:
    """predictions/<set>/<run>.csv|json and predictions/<set>.csv. Returns set -> list of runs."""
    normalizer = evaluate_model.HebrewTextNormalizer()
    clean = summarize.load_clean_clips()
    by_set: dict[str, list[tuple[str, pandas.DataFrame]]] = collections.defaultdict(list)
    for run, meta in runs.items():
        scored = set((meta or {}).get("datasets", {})) if meta else None
        for csv in sorted((results_dir / run).glob("*.csv")):
            if scored is not None and csv.stem not in scored:
                continue
            try:
                df = pandas.read_csv(csv)
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: skipping {csv}: {exc}", file=sys.stderr)
                continue
            if not {"reference_text", "predicted_text"} <= set(df.columns):
                print(f"Warning: skipping {csv}: no reference_text/predicted_text", file=sys.stderr)
                continue
            table = clip_table(df, csv.stem, normalizer, clean.get(csv.stem))
            out = stage / "predictions" / csv.stem / f"{run}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(out, index=False, encoding="utf-8")
            info = model_info(run, meta)
            total_errors = int((table["substitutions"] + table["deletions"] + table["insertions"]).sum())
            total_words = int(table["ref_words"].sum())
            payload = {
                "dataset": csv.stem,
                "model": info,
                "dataset_revision": (
                    str(df["dataset_revision"].iloc[0]) if "dataset_revision" in df and len(df) else None
                ),
                "metric": "WER (fraction): errors / reference words, after normalization",
                "wer": wer_of(total_errors, total_words),
                "clips": json.loads(table.to_json(orient="records", force_ascii=False)),
            }
            out.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                                                encoding="utf-8")
            by_set[csv.stem].append((run, table))

    for set_name, tables in by_set.items():
        wide = wide_table(set_name, tables)
        wide.to_csv(stage / "predictions" / f"{set_name}.csv", index=False, encoding="utf-8")
    return {s: [run for run, _ in tables] for s, tables in sorted(by_set.items())}


def wide_table(set_name: str, tables: list[tuple[str, pandas.DataFrame]]) -> pandas.DataFrame:
    """id, the reference (the most common one if runs disagree), in_clean if known, then one column per run."""
    ids = sorted(set().union(*(set(t["id"]) for _, t in tables)))
    refs: dict = collections.defaultdict(collections.Counter)
    clean: dict = {}
    for _, t in tables:
        for i, r in zip(t["id"], t["reference"]):
            refs[i][r] += 1
        if "in_clean" in t:
            clean.update(zip(t["id"], t["in_clean"]))
    disagree = sum(1 for c in refs.values() if len(c) > 1)
    if disagree:
        print(f"Warning: {set_name}: runs disagree on the reference of {disagree} clips; the wide file keeps the "
              "most common one", file=sys.stderr)
    wide = pandas.DataFrame({"id": ids, "reference": [refs[i].most_common(1)[0][0] for i in ids]})
    if clean:
        wide["in_clean"] = [clean.get(i) for i in ids]
    for run, t in tables:
        wide[run] = wide["id"].map(dict(zip(t["id"], t["prediction"])))
    return wide


def stage_results(results_dir: Path, stage: Path) -> dict:
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    known = summary_runs(results_dir)
    if known is None:
        runs = {p.name: None for p in sorted(results_dir.iterdir()) if p.is_dir()}
    else:
        runs = {name: meta for name, meta in sorted(known.items()) if (results_dir / name).is_dir()}

    manifest = {"runs": {}, "models": {}, "predictions": {}}
    for run in runs:
        run_dir = results_dir / run
        files = []
        for csv in sorted(run_dir.glob("*.csv")):
            try:
                pandas.read_csv(csv)
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: skipping {csv}: {exc}", file=sys.stderr)
                continue
            out = stage / "raw" / run / csv.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(csv, out)
            files.append(csv.stem)
        if files:
            if (run_dir / "run.json").exists():
                shutil.copy2(run_dir / "run.json", stage / "raw" / run / "run.json")
            manifest["runs"][run] = files
            manifest["models"][run] = model_info(run, runs[run])
    manifest["predictions"] = stage_predictions(results_dir, stage, runs)
    for name in ("summary.json", "models.yaml", "pricing.yaml"):
        if (results_dir / name).exists():
            shutil.copy2(results_dir / name, stage / name)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (stage / "README.md").write_text(dataset_card(sorted(manifest["predictions"])), encoding="utf-8")
    return manifest


def dataset_card(sets: list[str]) -> str:
    configs = "".join(
        f"- config_name: {s}\n  data_files:\n  - split: test\n    path: predictions/{s}/*.csv\n" for s in sets
    )
    return f"""---
license: cc-by-4.0
language: [he]
tags: [asr, hebrew, benchmark, leaderboard]
pretty_name: Hebrew ASR benchmark results
configs:
{configs}---
# Hebrew ASR benchmark results

Per-clip outputs behind the ivrit.ai Hebrew transcription leaderboard, https://leaderboard.ivrit.ai,
produced by [ivrit-ai/hebrew-asr-bench](https://github.com/ivrit-ai/hebrew-asr-bench). (The older leaderboard Space,
ivrit-ai/hebrew-transcription-leaderboard, now points to the new page.)

## Files

- `predictions/<set>/<run>.csv` and `.json`: one model on one test set, one row per clip: `id`, `reference`,
  `prediction`, both texts after normalization, `wer`, `substitutions`, `deletions`, `insertions`, `ref_words` and
  `audio_duration_s`. WER is recomputed with the benchmark's current normalizer, as on the leaderboard, so it can
  differ from the `wer` column of the raw files. Sets scored a second way have more columns: `in_clean` (FLEURS and
  Common Voice: the clips a manual review kept), `reference_polished` (huji_corpus), `reference_hebrew` (reversim) and
  `reference_numbers` (hanna, numbers as digits; `wer_numbers` counts the fewer errors of the two spellings).
  The JSON file also names the model, engine and dataset revision.
- `predictions/<set>.csv`: every model on one set: `id`, `reference`, then one column of output per run.
- `raw/<run>/<set>.csv` and `run.json`: the files as the harness wrote them, with timings and engine fields.
- `summary.json`: the leaderboard numbers (WER with a 95% bootstrap CI per set). `manifest.json` lists each run's
  model, display name, engine and category, and whether it is superseded or archived (no longer on the page).
- `models.yaml`, `pricing.yaml`: model names and categories, and list prices with their sources.

In the viewer, each set is a config whose rows are the clips of every model on it.

## Credits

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
    n_files = sum(len(v) for v in manifest["predictions"].values())
    print(f"Staged {len(manifest['runs'])} runs, {n_files} prediction files over {len(manifest['predictions'])} sets "
          f"in {stage}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=str(stage), repo_id=args.push, repo_type="dataset",
                          commit_message="Update benchmark results")
        print(f"Uploaded to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
