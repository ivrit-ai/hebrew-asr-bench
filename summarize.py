#!/usr/bin/env python3
"""Build results/summary.json, the file the leaderboard page reads, from per-run result CSVs.

Layout read:
    results/<run>/<dataset>.csv   evaluate_model.py output (run_bench.py --output-dir results/<run>)
    results/<run>/run.json        optional, written by run_bench.py: model, engine, date, dataset revisions
    results/models.yaml           category (open / commercial / audio-llm) per model id, without the @variant

WER is recomputed from the raw texts with HebrewTextNormalizer from evaluate_model.py, so every
run is scored with the same normalizer whatever version wrote the CSV. The 95% CI is a percentile
bootstrap over utterances (corpus WER of each resample).

Real-time runs also get latency percentiles per dataset, see timing_stats().

Runs of scripts/gpu_eval.py also get their speed and memory on the GPU, from <run>/<name>_metrics.json: see gpu_stats().

A dataset with a second reference column is scored against both references. The second score is listed as <dataset>_<name>:
text_polished (huji_corpus: without hesitations and cut-off words) as _polished, text_hebrew (reversim: English words in
Hebrew letters) as _hebrew.

FLEURS and Common Voice are also scored on the clips a manual review kept (scripts/clean_clips.tsv), as <dataset>_clean.
A CSV that lacks one of those clips gets no _clean score.

hanna has numbers, which its reference spells out and many models write as digits. It is also scored as hanna_numbers, where
each clip counts its better score against the reference in words and the one in digits (scripts/hanna_digits.tsv).
"""

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import inspect
import json
import sys
from pathlib import Path

import jiwer
import numpy as np
import pandas
import yaml

import evaluate_model

SCHEMA_VERSION = 1
CATEGORIES = {"open", "commercial", "audio-llm"}
# Engines that use this prompt variant when --model has no "@variant".
DEFAULT_VARIANT = "he"
# Shortest clip used for time to first text / first final text.
TIMING_MIN_CLIP_S = 10.0
# Second references, as evaluate_model.py names the dataset's text_polished and text_hebrew columns: name -> column.
SECOND_REFERENCES = {"polished": "metadata_text_polished", "hebrew": "metadata_text_hebrew"}
# Clips kept by a manual review, scored again as <dataset>_clean: scripts/build_clean_lists.py.
CLEAN_CLIPS = Path(__file__).resolve().parent / "scripts" / "clean_clips.tsv"
# Numbers of the hanna references written as digits: clip id, text as written, the same text in digits.
HANNA_DIGITS = Path(__file__).resolve().parent / "scripts" / "hanna_digits.tsv"
# A transcript of a clip at least this long, with under half the words of the reference, was probably cut off.
CUT_OFF_MIN_CLIP_S = 60.0
# Packages whose behaviour changes normalized text or WER.
SCORING_PACKAGES = ("openai-whisper", "hebrew", "jiwer")


def scoring_versions() -> dict:
    versions = {}
    for name in SCORING_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def normalizer_fingerprint() -> str:
    """Hash of the normalizer source and the versions of the packages it relies on,
    so the page can tell when scores stop being comparable."""
    source = "".join(
        inspect.getsource(obj)
        for obj in (
            evaluate_model.clean_some_unicode_from_text,
            evaluate_model.remove_niqqud,
            evaluate_model.HebrewTextNormalizer,
        )
    )
    source += json.dumps(scoring_versions(), sort_keys=True)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def per_utterance_counts(
    df: pandas.DataFrame, normalizer, reference: str = "reference_text"
) -> tuple[np.ndarray, np.ndarray]:
    """Errors (S + D + I) and reference word counts per utterance, after normalization."""
    errors, ref_words = [], []
    for ref, pred in zip(df[reference].fillna(""), df["predicted_text"].fillna("")):
        ref, pred = normalizer(str(ref)), normalizer(str(pred))
        if not ref.split():
            # jiwer rejects empty references; count every predicted word as an insertion.
            errors.append(len(pred.split()))
            ref_words.append(0)
            continue
        out = jiwer.process_words(ref, pred)
        errors.append(out.substitutions + out.deletions + out.insertions)
        ref_words.append(out.substitutions + out.deletions + out.hits)
    return np.asarray(errors, dtype=np.int64), np.asarray(ref_words, dtype=np.int64)


def bootstrap_ci(errors: np.ndarray, ref_words: np.ndarray, resamples: int, seed: int, level: float = 0.95):
    rng = np.random.default_rng(seed)
    n = len(errors)
    idx = rng.integers(0, n, size=(resamples, n))
    wers = errors[idx].sum(axis=1) / np.maximum(ref_words[idx].sum(axis=1), 1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(wers, [alpha, 1 - alpha])
    return float(lo), float(hi)


def percentiles(values: pandas.Series) -> dict:
    values = pandas.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return {"median": None, "p90": None, "n": 0}
    return {"median": round(float(values.median()), 4), "p90": round(float(values.quantile(0.9)), 4), "n": len(values)}


def timing_stats(df: pandas.DataFrame) -> dict | None:
    """Latency percentiles of a real-time run; None for other runs.

    Time to first text and to first final text use clips of at least TIMING_MIN_CLIP_S: on shorter ones the text may
    come only once the audio ends, so they would measure clip length. Both count from the start of speech in the clip.
    Finalize latency (end of audio to final transcript) is what a user waits for after speaking, so it is reported
    for short and long clips separately.
    """
    if "engine_ttft_s" not in df or "audio_duration" not in df:
        return None
    long_clip = df["audio_duration"] >= TIMING_MIN_CLIP_S
    # CSVs written before speech_start_s existed have no speech start: their first-text times are left out.
    speech_start = df["speech_start_s"] if "speech_start_s" in df else pandas.Series(np.nan, index=df.index)

    def column(name):
        return pandas.to_numeric(df[name], errors="coerce") if name in df else pandas.Series(np.nan, index=df.index)

    finalize = column("engine_finalize_latency_s")
    stats = {
        "min_clip_s": TIMING_MIN_CLIP_S,
        "speech_to_first_text_s": percentiles((column("engine_ttft_s") - speech_start)[long_clip]),
        "speech_to_first_final_s": percentiles((column("engine_time_to_first_final_s") - speech_start)[long_clip]),
        "finalize_latency_short_s": percentiles(finalize[~long_clip]),
        "finalize_latency_long_s": percentiles(finalize[long_clip]),
    }
    if "engine_token_latency_median_s" in df:
        # Local models (sherpa_onnx_rt_engine.py) also time each token and their own compute; percentiles over clips.
        stats["local"] = {
            "token_latency_median_s": percentiles(column("engine_token_latency_median_s")),
            "token_latency_p90_s": percentiles(column("engine_token_latency_p90_s")),
            "compute_rtf": percentiles(column("engine_compute_rtf")),
            "max_backlog_s": percentiles(column("engine_max_backlog_s")),
        }
    return stats


def device_info(df: pandas.DataFrame) -> dict | None:
    """What a local real-time run ran on, from its engine_device and engine_hardware columns; None for others."""
    if "engine_device" not in df or not len(df):
        return None
    hardware = df["engine_hardware"].dropna() if "engine_hardware" in df else pandas.Series(dtype=object)
    threads = pandas.to_numeric(df["engine_num_threads"], errors="coerce").dropna() if "engine_num_threads" in df else []
    return {
        "device": str(df["engine_device"].mode().iloc[0]),
        "hardware": str(hardware.mode().iloc[0]) if len(hardware) else None,
        "num_threads": int(threads.mode().iloc[0]) if len(threads) else None,
    }


def gpu_stats(run_dir: Path) -> dict | None:
    """Speed and memory of a scripts/gpu_eval.py run, from its <name>_metrics.json; None for other runs.

    gpu_eval.py writes that file last, so only a complete run has one. The speed is over the clips of every set, model
    load excluded. Peak memory depends on the batch size, which is why it is kept with it.
    """
    paths = sorted(run_dir.glob("*_metrics.json"))
    if not paths:
        return None
    if len(paths) > 1:
        print(f"Warning: {run_dir}: several *_metrics.json, so no GPU figures", file=sys.stderr)
        return None
    try:
        m = json.loads(paths[0].read_text(encoding="utf-8"))
        rtf = float(m["rtf"])
    except (ValueError, KeyError, TypeError) as exc:
        print(f"Warning: {paths[0]}: {exc!r}, so no GPU figures", file=sys.stderr)
        return None
    if not m.get("gpu") or rtf <= 0:
        return None
    return {
        "gpu": m["gpu"],
        "rtf": rtf,
        "batch_size": m.get("batch_size"),
        "precision": m.get("precision"),
        "peak_gpu_memory_mb": m.get("peak_gpu_memory_mb"),
        "model_load_time_s": m.get("model_load_time_s"),
        "audio_s": m.get("total_audio_s"),
        "n_datasets": len(m.get("datasets") or {}),
    }


def score_reference(
    df: pandas.DataFrame, normalizer, resamples: int, seed: int, reference: str, alternative: str | None = None
) -> dict:
    """WER against a reference column. With `alternative`, another spelling of the same words, each clip counts the fewer
    errors of the two, over the words of `reference`, so every run is divided by the same number of words."""
    errors, ref_words = per_utterance_counts(df, normalizer, reference)
    if alternative:
        errors = np.minimum(errors, per_utterance_counts(df, normalizer, alternative)[0])
    if ref_words.sum() == 0:
        raise ValueError(f"no reference words in {reference}")
    lo, hi = bootstrap_ci(errors, ref_words, resamples, seed)
    return {
        "wer": float(errors.sum() / ref_words.sum()),
        "ci95": [lo, hi],
        "n_utterances": int(len(df)),
        "n_ref_words": int(ref_words.sum()),
    }


def cut_off_clips(df: pandas.DataFrame) -> list[int]:
    """Ids of long clips whose transcript is far too short: a model's length limit looks like a plain bad WER."""
    if "audio_duration" not in df or "id" not in df:
        return []
    ref_words = df["reference_text"].fillna("").astype(str).str.split().str.len()
    pred_words = df["predicted_text"].fillna("").astype(str).str.split().str.len()
    return [int(i) for i in df["id"][(df["audio_duration"] >= CUT_OFF_MIN_CLIP_S) & (pred_words < ref_words / 2)]]


def load_clean_clips(path: Path = CLEAN_CLIPS) -> dict[str, set[str]]:
    """Dataset label -> audio file names of the kept clips."""
    if not path.exists():
        return {}
    kept: dict[str, set[str]] = {}
    for row in pandas.read_csv(path, sep="\t", dtype=str).itertuples():
        if row.decision == "keep":
            kept.setdefault(row.dataset, set()).add(row.file)
    return kept


def clip_files(df: pandas.DataFrame) -> pandas.Series:
    """Audio file name of each row; metadata_path may be a full path from the machine that ran it."""
    return df["metadata_path"].astype(str).str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]


def clean_subset(df: pandas.DataFrame, kept: set[str], path: Path) -> pandas.DataFrame | None:
    """The rows of the kept clips, or None (with a warning) if the CSV lacks any of them."""
    if "metadata_path" not in df:
        print(f"Warning: {path}: no metadata_path column, so no _clean score", file=sys.stderr)
        return None
    files = clip_files(df)
    missing = kept - set(files)
    if missing:
        print(f"Warning: {path}: {len(missing)} of the {len(kept)} kept clips are missing, so no _clean score",
              file=sys.stderr)
        return None
    return df[files.isin(kept)]


def digit_references(df: pandas.DataFrame, path: Path = HANNA_DIGITS) -> pandas.Series:
    """The hanna references with their numbers as digits. Raises ValueError if a listed clip or text is not there."""
    references = dict(zip(df["metadata_id"].astype(str), df["reference_text"].fillna("")))
    for row in pandas.read_csv(path, sep="\t", dtype=str).itertuples():
        if row.written not in references.get(row.id, ""):
            raise ValueError(f"{row.id}: no {row.written!r} to write in digits")
        references[row.id] = references[row.id].replace(row.written, row.digits)
    return df["metadata_id"].astype(str).map(references)


def score_csv(path: Path, normalizer, resamples: int, seed: int, clean: set[str] | None = None) -> dict:
    df = pandas.read_csv(path)
    scores = score_reference(df, normalizer, resamples, seed, "reference_text")
    second = {
        name: score_reference(df, normalizer, resamples, seed, column)
        for name, column in SECOND_REFERENCES.items()
        if column in df
    }
    if clean and (subset := clean_subset(df, clean, path)) is not None:
        second["clean"] = score_reference(subset, normalizer, resamples, seed, "reference_text")
    if path.stem == "hanna" and "metadata_id" in df:
        try:
            digits = df.assign(_digits=digit_references(df))
            second["numbers"] = score_reference(digits, normalizer, resamples, seed, "reference_text", "_digits")
        except ValueError as exc:
            print(f"Warning: {path}: {exc}, so no hanna_numbers score", file=sys.stderr)
    if cut_off := cut_off_clips(df):
        print(f"Warning: {path}: transcripts under half the reference's length, cut off? ids {cut_off}", file=sys.stderr)
    return {
        **scores,
        "timing": timing_stats(df),
        "_device": device_info(df),
        "_second": second,
        "_model": df["model"].iloc[0] if "model" in df and len(df) else None,
        "_engine": df["engine"].iloc[0] if "engine" in df and len(df) else None,
        "_dataset": df["dataset"].iloc[0] if "dataset" in df and len(df) else None,
        "_split": df["dataset_split"].iloc[0] if "dataset_split" in df and len(df) else None,
    }


def lookup_model(registry: dict, base: str, engine: str | None) -> dict:
    """Registry entry for a model id. A key "<engine file>::<model id>" wins over the bare id, so the same id
    can be listed once per engine (e.g. batch and real-time). An entry with an `engine` field only matches runs
    of that engine, since generic ids such as "enhanced" or "batch" exist at more than one vendor."""
    if engine and f"{engine}::{base}" in registry:
        return registry[f"{engine}::{base}"] or {}
    entry = registry.get(base) or {}
    if entry.get("engine") and engine and entry["engine"] != engine:
        return {}
    return entry


def split_variant(model: str) -> tuple[str, str | None]:
    base, _, variant = model.partition("@")
    return base, (variant or None)


def summarize_run(
    run_dir: Path, registry: dict, normalizer, resamples: int, seed: int, clean: dict[str, set[str]] | None = None
) -> dict | None:
    csvs = sorted(run_dir.glob("*.csv"))
    if not csvs:
        return None
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").exists() else {}
    dataset_meta = meta.get("datasets", {})

    datasets = {}
    devices = []
    csv_models, csv_engines = set(), set()
    for csv in csvs:
        try:
            scored = score_csv(csv, normalizer, resamples, seed, (clean or {}).get(csv.stem))
        except Exception as exc:  # empty, truncated or unrelated CSV: skip it, keep the rest of the summary
            print(f"Warning: skipping {csv}: {exc}", file=sys.stderr)
            continue
        if scored["_model"] is not None:
            csv_models.add(str(scored["_model"]))
        if scored["_engine"] is not None:
            csv_engines.add(Path(str(scored["_engine"]).replace("\\", "/")).name)
        if scored["_device"]:
            workers = ((dataset_meta.get(csv.stem) or {}).get("run") or {}).get("workers")
            devices.append({**scored["_device"], "streams": workers})
        info = dataset_meta.get(csv.stem, {})
        datasets[csv.stem] = {
            "wer": scored["wer"],
            "ci95": scored["ci95"],
            "n_utterances": scored["n_utterances"],
            "n_ref_words": scored["n_ref_words"],
            "timing": scored["timing"],
            "hf_id": info.get("hf_id", scored["_dataset"]),
            "config": info.get("config"),
            "split": info.get("split", scored["_split"]),
            "revision": info.get("revision"),
            "date": info.get("date"),
        }
        for name, scores in scored["_second"].items():
            # The same transcripts, so the latency is not repeated.
            datasets[f"{csv.stem}_{name}"] = {**datasets[csv.stem], **scores, "timing": None}

    if not datasets:
        print(f"Warning: skipping {run_dir}: no usable CSV", file=sys.stderr)
        return None
    # The CSVs are the scores, so their own model column wins over run.json.
    if len(csv_models) > 1:
        print(f"Warning: skipping {run_dir}: CSVs from several models {sorted(csv_models)}", file=sys.stderr)
        return None
    model = next(iter(csv_models), None) or meta.get("model")
    if model is None:
        print(f"Warning: skipping {run_dir}: model unknown (no run.json and no 'model' column)", file=sys.stderr)
        return None
    if meta.get("model") and meta["model"] != model:
        print(f"Warning: {run_dir}: run.json says {meta['model']!r} but the CSVs say {model!r}", file=sys.stderr)
    engine = next(iter(sorted(csv_engines)), None) or meta.get("engine")
    engine = Path(engine).name if engine else None

    base, variant = split_variant(str(model))
    entry = lookup_model(registry, base, engine)
    if entry.get("same_as"):
        print(f"Skipping {run_dir}: {base!r} returned the output of {entry['same_as']!r}, see models.yaml", file=sys.stderr)
        return None
    category = entry.get("category", "unknown")
    if category not in CATEGORIES:
        print(f"Warning: {base!r} ({engine}) has category {category!r}; add it to models.yaml", file=sys.stderr)
    if category == "audio-llm" and variant is None:
        variant = DEFAULT_VARIANT  # what the engine sends when no @variant is given

    return {
        "run": run_dir.name,
        "model": str(model),
        "base_model": base,
        "display_name": entry.get("display_name", base),
        "prompt_variant": variant,
        "engine": engine,
        "category": category,
        "superseded": bool(entry.get("superseded")),
        "archived": bool(entry.get("archived")),
        "url": entry.get("url"),
        "date": meta.get("date") or max((d["date"] for d in datasets.values() if d.get("date")), default=None),
        "gpu": gpu_stats(run_dir),
        "device": run_device(run_dir, devices),
        "datasets": datasets,
    }


def run_device(run_dir: Path, devices: list[dict]) -> dict | None:
    """The device block of a local real-time run: what its sets ran on, and with how many streams at once."""
    if not devices:
        return None
    kinds = {(d["device"], d["hardware"]) for d in devices}
    if len(kinds) > 1:
        print(f"Warning: {run_dir}: sets ran on different devices {sorted(map(str, kinds))}", file=sys.stderr)
    streams = sorted({d["streams"] for d in devices if d["streams"] is not None})
    return {**devices[0], "streams": streams[0] if len(streams) == 1 else streams or None}


def aggregate_variants(runs: list[dict]) -> list[dict]:
    """Mean and range over prompt variants of the same model (audio-LLM protocol)."""
    latest: dict[tuple[str, str], dict] = {}
    for run in runs:
        if run["prompt_variant"] is None:
            continue
        key = (run["base_model"], run["prompt_variant"])
        if key in latest:
            print(f"Warning: {key[0]}@{key[1]} has several runs; the aggregate uses the latest", file=sys.stderr)
        if key not in latest or (run["date"] or "", run["run"]) > (latest[key]["date"] or "", latest[key]["run"]):
            latest[key] = run
    groups: dict[str, list[dict]] = {}
    for (base, _), run in sorted(latest.items()):
        groups.setdefault(base, []).append(run)

    aggregates = []
    for base, members in sorted(groups.items()):
        names = sorted({d for m in members for d in m["datasets"]})
        datasets = {}
        for name in names:
            wers = [m["datasets"][name]["wer"] for m in members if name in m["datasets"]]
            datasets[name] = {
                "wer_mean": float(np.mean(wers)),
                "wer_min": float(min(wers)),
                "wer_max": float(max(wers)),
                "n_variants": len(wers),
            }
        aggregates.append(
            {
                "base_model": base,
                "display_name": members[0]["display_name"],
                "category": members[0]["category"],
                "superseded": members[0]["superseded"],
                "archived": members[0]["archived"],
                "url": members[0]["url"],
                "engine": members[0]["engine"],
                "variants": sorted(m["prompt_variant"] for m in members),
                "runs": sorted(m["run"] for m in members),
                "datasets": datasets,
            }
        )
    return aggregates


def build_summary(results_dir: Path, registry_path: Path | None, resamples: int = 1000, seed: int = 0) -> dict:
    registry = {}
    if registry_path and registry_path.exists():
        registry = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}

    normalizer = evaluate_model.HebrewTextNormalizer()
    clean = load_clean_clips()
    runs = []
    for run_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        run = summarize_run(run_dir, registry, normalizer, resamples, seed, clean)
        if run:
            runs.append(run)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "normalizer_sha": normalizer_fingerprint(),
        "scoring_packages": scoring_versions(),
        "bootstrap": {"resamples": resamples, "level": 0.95, "seed": seed, "unit": "utterance"},
        "runs": runs,
        "aggregates": aggregate_variants(runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--models", default=None, help="Model registry (default: <results-dir>/models.yaml)")
    parser.add_argument("--output", default=None, help="Default: <results-dir>/summary.json")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary = build_summary(
        results_dir, Path(args.models) if args.models else results_dir / "models.yaml", args.resamples, args.seed
    )
    output = Path(args.output) if args.output else results_dir / "summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}: {len(summary['runs'])} runs, {len(summary['aggregates'])} multi-variant models")


if __name__ == "__main__":
    main()
