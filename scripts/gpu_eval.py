#!/usr/bin/env python3
"""Evaluate one local model on the exported eval sets (scripts/export_datasets.py), on one GPU.

Same engines, scoring and CSV format as evaluate_model.py, so the output folder also works with summarize.py. Adds:
clips sorted by duration and batched, audio decoded ahead by a multi-worker DataLoader, CER, RTF and peak GPU memory.

Writes to <output>/:
    <name>_metrics.json       summary; written last, so it exists only for a complete run
    <name>_predictions.jsonl  one line per clip
    <dataset>.csv, run.json, machine.json   as run_bench.py writes them

Run the same command again to resume: finished datasets are reused and the interrupted one continues.

Batching only speeds up engines that batch (nemo, transformers_pipeline). Precision defaults to "native", what each
engine uses for the leaderboard; another value can change the transcripts and is recorded in the results.
"""

import argparse
import datetime
import gc
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import datasets
import jiwer
import pandas
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import evaluate_model  # noqa: E402
import run_bench  # noqa: E402
import summarize  # noqa: E402

# Engines whose create_app honours `precision`. The others would silently ignore it.
PRECISION_ENGINES = {"faster_whisper_engine.py", "transformers_pipeline_engine.py", "nemo_engine.py"}


class ClipDataset(torch.utils.data.Dataset):
    """Decodes clips in the DataLoader workers. Resampling stays in the engines, as each has its own."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return i, self.ds[i]


def as_batch(items):
    return [i for i, _ in items], [entry for _, entry in items]


def pick_sample(durations, n):
    """Indices of n clips spread evenly over the duration range, shortest and longest included."""
    order = sorted(range(len(durations)), key=lambda i: durations[i])
    if n >= len(order):
        return order
    if n <= 1:
        return order[-1:][:n]
    return [order[round(k * (len(order) - 1) / (n - 1))] for k in range(n)]


def make_batches(indices, durations, batch_size, max_batch_seconds):
    """Batches of clips of similar length, longest first so that running out of memory shows up early.
    A batch's padded length (clips x longest clip) stays within max_batch_seconds; a longer clip goes alone."""
    batches, current = [], []
    for i in sorted(indices, key=lambda i: -durations[i]):
        # Sorted, so the first clip of a batch is its longest.
        if current and (len(current) >= batch_size or (len(current) + 1) * durations[current[0]] > max_batch_seconds):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def split_on_oom(transcribe):
    """transcribe, but a batch that does not fit in GPU memory is retried in halves. One clip that fails is an error."""

    def run(entries):
        try:
            return transcribe(entries)
        except Exception as exc:
            if not is_oom(exc) or len(entries) == 1:
                raise
        # Outside the except block: the traceback keeps the failed batch's tensors alive.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        half = len(entries) // 2
        print(f"Out of GPU memory with {len(entries)} clips; retrying in halves", flush=True)
        return run(entries[:half]) + run(entries[half:])

    return run


class GpuMemoryMonitor:
    """Peak memory used on the GPU, polled from nvidia-smi: torch does not see what CTranslate2 allocates.
    It covers the whole GPU, so it is the model's own use only while nothing else runs there."""

    def __init__(self, interval=1.0):
        self.interval = interval
        self.peak_mb = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _read(self):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        return int(out.strip().splitlines()[0])

    def _poll(self):
        while not self._stop.is_set():
            try:
                self.peak_mb = max(self.peak_mb or 0, self._read())
            except FileNotFoundError:
                return  # no NVIDIA driver here
            except Exception:
                pass  # a missed reading is not worth failing the run
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=30)


def character_errors(reference, prediction):
    """(errors, reference characters) of normalized texts."""
    if not reference.strip():
        return len(prediction.strip()), 0
    out = jiwer.process_characters(reference, prediction)
    return out.substitutions + out.deletions + out.insertions, out.substitutions + out.deletions + out.hits


def rate(errors, total):
    return errors / total if total else None


def score(df, normalizer):
    """Corpus WER (as in summarize.py), CER and speed of one dataset's rows."""
    errors, words = summarize.per_utterance_counts(df, normalizer)
    chars = [character_errors(normalizer(str(r)), normalizer(str(p)))
             for r, p in zip(df["reference_text"].fillna(""), df["predicted_text"].fillna(""))]
    audio_s, inference_s = float(df["audio_duration"].sum()), float(df["transcription_time"].sum())
    return {
        "n_utterances": len(df),
        "word_errors": int(errors.sum()),
        "ref_words": int(words.sum()),
        "wer": rate(int(errors.sum()), int(words.sum())),
        "char_errors": sum(c[0] for c in chars),
        "ref_chars": sum(c[1] for c in chars),
        "cer": rate(sum(c[0] for c in chars), sum(c[1] for c in chars)),
        "audio_s": round(audio_s, 2),
        "inference_time_s": round(inference_s, 3),
        "rtf": rate(inference_s, audio_s),
    }


def combine(per_dataset):
    """Overall numbers. wer_mean is the plain mean over every dataset. The leaderboard ranks by the same mean, but only over
    the sets marked active in site/datasets.yaml. The pooled WER is dominated by the two sets with thousands of short clips."""
    sets = list(per_dataset.values())

    def total(key):
        return sum(s[key] for s in sets)

    def mean(key):
        values = [s[key] for s in sets if s[key] is not None]
        return sum(values) / len(values) if values else None

    return {
        "wer_mean": mean("wer"),
        "cer_mean": mean("cer"),
        "wer_pooled": rate(total("word_errors"), total("ref_words")),
        "cer_pooled": rate(total("char_errors"), total("ref_chars")),
        "total_audio_s": round(total("audio_s"), 2),
        "total_inference_time_s": round(total("inference_time_s"), 3),
        "rtf": rate(total("inference_time_s"), total("audio_s")),
    }


def code_version():
    """The uploaded code has no .git: upload_to_gcs.sh records the commit in code_version.json."""
    path = REPO_ROOT / "code_version.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else run_bench.code_version()


def write_json(path, data):
    temp = Path(f"{path}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_transcribe(engine_path, model, device, precision):
    spec = importlib.util.spec_from_file_location("engine", engine_path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    kwargs = {} if precision == "native" else {"precision": precision}
    return engine.create_app(model_path=model, device=device, **kwargs)


def evaluate_dataset(transcribe, ds, durations, indices, text_column, partial, args):
    """Transcribe the clips in `indices` that `partial` does not hold yet. Returns all rows, by clip id."""
    normalizer = evaluate_model.HebrewTextNormalizer()
    done = {row["id"] for row in partial.rows}
    rows = list(partial.rows)
    batches = make_batches([i for i in indices if i not in done], durations, args.batch_size, args.max_batch_seconds)
    options = {}
    if args.num_workers:
        # spawn: forking a process that already uses CUDA is unsafe.
        options = {"num_workers": args.num_workers, "multiprocessing_context": "spawn", "prefetch_factor": 2}
    loader = torch.utils.data.DataLoader(ClipDataset(ds), batch_sampler=batches, collate_fn=as_batch, **options)

    finished, started, last_print = len(done), time.time(), 0.0
    for batch_indices, entries in loader if batches else ():
        new = evaluate_model.process_batch(batch_indices, entries, transcribe, text_column, normalizer, None)
        if len(new) != len(entries):
            raise RuntimeError(f"The engine returned {len(new)} results for {len(entries)} clips")
        partial.add(new)
        rows.extend(new)
        finished += len(new)
        if time.time() - last_print > 30 or finished == len(indices):
            last_print = time.time()
            print(f"  {finished}/{len(indices)} clips, {last_print - started:.0f} s", flush=True)
    return pandas.DataFrame(sorted(rows, key=lambda row: row["id"]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True, help="Path to the engine, e.g. engines/nemo_engine.py")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data_dir", "--data-dir", required=True, help="Output of scripts/export_datasets.py")
    parser.add_argument("--output", required=True, help="Output folder of this model")
    parser.add_argument("--name", help="Prefix of the output files (default: from --model)")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=1)
    parser.add_argument("--max_batch_seconds", "--max-batch-seconds", type=float, default=480,
                        help="Limit on clips x longest clip in a batch")
    parser.add_argument("--precision", choices=["native", "fp16", "bf16", "fp32"], default="native")
    parser.add_argument("--num_workers", "--num-workers", type=int, default=4, help="Audio decoding processes")
    parser.add_argument("--limit", type=int, default=None, help="Only this many clips in total, spread over the datasets")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true", help="Start over instead of resuming")
    args = parser.parse_args(argv)
    if args.precision != "native" and os.path.basename(args.engine) not in PRECISION_ENGINES:
        parser.error(f"{os.path.basename(args.engine)} has a fixed precision; use --precision native")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch_size and --limit must be at least 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    name = args.name or re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    engine_name = os.path.basename(args.engine)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU is available to torch; pass --device cpu to run without one")

    data_dir, out = Path(args.data_dir), Path(args.output)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    settings = {"precision": args.precision, "batch_size": args.batch_size,
                "max_batch_seconds": args.max_batch_seconds, "limit": args.limit}
    run_path = out / "run.json"
    if args.overwrite:
        # Otherwise a run that fails early leaves the old one, and resuming would reuse its CSVs.
        run_path.unlink(missing_ok=True)
    run = {"model": args.model, "engine": engine_name, "datasets": {}}
    if run_path.exists() and not args.overwrite:
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        if (previous.get("model"), previous.get("engine")) != (args.model, engine_name):
            raise SystemExit(f"{out} holds results of {previous.get('model')!r}; use another --output or --overwrite")
        run = previous
    metrics_path = out / f"{name}_metrics.json"
    earlier_peak_mb = None
    if metrics_path.exists() and not args.overwrite:
        # Only datasets added since will run, perhaps just a short one: keep the peak of the finished ones.
        earlier = json.loads(metrics_path.read_text(encoding="utf-8"))
        if all(earlier.get(key) == value for key, value in settings.items()):
            earlier_peak_mb = earlier.get("peak_gpu_memory_mb")
    metrics_path.unlink(missing_ok=True)  # its presence means "complete"

    started_at, started = run_bench.utc_now(), time.time()
    machine = run_bench.collect_machine_info()
    write_json(out / "machine.json", machine)
    limits = dict.fromkeys(manifest)
    if args.limit:
        share, extra = divmod(args.limit, len(manifest))
        limits = {label: share + (k < extra) for k, label in enumerate(manifest)}

    transcribe, load_s = None, None
    frames = {}
    with GpuMemoryMonitor() as memory:
        for label, info in manifest.items():
            durations = info["durations_s"]
            indices = list(range(len(durations))) if args.limit is None else pick_sample(durations, limits[label])
            if not indices:
                continue
            csv_path = out / f"{label}.csv"
            saved = run["datasets"].get(label, {})
            if (csv_path.exists() and not args.overwrite and saved.get("revision") == info["revision"]
                    and saved.get("run", {}).get("settings") == settings):
                print(f"{label}: already done, reusing {csv_path}")
                frames[label] = pandas.read_csv(csv_path)
                continue

            print(f"{label}: {len(indices)} clips, {sum(durations[i] for i in indices) / 3600:.2f} h", flush=True)
            ds = datasets.load_from_disk(str(data_dir / label))
            if len(ds) != len(durations):
                raise SystemExit(f"{label}: {len(ds)} clips on disk but {len(durations)} in the manifest")
            if transcribe is None:
                load_started = time.time()
                transcribe = split_on_oom(load_transcribe(args.engine, args.model, args.device, args.precision))
                load_s = round(time.time() - load_started, 1)
                print(f"Model loaded in {load_s} s", flush=True)
                # Untimed: the first call also pays for CUDA start-up and kernel compilation.
                transcribe([ds[min(range(len(durations)), key=lambda i: abs(durations[i] - 5))]])

            partial = evaluate_model.PartialResults(str(csv_path), {
                "model": args.model, "engine": engine_name, "dataset": info["hf_id"], "name": info["config"],
                "revision": info["revision"], **settings,
            })
            if not args.overwrite:
                partial.load()
            resumed = bool(partial.rows)
            partial.start()
            dataset_started = run_bench.utc_now()
            df = evaluate_dataset(transcribe, ds, durations, indices, info["text_column"], partial, args)
            if len(df) != len(indices):
                raise RuntimeError(f"{label}: {len(df)} results for {len(indices)} clips")
            df["model"] = args.model
            df["dataset"] = info["hf_id"]
            df["dataset_split"] = info["split"]
            df["engine"] = engine_name
            df["dataset_revision"] = info["revision"]

            # run.json after the CSV: without its entry the CSV is not reused.
            df.to_csv(f"{csv_path}.tmp", encoding="utf-8", index=False)
            os.replace(f"{csv_path}.tmp", csv_path)
            run["date"] = datetime.date.today().isoformat()
            run["datasets"][label] = {
                "hf_id": info["hf_id"], "config": info["config"], "split": info["split"],
                "revision": info["revision"], "date": run["date"],
                "run": {"started_at": dataset_started, "finished_at": run_bench.utc_now(), "resumed": resumed,
                        "settings": settings, "device": args.device, "code": code_version(),
                        "packages": run_bench.installed_packages()},
            }
            write_json(run_path, run)
            partial.remove()
            frames[label] = df

    normalizer = evaluate_model.HebrewTextNormalizer()
    per_dataset = {}
    for label, df in frames.items():
        per_dataset[label] = {**score(df, normalizer), "revision": manifest[label]["revision"],
                              "full_audio_s": round(sum(manifest[label]["durations_s"]), 2)}

    predictions_path = out / f"{name}_predictions.jsonl"
    with open(f"{predictions_path}.tmp", "w", encoding="utf-8") as f:
        for label, df in frames.items():
            texts = ["reference_text", "predicted_text", "norm_reference_text", "norm_predicted_text"]
            for row in df.fillna(dict.fromkeys(texts, "")).to_dict(orient="records"):
                errors, chars = character_errors(str(row["norm_reference_text"]), str(row["norm_predicted_text"]))
                f.write(json.dumps({
                    "dataset": label,
                    "id": int(row["id"]),
                    "uuid": row.get("metadata_uuid"),
                    "reference": str(row["reference_text"]),
                    "prediction": str(row["predicted_text"]),
                    "wer": float(row["wer"]),
                    "cer": rate(errors, chars),
                    "audio_duration_s": float(row["audio_duration"]),
                    "inference_time_s": float(row["transcription_time"]),
                }, ensure_ascii=False) + "\n")
    os.replace(f"{predictions_path}.tmp", predictions_path)

    cuda = args.device.startswith("cuda")
    metrics = {
        "name": name,
        "model": args.model,
        "engine": engine_name,
        **settings,
        "started_at": started_at,
        "finished_at": run_bench.utc_now(),
        # This session only: a resumed run did part of the work earlier.
        "wall_time_s": round(time.time() - started, 1),
        "model_load_time_s": load_s,
        "gpu": machine["gpus"][0]["name"] if cuda and machine.get("gpus") else None,
        "peak_gpu_memory_mb": max(filter(None, [memory.peak_mb, earlier_peak_mb]), default=None) if cuda else None,
        "torch_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
        "code": code_version(),
        **combine(per_dataset),
        "datasets": per_dataset,
    }
    write_json(metrics_path, metrics)
    print(f"{name}: mean WER {metrics['wer_mean']:.4f}, mean CER {metrics['cer_mean']:.4f}, RTF {metrics['rtf']:.4f}, "
          f"inference {metrics['total_inference_time_s']:.0f} s, peak GPU memory {metrics['peak_gpu_memory_mb']} MB")


if __name__ == "__main__":
    main()
