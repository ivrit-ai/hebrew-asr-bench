#!/usr/bin/env python3

import argparse
import concurrent.futures
import dataclasses
import datetime
import enum
import gzip
import importlib.util
import json
import math
import os
import time
import threading

import datasets
import jiwer
import numpy as np
import pandas
import torch.multiprocessing as mp
import whisper.normalizers
from dotenv import load_dotenv
from hebrew import Hebrew
from tqdm import tqdm


def clean_some_unicode_from_text(text):
    chars_to_remove = "\u061C"  # Arabic letter mark
    chars_to_remove += "\u200B\u200C\u200D"  # Zero-width space, non-joiner, joiner
    chars_to_remove += "\u200E\u200F"  # LTR and RTL marks
    chars_to_remove += "\u202A\u202B\u202C\u202D\u202E"  # LTR/RTL embedding, pop, override
    chars_to_remove += "\u2066\u2067\u2068\u2069"  # Isolate controls
    chars_to_remove += "\uFEFF"  # Zero-width no-break space
    return text.translate({ord(c): None for c in chars_to_remove})


def remove_niqqud(text: str):
    """Remove niqqud from Hebrew text."""
    return Hebrew(text).no_niqqud().string


class HebrewTextNormalizer:
    def __init__(self):
        self.whisper_normalizer = whisper.normalizers.BasicTextNormalizer()

    def __call__(self, text):
        text = clean_some_unicode_from_text(text)
        text = remove_niqqud(text)
        # Delete double-quote variants before Whisper can turn punctuation into spaces.
        # Hebrew gershayim and typographic quotes inside acronyms join their letters.
        text = text.translate(str.maketrans("", "", '\u0022\u05f4\u201c\u201d\u201e\u201f\u00ab\u00bb\uff02'))
        text = text.replace("'", "")

        return self.whisper_normalizer(text)


def load_eval_dataset(dataset_name, config_name, split, revision=None):
    """Load one split. revision pins the Hub commit (sha, tag or branch) so a run can be reproduced."""
    kwargs = {"trust_remote_code": True}
    if config_name:
        kwargs["name"] = config_name
    if revision:
        kwargs["revision"] = revision
    return datasets.load_dataset(dataset_name, **kwargs)[split]


def speech_start_seconds(array, sampling_rate):
    """Where speech starts in a clip, so that leading silence is not counted as model latency. None if not found.

    Energy based: the first 100 ms window with at least 80% of its 10 ms frames loud, relative to the clip's own
    level and noise floor. On up to 100 clips per dataset the median difference from Silero VAD was about 0.01 s.
    """
    array = np.asarray(array, dtype=np.float64)
    if array.ndim > 1:
        array = array.mean(axis=1)
    hop = max(1, sampling_rate // 100)
    n, window = len(array) // hop, 10
    if n < window:
        return None
    level = 20 * np.log10(np.sqrt((array[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-10)
    loud, floor = np.percentile(level, [95, 10])
    if loud < -70:  # silent clip
        return None
    active = level > max(loud - 30, min(floor + 10, loud - 10))
    share = np.convolve(active, np.ones(window) / window, "valid")
    starts = np.nonzero((share > 0.79) & active[: len(share)])[0]
    return round(float(starts[0] * hop / sampling_rate), 3) if len(starts) else None


def encodable(text):
    """text with lone surrogates (e.g. half of an emoji) replaced: they can't be written to a UTF-8 file."""
    return text.encode("utf-8", "replace").decode("utf-8")


def to_jsonable(obj, depth=0):
    """Plain JSON data for a provider response: SDK models, protobuf messages, dataclasses or plain objects."""
    if not isinstance(obj, enum.Enum):
        if isinstance(obj, str):
            return encodable(obj)
        if isinstance(obj, float):
            return float(obj) if math.isfinite(obj) else None  # NaN is not valid JSON
        if obj is None or isinstance(obj, (int, bool)):
            return obj
    if depth > 30:
        return str(obj)
    if isinstance(obj, enum.Enum):
        return to_jsonable(obj.value, depth + 1)
    if isinstance(obj, (bytes, bytearray)):
        return f"<{len(obj)} bytes>"
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {encodable(str(k)): to_jsonable(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v, depth + 1) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name), depth + 1) for f in dataclasses.fields(obj)}
    if hasattr(obj, "model_dump"):  # pydantic
        # Without unset fields: they are most of a streaming message.
        return to_jsonable(obj.model_dump(exclude_none=True), depth + 1)
    if hasattr(type(obj), "to_dict"):  # proto-plus (defined on the metaclass) and others
        return to_jsonable(type(obj).to_dict(obj), depth + 1)
    if hasattr(obj, "DESCRIPTOR"):  # protobuf
        from google.protobuf.json_format import MessageToDict

        return to_jsonable(MessageToDict(obj), depth + 1)
    if hasattr(obj, "item"):  # numpy scalar
        return to_jsonable(obj.item(), depth + 1)
    if hasattr(obj, "__dict__"):
        return {k: to_jsonable(v, depth + 1) for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


def response_to_json(raw):
    """to_jsonable, but never fails: by now the transcription is paid for."""
    try:
        data = to_jsonable(raw)
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return data
    except Exception as exc:
        return {"unserializable": encodable(f"{type(raw).__name__}: {exc}")}


def responses_path(output):
    return f"{os.path.splitext(output)[0]}.responses.jsonl.gz"


def replace_file(source, target, wait_s=30):
    """os.replace, retried while another program has the target open: on Windows a file that is being synced (Dropbox),
    scanned or read can't be replaced, and that is over in a moment."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            return os.replace(source, target)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def save_responses(results_df, output):
    """Move the provider responses out of the table into <output>.responses.jsonl.gz. Returns the table without them."""
    path = responses_path(output)
    if "raw_response" not in results_df:
        if os.path.exists(path):
            os.remove(path)  # left by an earlier run that is being overwritten
        return results_df
    with gzip.open(f"{path}.tmp", "wt", encoding="utf-8") as f:
        for id_, raw in zip(results_df["id"], results_df["raw_response"]):
            if isinstance(raw, float):  # pandas fills rows without a response with NaN
                raw = None
            f.write(json.dumps({"id": int(id_), "response": raw}, ensure_ascii=False, allow_nan=False) + "\n")
    replace_file(f"{path}.tmp", path)
    return results_df.drop(columns="raw_response")


def process_entry(args):
    batch_start_i, entries, transcribe_fn, text_column, normalizer, benchmark_timing = args

    if not isinstance(entries, list):
        entries = [entries]

    results = transcribe_fn(entries)
    if not isinstance(results, list):
        results = [results]

    entry_data_list = []
    for j, (entry, result) in enumerate(zip(entries, results)):
        i = batch_start_i + j
        # Engines return (text, seconds) or (text, seconds, extra): extra is a dict of per-call
        # measurements and metadata (e.g. time to first token), stored as engine_<key> columns.
        # extra["raw_response"], the provider's full response, goes to a separate file: see save_responses.
        raw_eval_text, transcription_time = encodable(result[0]), result[1]
        engine_extra = dict(result[2]) if len(result) > 2 and result[2] else {}
        raw_response = engine_extra.pop("raw_response", None)
        
        if isinstance(entry, str):
            raw_ref_text = ""
            entry = {"audio": entry}
        else:
            raw_ref_text = entry[text_column]
        
        # If benchmark_timing is set, run additional iterations and collect all times
        if benchmark_timing and benchmark_timing > 1:
            all_times = [transcription_time]
            for _ in range(benchmark_timing - 1):
                res = transcribe_fn([entry])  # call single for benchmark
                if isinstance(res, list):
                    res = res[0]
                all_times.append(res[1])
            transcription_times_json = json.dumps(all_times)
        else:
            transcription_times_json = None

        ref_text = normalizer(raw_ref_text)
        eval_text = normalizer(raw_eval_text)

        entry_metrics = jiwer.process_words([ref_text], [eval_text])

        entry_data = {
            "id": i,
            "reference_text": raw_ref_text,
            "predicted_text": raw_eval_text,
            "norm_reference_text": ref_text,
            "norm_predicted_text": eval_text,
            "wer": entry_metrics.wer,
            "wil": entry_metrics.wil,
            "substitutions": entry_metrics.substitutions,
            "deletions": entry_metrics.deletions,
            "insertions": entry_metrics.insertions,
            "hits": entry_metrics.hits,
            "audio_duration": len(entry["audio"]["array"]) / entry["audio"]["sampling_rate"] if isinstance(entry["audio"], dict) else 0.0,
            "speech_start_s": speech_start_seconds(entry["audio"]["array"], entry["audio"]["sampling_rate"]) if isinstance(entry["audio"], dict) else None,
            "transcription_time": transcription_time,
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        if raw_response is not None:
            entry_data["raw_response"] = response_to_json(raw_response)
        
        if transcription_times_json:
            entry_data["transcription_times"] = transcription_times_json

        for key, value in engine_extra.items():
            entry_data[f"engine_{key}"] = value

        for key in entry.keys():
            if key not in ["audio", text_column]:
                entry_data[f"metadata_{key}"] = entry[key]

        entry_data_list.append(entry_data)

    return entry_data_list


def process_batch(indices, entries, transcribe_fn, text_column, normalizer, benchmark_timing):
    """process_entry for any dataset indices. process_entry numbers a batch consecutively; the ids must be the indices."""
    rows = process_entry((indices[0], entries, transcribe_fn, text_column, normalizer, benchmark_timing))
    for row, idx in zip(rows, indices):
        row["id"] = idx
    return rows


class PartialResults:
    """Rows saved as they arrive in <output>.partial.jsonl, so an interrupted run resumes without repeating API calls.

    The first line describes the run. A file from a different run (model, engine, dataset, revision...) is discarded.
    """

    def __init__(self, output, run):
        self.path = f"{output}.partial.jsonl"
        self.run = run
        self.rows = []

    def load(self):
        if not os.path.exists(self.path):
            return
        records = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    break  # cut off when the run was killed
        if not records or records[0] != self.run:
            print(f"Discarding {self.path}: it belongs to a different run")
            return
        self.rows = records[1:]
        print(f"Resuming: {len(self.rows)} entries already done in {self.path}")

    def start(self):
        # Rewritten rather than appended to, which drops a cut-off last line.
        temp = f"{self.path}.tmp"
        with open(temp, "w", encoding="utf-8") as f:
            for record in [self.run, *self.rows]:
                f.write(self._line(record))
        replace_file(temp, self.path)

    def add(self, rows):
        with open(self.path, "a", encoding="utf-8") as f:
            f.writelines(self._line(row) for row in rows)

    def remove(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    @staticmethod
    def _line(record):
        return json.dumps(record, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"


def calculate_final_metrics(df: pandas.DataFrame):
    df = df.sort_values(by=["id"])
    df["reference_text"] = df["reference_text"].fillna("")
    df["predicted_text"] = df["predicted_text"].fillna("")

    # convert to list of dicts
    entries_data = df.to_dict(orient="records")

    htn = HebrewTextNormalizer()

    # Calculate final metrics
    results = jiwer.process_words(
        [htn(entry["reference_text"]) for entry in entries_data],
        [htn(entry["predicted_text"]) for entry in entries_data],
    )

    return results


def calculate_transcription_time_stats(df: pandas.DataFrame):
    """Calculate transcription time statistics for segments >= 5 seconds: per audio second, per output character, and raw transcription time"""
    df["predicted_text"] = df["predicted_text"].fillna("")

    # Calculate audio durations and text lengths, filtering segments >= 5 seconds
    audio_durations = []
    text_lengths = []
    transcription_times = []
    
    for _, row in df.iterrows():
        # Get audio duration from stored value
        audio_duration = row.get("audio_duration", 1.0)  # Default to 1 second if not available
        
        # Skip segments shorter than 5 seconds
        if audio_duration < 5.0:
            continue
            
        audio_durations.append(audio_duration)
        
        # Get text length (number of characters)
        text_length = len(row["predicted_text"]) if row["predicted_text"] else 0
        text_lengths.append(text_length)
        
        # Get transcription time
        transcription_time = row.get("transcription_time", 0)
        transcription_times.append(transcription_time)
    
    # Calculate normalized times
    time_per_second = [t / d if d > 0 else 0 for t, d in zip(transcription_times, audio_durations)]
    time_per_char = [t / l if l > 0 else 0 for t, l in zip(transcription_times, text_lengths)]
    
    # Calculate statistics
    def calculate_percentiles(data):
        data = [x for x in data if x > 0]  # Filter out zeros
        if not data:
            return {"mean": 0, "median": 0, "p90": 0, "p99": 0}
        
        data.sort()
        n = len(data)
        return {
            "mean": sum(data) / n,
            "median": data[n // 2] if n % 2 == 1 else (data[n // 2 - 1] + data[n // 2]) / 2,
            "p90": data[int(0.9 * n)] if n > 0 else 0,
            "p99": data[int(0.99 * n)] if n > 0 else 0
        }
    
    time_per_second_stats = calculate_percentiles(time_per_second)
    time_per_char_stats = calculate_percentiles(time_per_char)
    raw_time_stats = calculate_percentiles(transcription_times)
    
    return {
        "time_per_second": time_per_second_stats,
        "time_per_char": time_per_char_stats,
        "raw_time": raw_time_stats
    }

def _mp_worker(
    rank: int,
    device: str,
    engine_path: str,
    engine_kwargs: dict,
    dataset_name: str,
    dataset_name_arg,
    dataset_split: str,
    shard_indices: list,
    text_column: str,
    benchmark_timing,
    batch_size: int,
    result_queue,
    dataset_revision=None,
):
    """Worker process: loads the engine and model on the assigned device, processes its dataset shard.

    Each spawned process calls this function independently. The engine module is
    re-imported here (inside the child process) so that no CUDA context or loaded
    model is inherited from the parent — a requirement when using the 'spawn'
    start method.
    """
    try:
        # Load engine module fresh inside this process
        spec = importlib.util.spec_from_file_location("engine", engine_path)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)

        # Override device with the one assigned to this worker
        engine_kwargs = dict(engine_kwargs)
        engine_kwargs["device"] = device
        print(f"[Worker {rank}] Loading engine {engine_path!r} on device {device!r}...")
        transcribe_fn = engine.create_app(**engine_kwargs)

        # Each worker loads the dataset independently to avoid serializing
        # large audio arrays across process boundaries.
        print(f"[Worker {rank}] Loading dataset {dataset_name!r} ({dataset_split})...")
        ds = load_eval_dataset(dataset_name, dataset_name_arg, dataset_split, dataset_revision)

        normalizer = HebrewTextNormalizer()

        if batch_size == 1:
            for idx in shard_indices:
                batch_results = process_batch([idx], [ds[idx]], transcribe_fn, text_column, normalizer, benchmark_timing)
                result_queue.put(batch_results)
        else:
            for i in range(0, len(shard_indices), batch_size):
                batch_idx = shard_indices[i : i + batch_size]
                batch = list(ds.select(batch_idx))
                batch_results = process_batch(batch_idx, batch, transcribe_fn, text_column, normalizer, benchmark_timing)
                result_queue.put(batch_results)

    except Exception as exc:
        # Surface the exception to the main process via the queue so we don't hang
        result_queue.put(exc)

    finally:
        # Sentinel: signals to the main process that this worker is done
        result_queue.put(None)


def evaluate_model_multiprocess(
    engine_path: str,
    engine_kwargs: dict,
    dataset_name: str,
    dataset_name_arg,
    dataset_split: str,
    ds_length: int,
    text_column: str,
    devices: list,
    benchmark_timing=None,
    batch_size: int = 1,
    dataset_revision=None,
    done_rows=(),
    on_rows=None,
) -> pandas.DataFrame:
    """Evaluate a model using one worker process per device.

    Each worker calls ``create_app`` internally so that models are loaded
    directly onto their target GPU inside the child process, which is required
    when using ``torch.multiprocessing`` with the ``'spawn'`` start method
    (CUDA contexts cannot be forked).

    Args:
        engine_path: Path to the engine Python file.
        engine_kwargs: Keyword arguments forwarded to ``engine.create_app``
            (``device`` is overridden per worker).
        dataset_name: HuggingFace dataset identifier.
        dataset_name_arg: Optional ``name`` argument for ``load_dataset``.
        dataset_split: Dataset split (e.g., ``"test"``).
        ds_length: Total number of entries in the split (used for sharding
            and progress tracking without loading the dataset in the main
            process).
        text_column: Name of the column containing reference transcriptions.
        devices: List of device strings, one per worker process
            (e.g., ``["cuda:0", "cuda:1"]``).
        benchmark_timing: If set, each entry is transcribed this many times
            and all timing values are stored.
        batch_size: Number of entries per transcription call.
        done_rows: Rows of an earlier, interrupted run; their entries are skipped.
        on_rows: Called with each list of new rows as it arrives.

    Returns:
        A :class:`pandas.DataFrame` with one row per dataset entry, sorted
        by original index.
    """
    # 'spawn' is required for CUDA: forked processes inherit the parent's CUDA
    # context which leads to crashes/corruption.
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass  # already set

    num_workers = len(devices)

    # Round-robin shard assignment so load is spread evenly regardless of
    # whether entries vary in duration.
    shards = [[] for _ in range(num_workers)]
    done = {row["id"] for row in done_rows}
    for n, i in enumerate(i for i in range(ds_length) if i not in done):
        shards[n % num_workers].append(i)

    result_queue = mp.Queue()

    # Spawn one process per device
    processes = []
    for rank, device in enumerate(devices):
        p = mp.Process(
            target=_mp_worker,
            args=(
                rank,
                device,
                engine_path,
                engine_kwargs,
                dataset_name,
                dataset_name_arg,
                dataset_split,
                shards[rank],
                text_column,
                benchmark_timing,
                batch_size,
                result_queue,
                dataset_revision,
            ),
        )
        p.start()
        processes.append(p)

    # Collect results from all workers, tracking progress in real time
    entries_data = list(done_rows)
    finished_workers = 0
    errors = []

    with tqdm(total=ds_length, initial=len(done), desc=f"Processing entries ({num_workers} processes)") as pbar:
        while finished_workers < num_workers:
            # Poll with a short timeout so we can detect dead workers
            try:
                result = result_queue.get(timeout=30)
            except Exception:
                # Check whether any worker died unexpectedly
                for p in processes:
                    if not p.is_alive() and p.exitcode not in (None, 0):
                        errors.append(f"Worker process (pid={p.pid}) exited with code {p.exitcode}")
                if errors:
                    break
                continue

            if result is None:
                # Sentinel — one worker finished cleanly
                finished_workers += 1
                continue

            if isinstance(result, Exception):
                errors.append(str(result))
                # Count this worker as finished (it sent None in finally block)
                continue

            entries_data.extend(result)
            if on_rows:
                on_rows(result)
            if result:
                last = result[-1]
                pbar.set_postfix(last_wer=f"{last['wer']:.5f}", last_wil=f"{last['wil']:.5f}")
            pbar.update(len(result))

    # Ensure all child processes have terminated
    for p in processes:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()

    if errors:
        raise RuntimeError("One or more worker processes failed:\n" + "\n".join(errors))

    entries_data.sort(key=lambda x: x["id"])
    return pandas.DataFrame(entries_data)


def evaluate_model(transcribe_fn, ds, text_column, num_workers=1, benchmark_timing=None, batch_size=1, done_rows=(), on_rows=None):
    """Transcribe and score ds in threads. done_rows: rows of an interrupted run, whose entries are skipped.
    on_rows is called with each list of new rows as soon as it is ready."""
    normalizer = HebrewTextNormalizer()
    entries_data = []

    entries_data.extend(done_rows)
    done = {row["id"] for row in entries_data}
    pending = [i for i in range(len(ds)) if i not in done]
    batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    load_lock = threading.Lock()
    save_lock = threading.Lock()

    def run_batch(indices):
        # Decode audio only when a worker is free: a whole decoded dataset can take several GB.
        with load_lock:
            entries = [ds[i] for i in indices]
        rows = process_batch(indices, entries, transcribe_fn, text_column, normalizer, benchmark_timing)
        if on_rows:
            with save_lock:
                on_rows(rows)
        return rows

    # Process entries in parallel with progress tracking
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(run_batch, indices) for indices in batches]

        try:
            with tqdm(total=len(ds), initial=len(done), desc="Processing entries") as pbar:
                for future in concurrent.futures.as_completed(futures):
                    batch_results = future.result()
                    entries_data.extend(batch_results)
                    if batch_results:
                        last_wer = batch_results[-1]["wer"]
                        last_wil = batch_results[-1]["wil"]
                        pbar.set_postfix(last_wer=f"{last_wer:.5f}", last_wil=f"{last_wil:.5f}")
                    pbar.update(len(batch_results))
        except BaseException:
            # Don't send (and pay for) the rest of the dataset after a failure.
            executor.shutdown(wait=False, cancel_futures=True)
            raise

    # Sort results by ID to maintain original order
    entries_data.sort(key=lambda x: x["id"])

    return pandas.DataFrame(entries_data)

if __name__ == "__main__":
    load_dotenv()  # HF_TOKEN for gated datasets; API engines load their own keys
    parser = argparse.ArgumentParser(description="Evaluate a speech-to-text model.")
    parser.add_argument("--engine", type=str, required=True, help="Path to engine script")
    parser.add_argument("--model", type=str, required=True, help="Model to use")
    parser.add_argument(
        "--dataset", type=str, required=True, help="Dataset to evaluate in format dataset_name:<split>:<text_column>"
    )
    parser.add_argument("--name", type=str, required=False, help="Optional name parameter for dataset.load_dataset")
    parser.add_argument("--revision", type=str, default=None,
                        help="Dataset revision on the Hub (commit sha, tag or branch); default: latest")
    parser.add_argument("--output", type=str, default="evaluation_results.csv", help="Output CSV file path")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers to use for evaluation")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite exists outputs, otherwise - reuse them")
    parser.add_argument("--device", type=str, default="auto", help="Compute device")
    parser.add_argument("--benchmark-timing", type=int, default=None, metavar="N",
                        help="Run each transcription N times and store all timing results")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for transcription processing")
    parser.add_argument("--parallel-mode", type=str, choices=["thread", "process"], default="thread",
                        help="Parallelism backend: 'thread' (default, ThreadPoolExecutor) or "
                             "'process' (torch.multiprocessing with one process per device)")
    parser.add_argument("--devices", type=str, default=None,
                        help="Comma-separated device list for process mode (e.g. 'cuda:0,cuda:1'). "
                             "The number of devices sets the number of worker processes. "
                             "Ignored in thread mode (use --device instead).")

    args = parser.parse_args()

    # Parse dataset info from command line argument
    dataset_parts = args.dataset.split(":")
    dataset_name = dataset_parts[0]
    dataset_split = dataset_parts[1] if len(dataset_parts) > 1 else "test"
    ds_text_column = dataset_parts[2] if len(dataset_parts) > 2 else "text"

    partial = PartialResults(args.output, {
        "model": args.model,
        "engine": os.path.basename(args.engine),
        "dataset": args.dataset,
        "name": args.name,
        "revision": args.revision,
        "benchmark_timing": args.benchmark_timing,
        "batch_size": args.batch_size,
    })
    if not args.overwrite:
        partial.load()

    # Saved clips next to a CSV come from an interrupted --overwrite run: finish that one, the CSV is the old result.
    reuse_output = os.path.exists(args.output) and not args.overwrite and not partial.rows
    if reuse_output:
        results_df = pandas.read_csv(args.output)
    elif args.parallel_mode == "process":
        # --- Process-based parallelism via torch.multiprocessing ---
        # Each worker process calls create_app internally, so the main process
        # never loads the model. The dataset is also loaded inside each worker.
        if not args.devices:
            parser.error("--devices is required when --parallel-mode=process (e.g. --devices cuda:0,cuda:1)")

        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
        if not devices:
            parser.error("--devices must contain at least one device string")

        engine_kwargs = {"model_path": args.model}
        # Note: 'device' is overridden per worker; we still forward any
        # extra engine kwargs via the dict if needed in the future.

        # Load dataset in the main process only to determine its length for
        # sharding. We avoid loading audio here to keep memory lean; each
        # worker reloads the full dataset.
        print(f"Loading dataset {args.dataset} (to determine length)...")
        ds_meta = load_eval_dataset(dataset_name, args.name, dataset_split, args.revision)
        ds_length = len(ds_meta)
        del ds_meta  # free before spawning to keep parent memory footprint small

        partial.start()
        print(f"Beginning evaluation with {len(devices)} worker processes on devices: {devices}")
        results_df = evaluate_model_multiprocess(
            engine_path=args.engine,
            engine_kwargs=engine_kwargs,
            dataset_name=dataset_name,
            dataset_name_arg=args.name,
            dataset_split=dataset_split,
            ds_length=ds_length,
            text_column=ds_text_column,
            devices=devices,
            benchmark_timing=args.benchmark_timing,
            batch_size=args.batch_size,
            dataset_revision=args.revision,
            done_rows=partial.rows,
            on_rows=partial.add,
        )

    else:
        # --- Thread-based parallelism (original behavior) ---
        spec = importlib.util.spec_from_file_location("engine", args.engine)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)

        print(f"Loading engine {args.engine} with model {args.model}...")
        transcribe_fn = engine.create_app(model_path=args.model, device=args.device)

        print(f"Loading dataset {args.dataset}...")
        ds = load_eval_dataset(dataset_name, args.name, dataset_split, args.revision)

        partial.start()
        print(f"Beginning evaluation with {args.workers} workers.")
        results_df = evaluate_model(transcribe_fn, ds, ds_text_column, args.workers, args.benchmark_timing, args.batch_size,
                                    done_rows=partial.rows, on_rows=partial.add)


    if not reuse_output:
        results_df = save_responses(results_df, args.output)
        # Add model and dataset info as columns
        results_df["model"] = args.model
        results_df["dataset"] = dataset_name
        results_df["dataset_split"] = dataset_split
        results_df["engine"] = args.engine
        results_df["dataset_revision"] = args.revision

        # Through a temporary file: a CSV cut off midway would be reused as complete.
        results_df.to_csv(f"{args.output}.tmp", encoding="utf-8", index=False)
        replace_file(f"{args.output}.tmp", args.output)
        partial.remove()
        print(f"Results saved to {args.output}")

    # Calculate final metrics
    metrics = calculate_final_metrics(results_df)
    
    # Calculate transcription time statistics
    time_stats = calculate_transcription_time_stats(results_df)

    print(f"Evaluation done. WER={metrics.wer}, WIL={metrics.wil}.")
    
    # Print one-liner results
    workload = f"{dataset_name}:{dataset_split}"
    print(f"{workload}\t{time_stats['raw_time']['mean']:.3f}\t{time_stats['raw_time']['median']:.3f}\t{time_stats['raw_time']['p90']:.3f}\t{time_stats['raw_time']['p99']:.3f}\t{time_stats['time_per_second']['mean']:.3f}\t{time_stats['time_per_second']['median']:.3f}\t{time_stats['time_per_second']['p90']:.3f}\t{time_stats['time_per_second']['p99']:.3f}\t{time_stats['time_per_char']['mean']:.3f}\t{time_stats['time_per_char']['median']:.3f}\t{time_stats['time_per_char']['p90']:.3f}\t{time_stats['time_per_char']['p99']:.3f}")
