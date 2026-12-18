#!/usr/bin/env python3

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError


# The suite: (hf_id:split:text_column, HF config, label used for the CSV name)
DATASETS = [
    ("ivrit-ai/eval-d1:test:text", None, "ivrit_ai_eval_d1"),
    ("ivrit-ai/eval-whatsapp:test:text", None, "ivrit_ai_eval_whatsapp"),
    ("upai-inc/saspeech:test:text", None, "saspeech"),
    ("google/fleurs:test:transcription", "he_il", "fleurs"),
    ("imvladikon/hebrew_speech_kan:validation:sentence", None, "hebrew_speech_kan"),
    # Private copy of the Common Voice 17 test split, which is no longer on the Hub: scripts/build_common_voice.py
    ("ivrit-ai/common-voice-17-he-test:test:sentence", None, "common_voice_17"),
    # Private copy of MosheLm/hanna without the clips that can't be scored: scripts/build_hanna.py
    ("ivrit-ai/hanna-he-test:test:transcript", None, "hanna"),
    # Phone calls from the HUJI Corpus of Spoken Hebrew, whole conversations: scripts/build_huji_corpus.py
    ("ivrit-ai/huji-corpus-he-test:test:text", None, "huji_corpus"),
    # Sections of three Reversim podcast episodes, Hebrew with many English words: scripts/build_reversim.py
    ("ivrit-ai/reversim-he-test:test:text", None, "reversim"),
]


def select_datasets(labels: str | None) -> list[tuple]:
    """The DATASETS entries named in a comma-separated list of labels, in its order; all of them for None."""
    if not labels:
        return list(DATASETS)
    by_label = {entry[2]: entry for entry in DATASETS}
    names = [name.strip() for name in labels.split(",") if name.strip()]
    unknown = [name for name in names if name not in by_label]
    if unknown or not names:
        raise SystemExit(f"Unknown dataset labels {unknown}; known: {', '.join(by_label)}")
    return [by_label[name] for name in names]


def extract_hf_model_path(ds_path: str) -> str:
    return ds_path.split(":")[0]


def is_dataset_gated(dataset_name: str) -> bool:
    """Check if a Hugging Face dataset is gated. False if that can't be told, e.g. offline."""
    api = HfApi()
    try:
        api.auth_check(
            repo_id=extract_hf_model_path(dataset_name),
            repo_type="dataset",
            # Don't use the logged in user token to detect if this is a gated ds
            # regardless of this user access
            token=False,
        )
        return False  # If auth_check succeeds, the dataset is not gated
    except GatedRepoError:
        return True  # Dataset exists but is gated
    except Exception:
        return False  # Dataset doesn't exist or is private, or the Hub can't be reached


def interrupted_run(output_file: str, run: dict) -> dict | None:
    """First line of <output_file>.partial.jsonl if it holds clips of this same run (see PartialResults in
    evaluate_model.py), else None. The dataset revision may differ: a resumed run continues with the one it began with.
    """
    try:
        with open(f"{output_file}.partial.jsonl", encoding="utf-8") as f:
            header = json.loads(f.readline())
            json.loads(f.readline())  # at least one clip was saved
    except (OSError, ValueError):
        return None
    same = isinstance(header, dict) and all(key in header and header[key] == value for key, value in run.items())
    return header if same else None


def check_access(dataset_name: str) -> bool:
    """Return True if the dataset is accessible (passes auth check), False otherwise.
    This function never throws any exceptions."""
    try:
        api = HfApi()
        api.auth_check(repo_id=extract_hf_model_path(dataset_name), repo_type="dataset")
        return True
    except Exception:
        return False


def dataset_revision(repo_id: str) -> str | None:
    """Commit sha of the dataset on the Hub, recorded as the dataset version. None if unavailable."""
    try:
        return HfApi().dataset_info(repo_id).sha
    except Exception:
        return None


def code_version() -> dict:
    """Commit of this repo, and whether tracked files had uncommitted changes. None values if unknown."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parent, text=True,
                                       stderr=subprocess.DEVNULL, timeout=30).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "modified": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except Exception:
        return {"commit": None, "modified": None}


def installed_packages() -> dict:
    return {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def collect_machine_info() -> dict:
    """Collect CPU and GPU information about the current machine."""
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "machine": platform.machine(),
    }
    
    # Try to get CPU count
    try:
        import multiprocessing
        info["cpu_count"] = multiprocessing.cpu_count()
    except Exception:
        pass
    
    # Try to get more detailed CPU info
    try:
        import psutil
        info["cpu_freq_mhz"] = psutil.cpu_freq().max if psutil.cpu_freq() else None
        info["total_memory_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    
    # Try to get full CPU info from /proc/cpuinfo
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", "r") as f:
                cpuinfo_raw = f.read()
            info["cpuinfo"] = cpuinfo_raw
    except Exception:
        pass
    
    # Try to get GPU info using torch
    try:
        import torch
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["cuda_version"] = torch.version.cuda
            info["gpu_count"] = torch.cuda.device_count()
            info["gpus"] = []
            for i in range(torch.cuda.device_count()):
                gpu_info = {
                    "id": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2),
                }
                info["gpus"].append(gpu_info)
        else:
            info["cuda_available"] = False
    except Exception:
        info["cuda_available"] = False
    
    return info


def main() -> int:
    """Run the suite. Returns 1 if any dataset was skipped or failed, so a partial run is not taken for a full one."""
    load_dotenv()  # HF_TOKEN: without it the gated ivrit.ai sets look inaccessible

    # Parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, help="Path to engine script (e.g. engines/faster_whisper_engine.py)")
    parser.add_argument("--model", required=True, help="Model to use")
    parser.add_argument("--output-dir", required=True, help="Directory to store evaluation results")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files if exists")
    parser.add_argument("--device", type=str, default="auto", help="copmute device")
    parser.add_argument("--parallel-mode", type=str, default="thread", help="parallism approach for mulit-worker evaluation")
    parser.add_argument("--devices", type=str, default="", help="Devices list to use for process multi-worker evaluation (GPU Bound)")
    parser.add_argument("--batch-size", type=str, default="1", help="per transcribe call batch size")
    parser.add_argument("--benchmark-timing", type=int, default=None, metavar="N",
                        help="Run each transcription N times and store all timing results")
    parser.add_argument("--datasets", default=None, metavar="LABELS",
                        help="Comma-separated dataset labels to run, in this order (default: all of DATASETS)")
    args = parser.parse_args()
    datasets = select_datasets(args.datasets)

    # Ensure engine script exists
    engine_path = Path(args.engine)
    if not engine_path.exists():
        raise FileNotFoundError(f"Engine script not found: {args.engine}")

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # run.json: what summarize.py needs to build the leaderboard's summary.json
    run_meta_path = os.path.join(args.output_dir, "run.json")
    run_meta = {}
    if os.path.exists(run_meta_path):
        with open(run_meta_path, encoding="utf-8") as f:
            run_meta = json.load(f)
    if run_meta and (run_meta.get("model"), run_meta.get("engine")) != (args.model, engine_path.name):
        # The CSVs here belong to another model or engine; reusing them would mislabel its scores.
        if not args.overwrite:
            raise SystemExit(
                f"{args.output_dir} holds results for {run_meta.get('model')!r} ({run_meta.get('engine')}). "
                "Use another --output-dir, or --overwrite to replace them."
            )
        run_meta = {}
    run_meta.update({"model": args.model, "engine": engine_path.name})
    run_meta.setdefault("datasets", {})

    code = code_version()
    machine_saved = False
    missing = {}
    # Iterate over datasets and run evaluation
    for ds_path, ds_name, ds_output_name in datasets:
        output_file = os.path.join(args.output_dir, f"{ds_output_name}.csv")
        interrupted = None
        if not args.overwrite:
            interrupted = interrupted_run(output_file, {
                "model": args.model,
                "engine": engine_path.name,
                "dataset": ds_path,
                "name": ds_name,
                "benchmark_timing": args.benchmark_timing or None,
                "batch_size": int(args.batch_size),
            })
        # evaluate_model.py reuses an existing CSV unless --overwrite: keep that CSV's recorded metadata. With clips of
        # an interrupted run next to it, the CSV is the old one that an --overwrite run was replacing.
        reused = os.path.exists(output_file) and not args.overwrite and not interrupted
        # A finished dataset needs no access: rerunning offline must not report it as missing.
        if not reused and not check_access(ds_path):
            gated_msg = " (this is a gated dataset)" if is_dataset_gated(ds_path) else ""
            print(
                f"Warning: Dataset '{ds_path}' is not accessible{gated_msg}. Ensure you are logged in to HF and have permission to access it."
            )
            missing[ds_output_name] = "not accessible"
            continue

        hf_id, _, rest = ds_path.partition(":")
        # Pin the Hub head commit and pass it to evaluate_model.py, so the recorded revision is the data scored.
        if interrupted:
            revision = interrupted["revision"]
        else:
            revision = None if reused else dataset_revision(hf_id)

        print(f"Evaluating {ds_path}...")

        cmd = [
            # Not "./evaluate_model.py": Windows cannot execute a .py file directly.
            sys.executable,
            str(Path(__file__).resolve().parent / "evaluate_model.py"),
            "--engine",
            str(engine_path.absolute()),
            "--model",
            args.model,
            "--dataset",
            ds_path,
            "--workers",
            str(args.workers),
            "--output",
            output_file,
            "--device",
            args.device,
            "--batch-size",
            args.batch_size,
            "--parallel-mode",
            args.parallel_mode,
            "--devices",
            args.devices
        ]

        if args.overwrite:
            cmd.append("--overwrite")
        if ds_name:
            cmd.extend(["--name", ds_name])
        if revision:
            # Load exactly the commit recorded in run.json.
            cmd.extend(["--revision", revision])
        if args.benchmark_timing:
            cmd.extend(["--benchmark-timing", str(args.benchmark_timing)])

        if not reused and not machine_saved:
            # Only when something runs: reusing results must not replace the record of the machine that made them.
            machine_info_path = os.path.join(args.output_dir, "machine.json")
            with open(machine_info_path, "w") as f:
                json.dump(collect_machine_info(), f, indent=2)
            print(f"Machine info saved to {machine_info_path}")
            machine_saved = True

        started_at = utc_now()
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error evaluating {ds_path}: {e}")
            missing[ds_output_name] = f"evaluate_model.py exited with code {e.returncode}"
            continue

        if reused and ds_output_name in run_meta["datasets"]:
            continue
        run_meta["datasets"][ds_output_name] = {
            "hf_id": hf_id,
            "config": ds_name,
            "split": rest.split(":")[0] or "test",
            "revision": revision,
            "date": None if reused else datetime.date.today().isoformat(),
        }
        if not reused:
            # How this dataset was run. If resumed, this is the last session; finished_at in the CSV is per clip.
            run_meta["datasets"][ds_output_name]["run"] = {
                "started_at": started_at,
                "finished_at": utc_now(),
                "resumed": interrupted is not None,
                "workers": args.workers,
                "batch_size": int(args.batch_size),
                "parallel_mode": args.parallel_mode,
                "device": args.device,
                "devices": args.devices,
                "benchmark_timing": args.benchmark_timing,
                "code": code,
                "packages": installed_packages(),
            }
        dates = [d["date"] for d in run_meta["datasets"].values() if d.get("date")]
        run_meta["date"] = max(dates) if dates else None
        with open(run_meta_path, "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)

    print(f"\nDone: {len(datasets) - len(missing)} of {len(datasets)} datasets.")
    for name, reason in missing.items():
        print(f"  MISSING {name}: {reason}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
