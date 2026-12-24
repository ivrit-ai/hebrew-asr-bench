#!/usr/bin/env python3
"""Load sweep for engines/sherpa_onnx_rt_engine.py: the same clips at 1, 4, ... live streams at once, with resources.

Real-time audio is paced, so a clip takes as long as it lasts; running several streams at once shortens the run but
makes them compete for the CPU or GPU. This finds how many streams one machine can run before latency suffers, so the
full-suite run (run_bench.py --workers N) gives figures that are not bound by contention.

  # once: a fixed subset of clips of 10-60 s from every set in run_bench.DATASETS, with the revisions it came from
  python scripts/zipformer_rt_sweep.py subset --out ~/asr-eval/rt-subset
  # per device
  python scripts/zipformer_rt_sweep.py run --subset ~/asr-eval/rt-subset --device cpu --streams 1,4,8 --out rt-sweep
  python scripts/zipformer_rt_sweep.py run --subset ~/asr-eval/rt-subset --device cuda --streams 1,4,8,16 --out rt-sweep
  python scripts/zipformer_rt_sweep.py report rt-sweep

Each run writes <out>/<device>-s<N>/subset.csv (evaluate_model.py output) and resources.json: CPU % and RSS of the
evaluate_model.py process tree and, on a GPU machine, GPU memory and utilisation, sampled every second.
Threads per stream: SHERPA_ONNX_NUM_THREADS if set, otherwise max(1, vCPUs // streams).
Needs psutil.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engines" / "sherpa_onnx_rt_engine.py"
DEFAULT_MODEL = "thewh1teagle/zipformer2-66m-streaming-he"
# A stream count is fine if decoding falls behind no more than with one stream (one encoder call always holds up the
# next chunk a little) and tokens come about as fast as with one stream.
MAX_EXTRA_BACKLOG_S = 0.1
MAX_TOKEN_LATENCY_RATIO = 1.1


def build_subset(out: Path, per_set: int, min_s: float, max_s: float, seed: int, sets: str | None) -> None:
    import datasets

    sys.path.insert(0, str(ROOT))
    import evaluate_model
    import run_bench

    out.mkdir(parents=True, exist_ok=True)
    parts, sources = [], {}
    for ds_path, config, label in run_bench.select_datasets(sets):
        hf_id, split, text_column = ds_path.split(":")
        revision = run_bench.dataset_revision(hf_id)
        try:
            ds = evaluate_model.load_eval_dataset(hf_id, config, split, revision)
        except Exception as exc:  # gated or offline: the sweep can do without one set
            print(f"Skipping {label}: {exc}", file=sys.stderr)
            continue
        ds = ds.cast_column("audio", datasets.Audio(sampling_rate=16000))
        durations = [len(a["array"]) / a["sampling_rate"] for a in ds["audio"]]
        fits = [i for i, d in enumerate(durations) if min_s <= d <= max_s]
        picked = sorted(random.Random(seed).sample(fits, min(per_set, len(fits))))
        part = ds.select(picked).select_columns(["audio", text_column])
        if text_column != "text":
            part = part.rename_column(text_column, "text")
        part = part.add_column("source", [f"{label}:{i}" for i in picked])
        parts.append(part)
        sources[label] = {"hf_id": hf_id, "config": config, "split": split, "revision": revision, "rows": picked}
        print(f"{label}: {len(picked)} clips, {sum(durations[i] for i in picked) / 60:.1f} min")
    subset = datasets.concatenate_datasets(parts)
    subset.to_parquet(str(out / "test-00000-of-00001.parquet"))
    (out / "subset.json").write_text(json.dumps({"seed": seed, "min_s": min_s, "max_s": max_s, "sets": sources},
                                                indent=2), encoding="utf-8")
    print(f"{len(subset)} clips in {out}")


def gpu_sample() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    mem, util = out.stdout.strip().splitlines()[0].split(",")
    return {"gpu_memory_mb": float(mem), "gpu_util_pct": float(util)}


def run_one(subset: Path, device: str, streams: int, out: Path, model: str) -> dict:
    import psutil

    out.mkdir(parents=True, exist_ok=True)
    threads = os.environ.get("SHERPA_ONNX_NUM_THREADS") or str(max(1, (os.cpu_count() or 1) // streams))
    cmd = [sys.executable, str(ROOT / "evaluate_model.py"), "--engine", str(ENGINE), "--model", model,
           # --dataset is "path:split:column", so a Windows drive letter's colon must not reach it.
           "--dataset", f"{os.path.relpath(subset) if ':' in str(subset) else subset}:test:text", "--output", str(out / "subset.csv"), "--workers", str(streams),
           "--device", device, "--overwrite"]
    print(f"== {device}, {streams} streams, {threads} threads each")
    proc = subprocess.Popen(cmd, env={**os.environ, "SHERPA_ONNX_NUM_THREADS": threads})
    parent = psutil.Process(proc.pid)
    known = {parent.pid: parent}  # cpu_percent counts from the previous call on the same Process object
    samples, start = [], time.monotonic()
    while proc.poll() is None:
        try:
            for child in parent.children(recursive=True):
                known.setdefault(child.pid, child)
            cpu = rss = 0.0
            for pid, p in list(known.items()):
                try:
                    cpu += p.cpu_percent(interval=None)
                    rss += p.memory_info().rss / 2**20
                except psutil.NoSuchProcess:
                    known.pop(pid)
        except psutil.Error:
            cpu = rss = None
        samples.append({"t_s": round(time.monotonic() - start, 1), "cpu_pct": cpu, "rss_mb": rss,
                        **(gpu_sample() or {})})
        time.sleep(1)
    if proc.returncode:
        raise SystemExit(f"evaluate_model.py exited with {proc.returncode}")
    frame = pandas.DataFrame(samples[1:])  # psutil's first cpu_percent reading is always 0
    resources = {
        "device": device, "streams": streams, "num_threads": int(threads), "cpus": os.cpu_count(),
        "wall_s": round(time.monotonic() - start, 1),
        "cpu_pct_median": float(frame["cpu_pct"].median()) if "cpu_pct" in frame else None,
        "rss_mb_peak": float(frame["rss_mb"].max()) if "rss_mb" in frame else None,
        "gpu_memory_mb_peak": float(frame["gpu_memory_mb"].max()) if "gpu_memory_mb" in frame else None,
        "gpu_util_pct_median": float(frame["gpu_util_pct"].median()) if "gpu_util_pct" in frame else None,
        "samples": samples,
    }
    (out / "resources.json").write_text(json.dumps(resources, indent=1), encoding="utf-8")
    return resources


def summarize_run(run_dir: Path) -> dict:
    df = pandas.read_csv(run_dir / "subset.csv")
    res = json.loads((run_dir / "resources.json").read_text(encoding="utf-8"))

    def col(name):
        return pandas.to_numeric(df.get(f"engine_{name}"), errors="coerce")

    speech = pandas.to_numeric(df.get("speech_start_s"), errors="coerce")
    return {
        "device": res["device"], "streams": res["streams"], "threads": res["num_threads"], "clips": len(df),
        # Mean of the per-clip WERs evaluate_model.py wrote, by reference length: a check, not the leaderboard score.
        "wer_approx": float(np.average(df["wer"], weights=df["reference_text"].str.split().str.len())) if "wer" in df else None,
        "speech_to_first_text_s": (col("ttft_s") - speech).median(),
        "token_latency_median_s": col("token_latency_median_s").median(),
        "token_latency_p90_s": col("token_latency_p90_s").median(),
        "finalize_latency_s": col("finalize_latency_s").median(),
        "compute_rtf": col("compute_rtf").median(),
        "backlog_p90_s": col("max_backlog_s").quantile(0.9),
        "cpu_pct": res["cpu_pct_median"], "rss_mb_peak": res["rss_mb_peak"],
        "gpu_memory_mb_peak": res["gpu_memory_mb_peak"], "gpu_util_pct": res["gpu_util_pct_median"],
    }


def recommend(rows: pandas.DataFrame) -> dict:
    """Per device, the most streams whose p90 backlog and token latency stay near the fewest-streams figures."""
    picks = {}
    for device, group in rows.groupby("device"):
        base = group.loc[group["streams"].idxmin()]
        ok = group[(group["backlog_p90_s"] <= base["backlog_p90_s"] + MAX_EXTRA_BACKLOG_S)
                   & (group["token_latency_median_s"] <= base["token_latency_median_s"] * MAX_TOKEN_LATENCY_RATIO)]
        picks[device] = int(ok["streams"].max()) if len(ok) else int(group["streams"].min())
    return picks


def report(root: Path) -> None:
    rows = pandas.DataFrame([summarize_run(d) for d in sorted(root.iterdir()) if (d / "resources.json").exists()])
    if rows.empty:
        raise SystemExit(f"no finished runs in {root}")
    rows = rows.sort_values(["device", "streams"])
    table = rows.round(4).to_markdown(index=False) if hasattr(rows, "to_markdown") else rows.round(4).to_string()
    print(table)
    picks = recommend(rows)
    print("\nStreams for the full run:", picks)
    rows.to_csv(root / "sweep.csv", index=False)
    (root / "recommended_streams.json").write_text(json.dumps(picks, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--per-set", type=int, default=12)
    s.add_argument("--min-s", type=float, default=10.0)
    s.add_argument("--max-s", type=float, default=60.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--sets", default=None, help="comma-separated run_bench labels; default: all")
    r = sub.add_parser("run")
    r.add_argument("--subset", type=Path, required=True)
    r.add_argument("--device", required=True, help="cpu or cuda")
    r.add_argument("--streams", default="1,4,8")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--model", default=DEFAULT_MODEL)
    p = sub.add_parser("report")
    p.add_argument("root", type=Path)
    args = parser.parse_args()

    if args.cmd == "subset":
        build_subset(args.out.expanduser(), args.per_set, args.min_s, args.max_s, args.seed, args.sets)
    elif args.cmd == "run":
        for n in [int(x) for x in args.streams.split(",")]:
            run_one(args.subset.expanduser(), args.device, n, args.out / f"{args.device.split(':')[0]}-s{n}", args.model)
        report(args.out)
    else:
        report(args.root)


if __name__ == "__main__":
    main()
