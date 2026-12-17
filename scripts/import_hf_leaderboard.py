#!/usr/bin/env python3
"""Import the per-clip results of the first leaderboard (the Hugging Face Space) into results/legacy-*/.

    python scripts/import_hf_leaderboard.py

Nothing is transcribed again. summarize.py rescores the saved texts with the current normalizer, so the numbers are
comparable with new runs. A run is imported only if its reference texts equal, clip by clip, those of --reference-run.
The Space's CSVs name some models and engines inconsistently (local paths, old file names); RUNS gives the right ids.
Each run.json records the Space commit, the original folder and the date of its last commit. Existing folders are kept
unless --overwrite.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate_model import HebrewTextNormalizer  # noqa: E402
from run_bench import DATASETS  # noqa: E402

SPACE = "ivrit-ai/hebrew-transcription-leaderboard"
FW = "faster_whisper_engine.py"
NEST = "ivrit-ai-whisper-large-v3-turbo-ct2-20250403"  # this folder also holds five other runs as subfolders
# Folder in the Space: (model id, engine file)
RUNS = {
    "amazon-transcribe-batch": ("batch", "amazon_transcribe_engine.py"),
    "amazon-transcribe-stream": ("stream", "amazon_transcribe_engine.py"),
    "deepgram-20260503": ("nova-3", "deepgram_engine.py"),
    "elevenlabs-scribe-v1": ("scribe_v1", "elevenlabs_engine.py"),
    "faster-whisper-ivrit-ai-v2-d3-e3": ("ivrit-ai/faster-whisper-v2-d3-e3", FW),
    "faster-whisper-ivrit-ai-v2-d4": ("ivrit-ai/faster-whisper-v2-d4", FW),
    "faster-whisper-large-v2": ("large-v2", FW),
    "faster-whisper-large-v3": ("large-v3", FW),
    "faster-whisper-large-v3-turbo": ("large-v3-turbo", FW),
    "google-speech": ("google-speech", "google_speech_engine.py"),
    f"{NEST}/ivrit-ai-whisper-large-v3-20250513": ("ivrit-ai/whisper-large-v3-ct2-20250513", FW),
    f"{NEST}/ivrit-ai-whisper-large-v3-ct2-20250403": ("ivrit-ai/whisper-large-v3-ct2-20250403", FW),
    f"{NEST}/ivrit-ai-whisper-large-v3-ct2-20250209": ("ivrit-ai/whisper-large-v3-ct2-20250209", FW),
    f"{NEST}/ivrit-ai-whisper-large-v3-turbo-20250513": ("ivrit-ai/whisper-large-v3-turbo-ct2-20250513", FW),
    f"{NEST}/ivrit-ai-whisper-large-v3-turbo-ct2-20250209": ("ivrit-ai/whisper-large-v3-turbo-ct2-20250209", FW),
    NEST: ("ivrit-ai/whisper-large-v3-turbo-ct2-20250403", FW),
    "nemotron-3.5-asr-streaming-0.6b": ("nvidia/nemotron-3.5-asr-streaming-0.6b", "nemotron_asr_engine.py"),
    "openai-gpt-4o-mini-transcribe": ("gpt-4o-mini-transcribe", "openai_api_engine.py"),
    "openai-gpt-4o-transcribe": ("gpt-4o-transcribe", "openai_api_engine.py"),
    "soniox-20260503": ("soniox-stt-2026-05", "soniox_engine.py"),
    "soniox-stt-async-v6": ("stt-async-v6", "soniox_engine.py"),
    "soniox-stt-rt-v6": ("stt-rt-v6", "soniox_engine.py"),
    "yoob-asr-pro-v1": ("yoob-asr-pro-v1", "yoob_engine.py"),
    "zipformer2-66m-streaming-he": ("thewh1teagle/zipformer2-66m-streaming-he", "sherpa_onnx_streaming_engine.py"),
}


def main() -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-run", default="soniox-stt-async-v6", help="Run whose clips the old ones must match")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    space = api.space_info(SPACE)
    files = {f.rfilename for f in space.siblings}
    unknown = {p.removeprefix("results/accuracy/").rpartition("/")[0] for p in files if p.startswith("results/accuracy/")} - RUNS.keys()
    if unknown:
        print(f"Warning: not in RUNS, skipped: {sorted(unknown)}")
    normalizer = HebrewTextNormalizer()

    def references(df):
        return [normalizer(str(t)) for t in df.sort_values("id")["reference_text"].fillna("")]

    expected = {}
    for _, _, label in DATASETS:
        reference = ROOT / "results" / args.reference_run / f"{label}.csv"
        if not reference.exists():
            print(f"Warning: {args.reference_run} has no {label}; old {label} results are imported unchecked")
            continue
        expected[label] = references(pandas.read_csv(reference))
    sources = {label: (ds.split(":")[0], config, ds.split(":")[1]) for ds, config, label in DATASETS}

    failed = False
    for folder, (model, engine) in RUNS.items():
        out = ROOT / "results" / f"legacy-{folder.rpartition('/')[2]}"
        if (out / "run.json").exists() and not args.overwrite:
            print(f"{out.name}: exists, kept")
            continue
        paths = sorted(p for p in files if p.rpartition("/")[0] == f"results/accuracy/{folder}" and p.endswith(".csv"))
        info = {i.path: i for i in api.get_paths_info(SPACE, paths, repo_type="space", expand=True, revision=space.sha)}
        datasets, frames = {}, {}
        for path in paths:
            label = Path(path).stem
            df = pandas.read_csv(hf_hub_download(SPACE, path, repo_type="space", revision=space.sha))
            if label in expected and references(df) != expected[label]:
                print(f"ERROR {folder}/{label}: reference texts differ from {args.reference_run}; not imported")
                failed = True
                continue
            hf_id, config, split = sources.get(label, (None, None, None))
            date = info[path].last_commit.date.date().isoformat()
            datasets[label] = {"hf_id": hf_id, "config": config, "split": split, "revision": None, "date": date}
            original = {c: sorted(map(str, df[c].dropna().unique())) for c in ("model", "engine") if c in df}
            datasets[label]["original"] = original
            frames[label] = df.assign(model=model, engine=engine)
        if not frames:
            continue
        out.mkdir(parents=True, exist_ok=True)
        for label, df in frames.items():
            df.to_csv(out / f"{label}.csv", index=False, encoding="utf-8")
        run = {
            "model": model,
            "engine": engine,
            "date": max(d["date"] for d in datasets.values()),
            "source": {"space": SPACE, "revision": space.sha, "folder": f"results/accuracy/{folder}",
                       "note": "date is the last commit of the file in the Space, not the day it was transcribed"},
            "datasets": datasets,
        }
        (out / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{out.name}: {model} ({engine}), {run['date']}, {len(frames)} datasets")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
