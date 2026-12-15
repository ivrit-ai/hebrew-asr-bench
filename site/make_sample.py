#!/usr/bin/env python3
"""Write an example clip for the leaderboard page: the reference and every model's output for one clip.

    python site/make_sample.py --dataset ivrit_ai_eval_d1 --id 17 --title "שיחה בפודקאסט" \
        --audio clip17.opus --audio-license "ivrit.ai license, used with permission" --out site/samples/eval-d1-17.json

Reads results/<run>/<dataset>.csv for every run that has the clip. Audio-LLM prompt variants are listed separately.
--audio is copied next to the JSON. Check the dataset's license before you publish a clip: eval-d1 and
eval-whatsapp are gated on the Hub, and the page states the license given in --audio-license.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import summarize  # noqa: E402  (lookup_model and split_variant, so names match the table)


def collect_outputs(results_dir: Path, dataset: str, clip_id: int) -> tuple[str | None, list[dict]]:
    registry = yaml.safe_load((results_dir / "models.yaml").read_text(encoding="utf-8")) or {}
    reference, outputs = None, []
    for run_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        csv = run_dir / f"{dataset}.csv"
        if not csv.exists():
            continue
        df = pandas.read_csv(csv)
        row = df[df["id"] == clip_id]
        if row.empty:
            continue
        row = row.iloc[0]
        if reference is None:
            reference = str(row.get("reference_text") or "")
        model = str(row.get("model"))
        engine = Path(str(row.get("engine") or "").replace("\\", "/")).name or None
        base, variant = summarize.split_variant(model)
        entry = summarize.lookup_model(registry, base, engine)
        name = entry.get("display_name", base) + (f" @{variant}" if variant else "")
        text = row.get("predicted_text")
        outputs.append(
            {
                "model": base,
                "name": name,
                "category": entry.get("category", "unknown"),
                "run": run_dir.name,
                "text": "" if pandas.isna(text) else str(text),
            }
        )
    return reference, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--dataset", required=True, help="Dataset label, the CSV name, e.g. ivrit_ai_eval_d1")
    parser.add_argument("--id", type=int, required=True, help="Clip id (the CSV's id column)")
    parser.add_argument("--title", required=True)
    parser.add_argument("--audio", help="Audio file to show with the clip (opus or mp3)")
    parser.add_argument("--audio-license", help="Required with --audio: why this clip may be shared")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.audio and not args.audio_license:
        parser.error("--audio needs --audio-license")
    reference, outputs = collect_outputs(Path(args.results_dir), args.dataset, args.id)
    if reference is None:
        sys.exit(f"No run has clip {args.id} in {args.dataset}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample = {
        "title": args.title,
        "dataset": args.dataset,
        "clip_id": args.id,
        "audio": None,
        "reference": reference,
        "outputs": outputs,
    }
    if args.audio:
        audio = Path(args.audio)
        shutil.copy2(audio, out.parent / audio.name)
        sample["audio"] = audio.name
        sample["audio_license"] = args.audio_license
    out.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}: {len(outputs)} models")


if __name__ == "__main__":
    main()
