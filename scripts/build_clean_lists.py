#!/usr/bin/env python3
"""Write scripts/clean_clips.tsv: the clips of FLEURS-he and Common Voice 17 kept by a manual review, and the reason
each other clip was left out.

The review was done clip by clip, by listening, with the clean-benchmark-ivrit reviewer; its `export` command writes
decisions.jsonl. FLEURS was reviewed at google/fleurs commit 70bb2e84b976b7e960aa89f1c648e09c59f894dd (he_il, test).
summarize.py scores <dataset>_clean on the kept clips of each run's existing CSV, so nothing is transcribed again.

    python scripts/build_clean_lists.py --decisions <clean-benchmark-ivrit>/exports/decisions.jsonl
"""

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "clean_clips.tsv"
# The 260 clips the suite scores; the reviewer's Common Voice list held a few more.
COMMON_VOICE_CLIPS = HERE / "common_voice_17_he_test.tsv"
FLEURS_CLIPS = 792
# Reviewer dataset name -> suite label
DATASETS = {"fleurs": "fleurs", "common_voice": "common_voice_17"}
REASONS = {"broken_rtl", "reading_mistake", "low_reader_skills", "formal_or_archaic", "bad_audio"}


def clip_file(dataset: str, segment_id: str) -> str:
    """The clip's audio file name, as in the metadata_path column of the results CSVs."""
    name = segment_id.split(":", 1)[1]
    return f"{name}.wav" if dataset == "fleurs" else name


def build(decisions: Path) -> list[dict]:
    suite_cv = {row["path"] for row in csv.DictReader(COMMON_VOICE_CLIPS.open(encoding="utf-8"), delimiter="\t")}
    rows, extra = {}, 0
    for line in decisions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d["dataset"] not in DATASETS:
            raise SystemExit(f"unknown dataset {d['dataset']!r}")
        label = DATASETS[d["dataset"]]
        file = clip_file(d["dataset"], d["segment_id"])
        if label == "common_voice_17" and file not in suite_cv:
            extra += 1
            continue
        if d["label"] == "keep":
            reason = ""
        elif d["label"] == "reject" and d.get("reason") in REASONS:
            reason = d["reason"]
        else:
            raise SystemExit(f"{file}: unexpected decision {d['label']!r} / {d.get('reason')!r}")
        if (label, file) in rows:
            raise SystemExit(f"{file}: reviewed twice")
        rows[(label, file)] = {"dataset": label, "file": file, "decision": d["label"], "reason": reason}

    counts = {label: sum(r["dataset"] == label for r in rows.values()) for label in DATASETS.values()}
    if counts["fleurs"] != FLEURS_CLIPS or counts["common_voice_17"] != len(suite_cv):
        raise SystemExit(f"not every clip was reviewed: {counts}")
    print(f"Skipped {extra} reviewed Common Voice clips that are not in the suite")
    return sorted(rows.values(), key=lambda r: (r["dataset"], r["file"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--decisions", type=Path, required=True)
    args = parser.parse_args()
    rows = build(args.decisions)
    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["dataset", "file", "decision", "reason"], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for label in DATASETS.values():
        kept = sum(r["dataset"] == label and r["decision"] == "keep" for r in rows)
        print(f"{label}: {kept} of {sum(r['dataset'] == label for r in rows)} kept")


if __name__ == "__main__":
    main()
