#!/usr/bin/env python3
"""Build the cleaned test set of MosheLm/hanna (Hebrew child speech), and optionally upload it.

The source has clips that can't be scored: empty, gapped or partial transcripts, and a music clip. This drops the clips
listed in scripts/hanna_excluded.tsv, each with its reason, and keeps every other one in order, with its audio unchanged.
Transcript typos are fixed from scripts/hanna_corrections.tsv. The source commit is pinned, so a later change to the source
can't change the test set unnoticed.

    python scripts/build_hanna.py                   # check only
    python scripts/build_hanna.py --push <repo id>  # private repo
"""

import argparse
import csv
import io
from pathlib import Path

import datasets
import soundfile
from dotenv import load_dotenv

SOURCE = "MosheLm/hanna"
REVISION = "ce8ac1b978e58624950e176eb95e785d7ceade4c"
EXCLUDED = Path(__file__).resolve().parent / "hanna_excluded.tsv"
CORRECTIONS = Path(__file__).resolve().parent / "hanna_corrections.tsv"
COLUMNS = ["audio", "transcript", "id", "speaker"]


def read_excluded(path: Path = EXCLUDED) -> dict[str, str]:
    """Clip id -> why it is left out."""
    with open(path, encoding="utf-8", newline="") as f:
        return {row["id"]: row["reason"] for row in csv.DictReader(f, delimiter="\t")}


def read_corrections(path: Path = CORRECTIONS) -> list[tuple[str, str, str]]:
    """(clip id, text as written in the source, corrected text), applied in order to every occurrence in the clip."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [(row["id"], row["written"], row["corrected"]) for row in rows]


def build(
    source: datasets.Dataset, excluded: dict[str, str], corrections: list[tuple[str, str, str]] = ()
) -> datasets.Dataset:
    """The source's clips without the excluded ones, transcripts corrected, audio bytes as published. Raises SystemExit
    if the lists don't match the source."""
    ids = source["id"]
    errors = [f"{id_}: more than one clip" for id_ in sorted({i for i in ids if ids.count(i) > 1})]
    errors += [f"{id_}: excluded, but not in the source" for id_ in excluded if id_ not in ids]
    keep = [i for i, id_ in enumerate(ids) if id_ not in excluded]
    transcripts = list(source["transcript"])
    kept = {ids[i]: i for i in keep}
    for id_, written, corrected in corrections:
        if id_ not in kept or written not in (transcripts[kept[id_]] or ""):
            errors.append(f"{id_}: no {written!r} to correct")
        else:
            transcripts[kept[id_]] = transcripts[kept[id_]].replace(written, corrected)
    errors += [f"{ids[i]}: empty transcript" for i in keep if not (transcripts[i] or "").strip()]
    if errors:
        raise SystemExit("Not the expected source clips:\n  " + "\n  ".join(errors))
    # flatten_indices: write only the kept rows, not the full table plus a selection
    ds = source.select_columns(COLUMNS).select(keep).flatten_indices()
    return ds.map(lambda row, i: {"transcript": transcripts[keep[i]]}, with_indices=True)


def main():
    load_dotenv()  # HF_TOKEN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--push", metavar="REPO_ID", help="Upload to this HF dataset repo, created private")
    args = parser.parse_args()

    source = datasets.load_dataset(SOURCE, revision=REVISION, split="train")
    ds = build(source.cast_column("audio", datasets.Audio(sampling_rate=16_000, decode=False)), read_excluded(), read_corrections())
    seconds = [soundfile.info(io.BytesIO(a["bytes"])).duration for a in ds["audio"]]
    for speaker in dict.fromkeys(ds["speaker"]):
        own = [s for s, name in zip(seconds, ds["speaker"]) if name == speaker]
        print(f"{speaker}: {len(own)} clips, {sum(own) / 60:.1f} min")
    print(f"Total: {len(ds)} of {len(source)} clips, {sum(seconds) / 60:.1f} min")
    if args.push:
        ds = ds.cast_column("audio", datasets.Audio(sampling_rate=16_000))
        ds.push_to_hub(args.push, split="test", private=True)
        print(f"Uploaded to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
