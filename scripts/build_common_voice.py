#!/usr/bin/env python3
"""Build the Common Voice 17 Hebrew test split from a local Common Voice download, and optionally upload it.

Mozilla took Common Voice off the Hugging Face Hub in October 2025. The first leaderboard scored the 260 clips of the
17.0 Hebrew test split; scripts/common_voice_17_he_test.tsv lists them in their original order, with the sha256 of each
MP3. Later releases hold the same files but split them differently (the 23.0 test split has 780 clips, and one of the 260
is in invalidated.tsv), so clips are chosen by this list, never by the release's own test.tsv. Any missing or different
clip is an error.

    python scripts/build_common_voice.py --corpus <path>/cv-corpus-23.0-2025-09-05/he                  # check only
    python scripts/build_common_voice.py --corpus <path>/cv-corpus-23.0-2025-09-05/he --push <repo id>  # private repo
"""

import argparse
import csv
import hashlib
from pathlib import Path

import datasets

MANIFEST = Path(__file__).resolve().parent / "common_voice_17_he_test.tsv"
SPLITS = ("validated", "invalidated", "other")  # between them, every clip of a release


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def build(corpus: Path, manifest: Path = MANIFEST) -> datasets.Dataset:
    """The manifest's clips, in its order, as published MP3 bytes. Raises SystemExit if any differs from the manifest."""
    sentences = {}
    for split in SPLITS:
        if (corpus / f"{split}.tsv").exists():
            sentences.update({row["path"]: row["sentence"] for row in read_tsv(corpus / f"{split}.tsv")})

    rows, errors = [], []
    for clip in read_tsv(manifest):
        name = clip["path"]
        file = corpus / "clips" / name
        if not file.is_file():
            errors.append(f"{name}: not in {file.parent}")
            continue
        audio = file.read_bytes()
        if hashlib.sha256(audio).hexdigest() != clip["sha256"]:
            errors.append(f"{name}: the audio differs")
        if sentences.get(name) != clip["sentence"]:
            errors.append(f"{name}: the sentence differs: {sentences.get(name)!r}")
        rows.append({"audio": {"bytes": audio, "path": name}, "sentence": clip["sentence"], "path": name})
    if errors:
        raise SystemExit("Not the clips of the 17.0 test split:\n  " + "\n  ".join(errors))

    features = datasets.Features({
        # The rate the 17.0 loading script decoded to; the files themselves are 32 kHz.
        "audio": datasets.Audio(sampling_rate=48_000),
        "sentence": datasets.Value("string"),
        "path": datasets.Value("string"),
    })
    return datasets.Dataset.from_list(rows, features=features)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, type=Path, help="The language folder: holds clips/ and the .tsv files")
    parser.add_argument("--push", metavar="REPO_ID", help="Upload to this HF dataset repo, created private")
    args = parser.parse_args()

    ds = build(args.corpus)
    print(f"{len(ds)} clips: audio and sentences match the 17.0 test split")
    if args.push:
        ds.push_to_hub(args.push, split="test", private=True)
        print(f"Uploaded to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
