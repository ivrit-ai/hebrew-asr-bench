"""scripts/build_common_voice.py: only the exact clips of the 17.0 test split may be built."""

import csv
import hashlib
import importlib.util

import datasets
import pytest
from conftest import REPO_ROOT

spec = importlib.util.spec_from_file_location("build_common_voice", REPO_ROOT / "scripts" / "build_common_voice.py")
build_common_voice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_common_voice)

CLIPS = {"b.mp3": 'אמר "שלום', "a.mp3": "תודה"}  # a lone quote, as in real sentences; not in alphabetical order


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "clips").mkdir()
    for name in [*CLIPS, "extra.mp3"]:
        (tmp_path / "clips" / name).write_bytes(name.encode())
    (tmp_path / "validated.tsv").write_text(f"path\tsentence\na.mp3\t{CLIPS['a.mp3']}\nextra.mp3\tעוד\n", encoding="utf-8")
    (tmp_path / "invalidated.tsv").write_text(f"path\tsentence\nb.mp3\t{CLIPS['b.mp3']}\n", encoding="utf-8")
    lines = [f"{name}\t{hashlib.sha256(name.encode()).hexdigest()}\t{text}\n" for name, text in CLIPS.items()]
    (tmp_path / "manifest.tsv").write_text("path\tsha256\tsentence\n" + "".join(lines), encoding="utf-8")
    return tmp_path


def test_builds_the_listed_clips_in_order(corpus):
    ds = build_common_voice.build(corpus, corpus / "manifest.tsv")
    assert ds["path"] == list(CLIPS) and ds["sentence"] == list(CLIPS.values())
    assert ds.features["audio"].sampling_rate == 48_000
    raw = ds.cast_column("audio", datasets.Audio(decode=False))["audio"]
    assert [a["bytes"] for a in raw] == [name.encode() for name in CLIPS]  # as published, not re-encoded


def test_any_difference_is_an_error(corpus):
    (corpus / "clips" / "a.mp3").write_bytes(b"other audio")
    with pytest.raises(SystemExit, match="a.mp3: the audio differs"):
        build_common_voice.build(corpus, corpus / "manifest.tsv")
    (corpus / "clips" / "a.mp3").unlink()
    with pytest.raises(SystemExit, match="a.mp3: not in"):
        build_common_voice.build(corpus, corpus / "manifest.tsv")


def test_changed_sentence_is_an_error(corpus):
    (corpus / "invalidated.tsv").write_text("path\tsentence\nb.mp3\tאחר\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="b.mp3: the sentence differs"):
        build_common_voice.build(corpus, corpus / "manifest.tsv")


def test_manifest_is_the_17_0_test_split():
    with open(build_common_voice.MANIFEST, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    assert len({row["path"] for row in rows}) == len(rows) == 260
    assert all(len(row["sha256"]) == 64 and row["sentence"] for row in rows)
