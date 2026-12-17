"""scripts/build_hanna.py: drops exactly the listed clips, applies the listed corrections and changes nothing else."""

import csv
import importlib.util

import datasets
import pytest
from conftest import REPO_ROOT

spec = importlib.util.spec_from_file_location("build_hanna", REPO_ROOT / "scripts" / "build_hanna.py")
build_hanna = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_hanna)


def source(clips):
    rows = [
        {"audio": {"bytes": id_.encode(), "path": id_}, "transcript": text, "id": id_, "notes": "n", "speaker": "hannah"}
        for id_, text in clips
    ]
    ds = datasets.Dataset.from_list(rows)
    return ds.cast_column("audio", datasets.Audio(sampling_rate=16_000, decode=False))


def test_drops_the_listed_clips_only():
    ds = build_hanna.build(source([("c", "שלום"), ("a", ""), ("b", "תודה")]), {"a": "empty transcript"})
    assert ds["id"] == ["c", "b"] and ds["transcript"] == ["שלום", "תודה"]  # source order
    assert ds.column_names == build_hanna.COLUMNS
    assert [a["bytes"] for a in ds["audio"]] == [b"c", b"b"]  # as published, not re-encoded


@pytest.mark.parametrize(
    "clips, excluded, message",
    [
        ([("a", "שלום"), ("a", "תודה")], {}, "a: more than one clip"),
        ([("a", "שלום")], {"b": "music"}, "b: excluded, but not in the source"),
        ([("a", "שלום"), ("b", " ")], {}, "b: empty transcript"),
        ([("a", "שלום"), ("b", None)], {}, "b: empty transcript"),
    ],
)
def test_unexpected_source_is_an_error(clips, excluded, message):
    with pytest.raises(SystemExit, match=message):
        build_hanna.build(source(clips), excluded)


def test_corrections():
    clips = source([("a", "בוםם בוםם טוב"), ("b", "בוםם")])
    ds = build_hanna.build(clips, {}, [("a", "בוםם", "בום")])
    assert ds["transcript"] == ["בום בום טוב", "בוםם"]  # every occurrence, in that clip only
    assert [a["bytes"] for a in ds["audio"]] == [b"a", b"b"]


@pytest.mark.parametrize("id_, written", [("a", "ביי"), ("b", "תודה"), ("x", "שלום")])
def test_correction_that_does_not_apply_is_an_error(id_, written):
    clips = source([("a", "שלום"), ("b", "תודה")])
    with pytest.raises(SystemExit, match=f"{id_}: no .* to correct"):  # b is excluded
        build_hanna.build(clips, {"b": "music"}, [(id_, written, "כן")])


def test_corrections_list():
    rows = build_hanna.read_corrections()
    assert rows and all(id_ and written and corrected and written != corrected for id_, written, corrected in rows)
    assert not {id_ for id_, _, _ in rows} & set(build_hanna.read_excluded())


def test_excluded_list():
    with open(build_hanna.EXCLUDED, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 20 and len({row["id"] for row in rows}) == 20
    assert all(row["reason"] for row in rows)
