"""Tests for the harness: the pinned normalizer, process_entry's contract with engines, and the batch path."""

import hashlib
import inspect
import json
import os
import queue
import runpy
import threading

import gzip
from types import SimpleNamespace as NS

import datasets
import numpy as np
import pandas
import pytest

import evaluate_model
from conftest import make_entry

# Changing the normalizer makes new WER incomparable with every published row. If this fails on purpose,
# re-score all results with summarize.py and say so on the leaderboard.
NORMALIZER_SOURCE_SHA256 = "4c525a8ffe38ef48c9857bbad181d4ef983aa4a6a9c43363eec2cf3fd87af909"

GOLDEN = [
    ("שָׁלוֹם עוֹלָם", "שלום עולם"),
    ("צה\"ל ו־צה״ל ו“צה”ל", "צהל ו צהל וצהל"),
    ("ת'אמת, זה 100%!", "תאמת זה 100"),
    ("‏שלום‎ ﻿עולם", "שלום עולם"),
    ("Hello, WORLD.", "hello world"),
    ("  רווחים   כפולים ", "רווחים כפולים"),
    ("", ""),
]


def normalizer_source():
    return "".join(
        inspect.getsource(obj)
        for obj in (
            evaluate_model.clean_some_unicode_from_text,
            evaluate_model.remove_niqqud,
            evaluate_model.HebrewTextNormalizer,
        )
    )


def test_normalizer_source_is_pinned():
    digest = hashlib.sha256(normalizer_source().encode("utf-8")).hexdigest()
    assert digest == NORMALIZER_SOURCE_SHA256


@pytest.mark.parametrize("raw,expected", GOLDEN)
def test_normalizer_golden(raw, expected):
    assert evaluate_model.HebrewTextNormalizer()(raw).strip() == expected


def fake_engine(log):
    def transcribe(entries):
        log.append(entries)
        return [(e["text"], 0.5) for e in entries]

    return transcribe


def test_process_entry_always_passes_a_list():
    log = []
    entry = make_entry(2.0, text="שלום עולם")
    rows = evaluate_model.process_entry((7, entry, fake_engine(log), "text", evaluate_model.HebrewTextNormalizer(), None))
    assert isinstance(log[0], list) and len(log[0]) == 1
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == 7
    assert row["wer"] == 0.0
    assert row["audio_duration"] == pytest.approx(2.0)
    assert row["transcription_time"] == 0.5


def test_process_entry_tolerates_single_tuple_return():
    entry = make_entry(text="שלום")
    rows = evaluate_model.process_entry(
        (0, entry, lambda entries: ("שלום", 0.1), "text", evaluate_model.HebrewTextNormalizer(), None)
    )
    assert rows[0]["wer"] == 0.0


def test_process_entry_rejects_single_entry_engines():
    """An engine written for one entry gets a list and fails: the bug fixed in nine older engines."""

    def single_entry_engine(entry):
        return entry["audio"]["array"], 0.0

    with pytest.raises(TypeError):
        evaluate_model.process_entry(
            (0, make_entry(), single_entry_engine, "text", evaluate_model.HebrewTextNormalizer(), None)
        )


def test_evaluate_model_batches_and_metadata():
    entries = [make_entry(1.0, text=t) for t in ["אחת", "שתיים", "שלוש"]]
    for i, e in enumerate(entries):
        e["speaker"] = f"s{i}"
    ds = datasets.Dataset.from_list(entries)
    log = []
    df = evaluate_model.evaluate_model(fake_engine(log), ds, "text", num_workers=2, batch_size=2)
    assert sorted(len(b) for b in log) == [1, 2]
    assert list(df["id"]) == [0, 1, 2]
    assert list(df["metadata_speaker"]) == ["s0", "s1", "s2"]
    assert evaluate_model.calculate_final_metrics(df).wer == 0.0


@pytest.mark.parametrize("batch_size", [1, 2])
def test_mp_workers_keep_dataset_indices(tmp_path, monkeypatch, batch_size):
    """Round-robin shards are not consecutive: each row's id must still be its index in the dataset."""
    engine = tmp_path / "x_engine.py"
    engine.write_text("def create_app(**kwargs):\n    return lambda entries: [(e['text'], 0.5) for e in entries]\n")
    texts = ["אחת", "שתיים", "שלוש", "ארבע", "חמש"]
    ds = datasets.Dataset.from_list([make_entry(0.1, text=t) for t in texts])
    monkeypatch.setattr(evaluate_model, "load_eval_dataset", lambda *args: ds)

    rows = []
    for rank, shard in enumerate([[0, 2, 4], [1, 3]]):
        results = queue.Queue()
        evaluate_model._mp_worker(
            rank, "cpu", str(engine), {"model_path": "m"}, "ds", None, "test", shard, "text", None, batch_size, results
        )
        while (result := results.get_nowait()) is not None:
            assert not isinstance(result, Exception), result
            rows.extend(result)
    assert {r["id"]: r["reference_text"] for r in rows} == dict(enumerate(texts))
    assert len(rows) == len(texts)


def test_calculate_final_metrics_corpus_wer():
    df = pandas.DataFrame(
        {
            "id": [0, 1],
            "reference_text": ["אחת שתיים שלוש", "ארבע"],
            "predicted_text": ["אחת שתיים", None],
        }
    )
    # 1 deletion + 1 deletion over 4 reference words
    assert evaluate_model.calculate_final_metrics(df).wer == pytest.approx(0.5)


def test_process_entry_stores_engine_extra_columns():
    entry = make_entry(text="שלום")
    rows = evaluate_model.process_entry(
        (
            0,
            entry,
            lambda entries: [("שלום", 0.2, {"ttft_s": 0.31, "mode": "realtime"})],
            "text",
            evaluate_model.HebrewTextNormalizer(),
            None,
        )
    )
    assert rows[0]["engine_ttft_s"] == 0.31
    assert rows[0]["engine_mode"] == "realtime"
    assert rows[0]["wer"] == 0.0


@pytest.mark.parametrize(
    "config,revision,expected",
    [
        (None, None, {"trust_remote_code": True}),
        ("he_il", "abc123", {"trust_remote_code": True, "name": "he_il", "revision": "abc123"}),
    ],
)
def test_load_eval_dataset_pins_revision(monkeypatch, config, revision, expected):
    calls = []
    monkeypatch.setattr(evaluate_model.datasets, "load_dataset", lambda path, **kw: calls.append((path, kw)) or {"test": "ds"})
    assert evaluate_model.load_eval_dataset("google/fleurs", config, "test", revision) == "ds"
    assert calls == [("google/fleurs", expected)]


@pytest.mark.parametrize("sr", [8000, 16000, 44100])
@pytest.mark.parametrize("silence", [0.0, 1.5])
@pytest.mark.parametrize("noise", [0.0, 0.002])
def test_speech_start(sr, silence, noise):
    rng = np.random.default_rng(0)
    lead, speech = int(silence * sr), 2 * sr
    audio = rng.standard_normal(lead + speech) * noise
    audio[lead:] += rng.standard_normal(speech) * 0.1
    assert evaluate_model.speech_start_seconds(audio, sr) == pytest.approx(silence, abs=0.05)


def test_speech_start_ignores_a_click_and_handles_no_speech():
    sr = 16000
    audio = np.zeros(3 * sr)
    audio[sr // 2 : sr // 2 + 160] = 0.5  # 10 ms click
    audio[2 * sr :] = np.random.default_rng(0).standard_normal(sr) * 0.1
    assert evaluate_model.speech_start_seconds(audio, sr) == pytest.approx(2.0, abs=0.05)
    assert evaluate_model.speech_start_seconds(np.zeros(sr), sr) is None
    assert evaluate_model.speech_start_seconds(np.zeros(10), sr) is None


def test_process_entry_records_speech_start():
    row = evaluate_model.process_entry(
        (0, make_entry(1.0), fake_engine([]), "text", evaluate_model.HebrewTextNormalizer(), None)
    )[0]
    assert row["speech_start_s"] == pytest.approx(0.0, abs=0.05)


TEXTS = ["אחת", "שתיים", "שלוש", "ארבע", "חמש", "שש"]


def small_dataset():
    return datasets.Dataset.from_list([make_entry(0.1, text=t) for t in TEXTS])


def test_audio_is_loaded_only_when_needed():
    """Decoding the whole dataset up front took over 6 GB on saspeech."""
    ds, lock = small_dataset(), threading.Lock()
    held, peak = [0], [0]

    class Counting:
        def __len__(self):
            return len(ds)

        def __getitem__(self, i):
            with lock:
                held[0] += 1
                peak[0] = max(peak[0], held[0])
            return ds[i]

    def transcribe(entries):
        with lock:
            held[0] -= len(entries)
        return [(e["text"], 0.5) for e in entries]

    df = evaluate_model.evaluate_model(transcribe, Counting(), "text", num_workers=2)
    assert list(df["reference_text"]) == TEXTS
    assert peak[0] <= 2


@pytest.mark.parametrize("batch_size", [1, 2])
def test_resume_skips_done_entries(batch_size):
    done = [
        evaluate_model.process_batch(
            [i], [make_entry(0.1, text=TEXTS[i])], fake_engine([]), "text", evaluate_model.HebrewTextNormalizer(), None
        )[0]
        for i in (0, 3)
    ]
    log, saved = [], []
    df = evaluate_model.evaluate_model(
        fake_engine(log), small_dataset(), "text", 2, batch_size=batch_size, done_rows=done, on_rows=saved.extend
    )
    assert sorted(e["text"] for batch in log for e in batch) == sorted(TEXTS[i] for i in (1, 2, 4, 5))
    assert sorted(r["id"] for r in saved) == [1, 2, 4, 5]
    assert list(df["id"]) == list(range(6)) and list(df["reference_text"]) == TEXTS


def test_failure_stops_sending_the_rest():
    sent = []

    def transcribe(entries):
        sent.extend(entries)
        if len(sent) == 2:
            raise RuntimeError("no credit")
        return [(e["text"], 0.5) for e in entries]

    saved = []
    ds = datasets.Dataset.from_list([make_entry(0.1, text="אחת") for _ in range(200)])
    with pytest.raises(RuntimeError, match="no credit"):
        evaluate_model.evaluate_model(transcribe, ds, "text", num_workers=1, on_rows=saved.extend)
    assert len(sent) < 200
    assert 0 in {r["id"] for r in saved}


def run_script(monkeypatch, engine, output, *extra):
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: {"test": small_dataset()})
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr("sys.argv", ["evaluate_model.py", "--engine", str(engine), "--model", "m",
                                     "--dataset", "x:test:text", "--output", str(output), *extra])
    runpy.run_path(evaluate_model.__file__, run_name="__main__")


def test_interrupted_run_resumes(tmp_path, monkeypatch):
    log = tmp_path / "log.txt"
    log.write_text("", encoding="utf-8")
    engine = tmp_path / "x_engine.py"
    body = """
def create_app(**kwargs):
    def transcribe(entries):
        with open({log!r}, "a", encoding="utf-8") as f:
            f.write(entries[0]["text"] + "\\n")
        if FAIL and entries[0]["text"] == {bad!r}:
            raise RuntimeError("killed")
        return [(e["text"], 0.5, {{"mode": "batch", "raw_response": {{"words": [e["text"]]}}}}) for e in entries]
    return transcribe
""".format(log=str(log), bad=TEXTS[3])
    output = tmp_path / "out.csv"
    partial = tmp_path / "out.csv.partial.jsonl"

    engine.write_text("FAIL = True\n" + body, encoding="utf-8")
    with pytest.raises(RuntimeError, match="killed"):
        run_script(monkeypatch, engine, output)
    assert not output.exists()
    saved = [json.loads(line)["id"] for line in partial.read_text(encoding="utf-8").splitlines()[1:]]
    assert {0, 1, 2} <= set(saved) and 3 not in saved
    with open(partial, "a", encoding="utf-8") as f:
        f.write('{"id": 5, "refer')  # killed in the middle of a write

    log.write_text("", encoding="utf-8")
    engine.write_text("FAIL = False\n" + body, encoding="utf-8")
    run_script(monkeypatch, engine, output)
    assert log.read_text(encoding="utf-8").split() == [t for i, t in enumerate(TEXTS) if i not in saved]
    df = pandas.read_csv(output)
    assert list(df["id"]) == list(range(6)) and list(df["predicted_text"]) == TEXTS
    assert set(df["model"]) == {"m"} and set(df["engine_mode"]) == {"batch"}
    assert df["finished_at"].notna().all()
    # Full responses of both sessions, in their own file rather than in the table.
    assert not [c for c in df.columns if "raw_response" in c]
    with gzip.open(tmp_path / "out.responses.jsonl.gz", "rt", encoding="utf-8") as f:
        assert [json.loads(line) for line in f] == [{"id": i, "response": {"words": [t]}} for i, t in enumerate(TEXTS)]
    assert not partial.exists()


def test_partial_results_of_another_run_are_not_reused(tmp_path, capsys):
    first = evaluate_model.PartialResults(str(tmp_path / "o.csv"), {"model": "a", "revision": "1"})
    first.start()
    first.add([{"id": 0, "wer": np.float64(0.5)}])
    same = evaluate_model.PartialResults(str(tmp_path / "o.csv"), {"model": "a", "revision": "1"})
    same.load()
    assert same.rows == [{"id": 0, "wer": 0.5}]
    other = evaluate_model.PartialResults(str(tmp_path / "o.csv"), {"model": "a", "revision": "2"})
    other.load()
    assert other.rows == []
    assert "different run" in capsys.readouterr().out


def test_to_jsonable_handles_sdk_objects():
    import dataclasses
    import enum

    class Status(enum.Enum):
        DONE = "done"

    @dataclasses.dataclass
    class Word:
        text: str
        status: Status

    class Pydantic:
        def model_dump(self, exclude_none):
            assert exclude_none
            return {"words": [Word("שלום", Status.DONE)], "audio": b"123"}

    assert evaluate_model.to_jsonable(NS(a=Pydantic(), _private=1, n=np.float64(0.5))) == {
        "a": {"words": [{"text": "שלום", "status": "done"}], "audio": "<3 bytes>"},
        "n": 0.5,
    }


def test_unserializable_response_does_not_lose_the_transcript():
    class Broken:
        def model_dump(self, **kwargs):
            raise ValueError("nope")

    row = evaluate_model.process_entry(
        (0, make_entry(text="שלום"), lambda entries: [("שלום", 0.1, {"raw_response": Broken()})], "text",
         evaluate_model.HebrewTextNormalizer(), None)
    )[0]
    assert row["wer"] == 0.0
    assert row["raw_response"] == {"unserializable": "Broken: nope"}


def test_overwriting_removes_stale_responses(tmp_path):
    stale = tmp_path / "o.responses.jsonl.gz"
    stale.write_bytes(b"old")
    evaluate_model.save_responses(pandas.DataFrame({"id": [0]}), str(tmp_path / "o.csv"))
    assert not stale.exists()


def test_clip_without_a_response_is_null(tmp_path):
    output = str(tmp_path / "o.csv")
    df = evaluate_model.save_responses(pandas.DataFrame([{"id": 0, "raw_response": {"a": 1}}, {"id": 1}]), output)
    assert list(df.columns) == ["id"]
    with gzip.open(evaluate_model.responses_path(output), "rt", encoding="utf-8") as f:
        assert f.read().splitlines() == ['{"id": 0, "response": {"a": 1}}', '{"id": 1, "response": null}']


def test_half_an_emoji_can_be_saved(tmp_path):
    """A streamed message can end in the middle of a surrogate pair, which UTF-8 files can't hold."""
    half = json.loads('"\\ud83d"')
    row = evaluate_model.process_entry(
        (0, make_entry(text="שלום"), lambda entries: [("שלום" + half, 0.1, {"raw_response": {"t": half, "p": float("nan")}})],
         "text", evaluate_model.HebrewTextNormalizer(), None)
    )[0]
    assert row["predicted_text"] == "שלום?" and row["raw_response"] == {"t": "?", "p": None}
    partial = evaluate_model.PartialResults(str(tmp_path / "o.csv"), {"model": "m"})
    partial.start()
    partial.add([row])
    partial.load()
    assert partial.rows[0]["raw_response"] == {"t": "?", "p": None}


def test_response_files_are_gitignored():
    import pathlib

    ignored = (pathlib.Path(evaluate_model.__file__).parent / ".gitignore").read_text(encoding="utf-8").split()
    assert {"*.responses.jsonl.gz", "*.partial.jsonl"} <= set(ignored)


def test_replace_file_waits_for_a_lock(tmp_path, monkeypatch):
    """Windows refuses to replace a file that Dropbox or a reader has open; the run must not die of that."""
    source, target = tmp_path / "new", tmp_path / "old"
    source.write_text("new")
    target.write_text("old")
    real, calls = os.replace, []

    def locked_twice(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError(5, "Access is denied")
        return real(a, b)

    monkeypatch.setattr(evaluate_model.os, "replace", locked_twice)
    monkeypatch.setattr(evaluate_model.time, "sleep", lambda s: None)
    evaluate_model.replace_file(source, target)
    assert target.read_text() == "new" and len(calls) == 3

    source.write_text("newer")
    calls.clear()
    with pytest.raises(PermissionError):
        evaluate_model.replace_file(source, target, wait_s=0)
