"""scripts/gpu_eval.py, aggregate_results.py and gpu_models.txt: no GPU, network or bucket."""

import json
import re
import sys

import datasets
import numpy as np
import pytest
import soundfile
import torch
import yaml

from conftest import ENGINES_DIR, REPO_ROOT

# On sys.path, not loaded by file: DataLoader workers import the module again by name.
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import aggregate_results  # noqa: E402
import gpu_eval  # noqa: E402
import result_is_current  # noqa: E402

# Writes the clips it was called with to calls.txt. Fails on the clip whose length matches FAIL_AT, if that file exists.
ENGINE = '''
from pathlib import Path

def create_app(model_path, device, **kwargs):
    here = Path(__file__).parent

    def transcribe(entries):
        lengths = [len(e["audio"]["array"]) for e in entries]
        fail_at = here / "FAIL_AT"
        if fail_at.exists() and int(fail_at.read_text()) in lengths:
            raise ValueError("bad clip")
        with open(here / "calls.txt", "a") as f:
            f.write(" ".join(map(str, lengths)) + "\\n")
        return [("שלום עולם", 0.5)] * len(entries)

    return transcribe
'''


@pytest.fixture
def setup(tmp_path):
    """Two datasets of five and one clips, 0.5 s to 2.5 s, and an engine that always answers the same."""
    manifest = {}
    for label, seconds in {"a": [1.0, 2.5, 0.5, 2.0, 1.5], "b": [1.0]}.items():
        paths = []
        for k, s in enumerate(seconds):
            paths.append(str(tmp_path / f"{label}{k}.wav"))
            soundfile.write(paths[-1], np.zeros(int(s * 16000), dtype=np.float32), 16000)
        ds = datasets.Dataset.from_dict({"audio": paths, "text": ["שלום עולם"] * (len(paths) - 1) + ["שלום לכם"]})
        ds.cast_column("audio", datasets.Audio()).save_to_disk(str(tmp_path / "data" / label))
        manifest[label] = {"hf_id": f"org/{label}", "config": None, "split": "test", "text_column": "text",
                           "revision": "abc", "durations_s": seconds}
    (tmp_path / "data" / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "x_engine.py").write_text(ENGINE, encoding="utf-8")

    def run(*extra):
        gpu_eval.main(["--engine", str(tmp_path / "x_engine.py"), "--model", "org/m", "--name", "m", "--device", "cpu",
                       "--data_dir", str(tmp_path / "data"), "--output", str(tmp_path / "out"), "--num_workers", "0",
                       *extra])
        return json.loads((tmp_path / "out" / "m_metrics.json").read_text(encoding="utf-8"))

    def calls():
        path = tmp_path / "calls.txt"
        lines = path.read_text().splitlines() if path.exists() else []
        path.unlink(missing_ok=True)
        return [[int(n) / 16000 for n in line.split()] for line in lines][1:]  # without the warm-up clip

    return tmp_path, run, calls


def test_run_writes_metrics_and_predictions(setup):
    tmp_path, run, calls = setup
    metrics = run("--batch_size", "2")
    assert calls() == [[2.5, 2.0], [1.5, 1.0], [0.5], [1.0]]  # similar lengths together, longest first
    assert metrics["datasets"]["a"]["wer"] == pytest.approx(1 / 10)
    assert metrics["datasets"]["b"]["wer"] == pytest.approx(1 / 2)
    assert metrics["wer_mean"] == pytest.approx(0.3)
    assert metrics["wer_pooled"] == pytest.approx(2 / 12)
    assert 0 < metrics["cer_mean"] < 1
    assert metrics["rtf"] == pytest.approx(3.0 / 8.5)
    rows = [json.loads(line) for line in (tmp_path / "out" / "m_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["dataset"], r["id"]) for r in rows] == [("a", k) for k in range(5)] + [("b", 0)]
    assert [r["audio_duration_s"] for r in rows[:5]] == [1.0, 2.5, 0.5, 2.0, 1.5]


def test_output_works_with_summarize(setup):
    tmp_path, run, _ = setup
    metrics = run()
    summary = gpu_eval.summarize.summarize_run(tmp_path / "out", {}, gpu_eval.evaluate_model.HebrewTextNormalizer(), 10, 0)
    assert (summary["model"], summary["engine"]) == ("org/m", "x_engine.py")
    for label in ("a", "b"):
        assert summary["datasets"][label]["wer"] == pytest.approx(metrics["datasets"][label]["wer"])
        assert summary["datasets"][label]["revision"] == "abc"


def test_resume_after_a_failure(setup):
    tmp_path, run, calls = setup
    (tmp_path / "FAIL_AT").write_text(str(int(1.5 * 16000)))
    with pytest.raises(ValueError):
        run()
    assert not (tmp_path / "out" / "m_metrics.json").exists()
    assert calls() == [[2.5], [2.0]]
    (tmp_path / "FAIL_AT").unlink()
    assert run()["datasets"]["a"]["n_utterances"] == 5
    assert calls() == [[1.5], [1.0], [0.5], [1.0]]
    run()
    assert calls() == []  # all reused
    run("--batch_size", "2")
    assert len(calls()) == 4  # other settings: not reused


def test_a_new_dataset_runs_alone(setup):
    tmp_path, run, calls = setup
    path = tmp_path / "data" / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({"a": manifest["a"]}))
    old = run()
    calls()
    assert result_is_current.is_current(old, {"a": manifest["a"]})
    assert not result_is_current.is_current(old, manifest)
    path.write_text(json.dumps(manifest))
    new = run()
    assert calls() == [[1.0]]  # only b
    assert result_is_current.is_current(new, manifest)
    assert not result_is_current.is_current(new, {**manifest, "b": {**manifest["b"], "revision": "def"}})


def test_overwrite_never_reuses_the_old_results(setup):
    tmp_path, run, calls = setup
    run()
    (tmp_path / "FAIL_AT").write_text(str(int(2.5 * 16000)))
    with pytest.raises(ValueError):
        run("--overwrite")
    (tmp_path / "FAIL_AT").unlink()
    calls()
    run()  # resumes the new run
    assert sum(map(len, calls())) == 6


def test_dry_run_limit(setup):
    _, run, calls = setup
    metrics = run("--limit", "3")
    assert metrics["limit"] == 3
    assert calls() == [[2.5], [0.5], [1.0]]
    assert metrics["datasets"]["a"]["full_audio_s"] == 7.5


def test_data_loader_workers(setup):
    _, run, _ = setup
    assert run("--num_workers", "2")["datasets"]["a"]["n_utterances"] == 5


def test_precision_is_refused_by_engines_that_ignore_it(setup):
    _, run, _ = setup
    with pytest.raises(SystemExit):
        run("--precision", "fp16")


def test_make_batches():
    durations = [300, 10, 10, 10, 40, 2]
    assert gpu_eval.make_batches(range(6), durations, 3, 100) == [[0], [4, 1], [2, 3, 5]]


def test_pick_sample_spans_the_durations():
    assert gpu_eval.pick_sample([5, 1, 4, 2, 3], 3) == [1, 4, 0]
    assert gpu_eval.pick_sample([5, 1], 4) == [1, 0]
    assert gpu_eval.pick_sample([5, 1], 1) == [0]
    assert gpu_eval.pick_sample([5, 1], 0) == []


def test_out_of_memory_splits_the_batch():
    sizes = []

    def transcribe(entries):
        sizes.append(len(entries))
        if len(entries) > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return [(entries[0], 0.1)]

    assert [t for t, _ in gpu_eval.split_on_oom(transcribe)(["a", "b", "c"])] == ["a", "b", "c"]
    assert sizes == [3, 1, 2, 1, 1]

    def always(entries):
        raise RuntimeError("CUDA failed with error out of memory")

    with pytest.raises(RuntimeError):
        gpu_eval.split_on_oom(always)(["a"])


def metrics(name, wer, labels=("a", "b"), **extra):
    per_dataset = {label: {"wer": wer, "rtf": 0.1, "full_audio_s": 3600, "n_utterances": 2} for label in labels}
    return {"name": name, "model": f"org/{name}", "wer_mean": wer, "wer_pooled": wer, "cer_mean": wer, "rtf": 0.1,
            "total_inference_time_s": 60, "wall_time_s": 90, "peak_gpu_memory_mb": 2048, "batch_size": 1,
            "precision": "native", "limit": None, "datasets": per_dataset, **extra}


def test_aggregate(tmp_path, monkeypatch, capsys):
    for m in (metrics("worse", 0.3), metrics("partial", 0.01, labels=["a"]), metrics("best", 0.1, limit=20)):
        (tmp_path / m["name"]).mkdir()
        (tmp_path / m["name"] / f"{m['name']}_metrics.json").write_text(json.dumps(m))
    monkeypatch.setattr("sys.argv", ["x", "--source", str(tmp_path), "--output", str(tmp_path / "comparison")])
    monkeypatch.setattr(aggregate_results.sys.stdout, "reconfigure", lambda **kw: None, raising=False)
    aggregate_results.main()
    rows = (tmp_path / "comparison.csv").read_text(encoding="utf-8").splitlines()
    # A model that skipped a dataset must not win the ranking.
    assert [r.split(",")[:2] for r in rows[1:]] == [["1", "best"], ["2", "worse"], ["-", "partial"]]
    text = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "0.5 h" in text  # 5 dataset runs x 3600 s x RTF 0.1
    assert "| 1 | best | org/best | 10.00 |" in text


def test_gpu_models_file():
    groups = re.findall(r"^([\w-]+) = \[", (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    registry = yaml.safe_load((REPO_ROOT / "results" / "models.yaml").read_text(encoding="utf-8"))
    files = sorted((REPO_ROOT / "scripts").glob("gpu_models*.txt"))
    lines = [line for file in files for line in file.read_text(encoding="utf-8").splitlines()]
    models = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    assert len({m[0] for m in models}) == len(models)
    for name, env, engine, model, batch_size in models:
        assert env in groups
        assert (ENGINES_DIR / f"{engine}_engine.py").exists()
        assert registry[model]["category"] == "open"
        assert int(batch_size) >= 1


def test_shell_scripts_have_unix_line_endings():
    for path in (REPO_ROOT / "scripts").glob("*.sh"):
        assert b"\r" not in path.read_bytes(), path.name
