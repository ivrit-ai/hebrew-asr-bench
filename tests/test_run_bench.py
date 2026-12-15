import json
import sys
from pathlib import Path

import pytest

import run_bench


def test_run_json(tmp_path, monkeypatch):
    engine = tmp_path / "x_engine.py"
    engine.write_text("")
    out = tmp_path / "results" / "run1"
    calls = []

    monkeypatch.setattr(run_bench, "collect_machine_info", lambda: {"cpu_count": 1})
    # The second dataset is "inaccessible", the third fails: neither may appear in run.json.
    monkeypatch.setattr(run_bench, "check_access", lambda ds: not ds.startswith("ivrit-ai/eval-whatsapp"))
    monkeypatch.setattr(run_bench, "is_dataset_gated", lambda ds: True)
    monkeypatch.setattr(run_bench, "dataset_revision", lambda repo: f"sha-{repo}")

    def fake_run(cmd, check):
        calls.append(cmd)
        if "upai-inc/saspeech:test:text" in cmd:
            raise run_bench.subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(run_bench.subprocess, "run", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        ["run_bench.py", "--engine", str(engine), "--model", "m@he", "--output-dir", str(out)],
    )
    run_bench.main()

    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["model"] == "m@he"
    assert meta["engine"] == "x_engine.py"
    assert set(meta["datasets"]) == {"ivrit_ai_eval_d1", "fleurs", "hebrew_speech_kan"}
    assert meta["datasets"]["fleurs"] == {
        "hf_id": "google/fleurs",
        "config": "he_il",
        "split": "test",
        "revision": "sha-google/fleurs",
        "date": run_bench.datetime.date.today().isoformat(),
    }
    assert meta["date"] == run_bench.datetime.date.today().isoformat()
    assert meta["datasets"]["hebrew_speech_kan"]["split"] == "validation"
    assert len(calls) == 4
    # Run through the interpreter: Windows cannot execute evaluate_model.py directly.
    assert all(c[0] == sys.executable and Path(c[1]).is_absolute() and Path(c[1]).is_file() for c in calls)
    fleurs_cmd = next(c for c in calls if "google/fleurs:test:transcription" in c)
    assert fleurs_cmd[fleurs_cmd.index("--name") + 1] == "he_il"
    assert fleurs_cmd[fleurs_cmd.index("--revision") + 1] == "sha-google/fleurs"  # loads the recorded commit


@pytest.fixture
def bench(tmp_path, monkeypatch):
    engine = tmp_path / "x_engine.py"
    engine.write_text("")
    out = tmp_path / "run"
    runs = []
    monkeypatch.setattr(run_bench, "collect_machine_info", lambda: {})
    monkeypatch.setattr(run_bench, "check_access", lambda ds: ds.startswith("google/fleurs"))
    monkeypatch.setattr(run_bench, "dataset_revision", lambda repo: f"rev{len(runs)}")

    def fake_run(cmd, check):
        runs.append(cmd)
        output = cmd[cmd.index("--output") + 1]
        if "--overwrite" in cmd or not run_bench.os.path.exists(output):
            open(output, "w").close()

    monkeypatch.setattr(run_bench.subprocess, "run", fake_run)

    def run(model, *extra):
        monkeypatch.setattr("sys.argv", ["run_bench.py", "--engine", str(engine), "--model", model, "--output-dir", str(out), *extra])
        run_bench.main()
        return json.loads((out / "run.json").read_text(encoding="utf-8"))

    return run


def test_reused_csv_keeps_its_metadata(bench):
    first = bench("m")
    again = bench("m")  # no --overwrite: evaluate_model reuses the CSV
    assert again["datasets"]["fleurs"] == first["datasets"]["fleurs"]
    assert first["datasets"]["fleurs"]["revision"] == "rev0"


def test_other_model_in_same_dir_is_refused(bench):
    bench("m")
    with pytest.raises(SystemExit, match="holds results for 'm'"):
        bench("other")


def test_overwrite_replaces_other_model(bench):
    bench("m")
    meta = bench("other", "--overwrite")
    assert meta["model"] == "other"
    assert meta["datasets"]["fleurs"]["revision"] == "rev1"
