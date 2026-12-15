import json
import sys
from pathlib import Path

import pytest

import run_bench


@pytest.fixture(autouse=True)
def env_file(monkeypatch):
    """Never read a developer's real .env; stands in for one that holds HF_TOKEN."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(run_bench, "load_dotenv", lambda: monkeypatch.setenv("HF_TOKEN", "from-dotenv"))


def test_run_json(tmp_path, monkeypatch, capsys):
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
    assert run_bench.main() == 1
    summary = capsys.readouterr().out
    assert "Done: 3 of 5 datasets." in summary
    assert "MISSING ivrit_ai_eval_whatsapp: not accessible" in summary
    assert "MISSING saspeech: evaluate_model.py exited with code 1" in summary

    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["model"] == "m@he"
    assert meta["engine"] == "x_engine.py"
    assert set(meta["datasets"]) == {"ivrit_ai_eval_d1", "fleurs", "hebrew_speech_kan"}
    details = meta["datasets"]["fleurs"].pop("run")
    assert details["workers"] == 1 and details["batch_size"] == 1 and details["resumed"] is False
    assert details["started_at"] <= details["finished_at"]
    assert set(details["code"]) == {"commit", "modified"}
    assert "jiwer" in details["packages"]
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


def test_env_is_loaded_before_access_checks(tmp_path, monkeypatch):
    """HF_TOKEN in .env must reach the access checks, or the gated sets are skipped. A full run returns 0."""
    engine = tmp_path / "x_engine.py"
    engine.write_text("")
    tokens = []
    monkeypatch.setattr(run_bench, "collect_machine_info", lambda: {})
    monkeypatch.setattr(run_bench, "check_access", lambda ds: tokens.append(run_bench.os.environ.get("HF_TOKEN")) or True)
    monkeypatch.setattr(run_bench, "dataset_revision", lambda repo: "sha")
    monkeypatch.setattr(run_bench.subprocess, "run", lambda cmd, check: None)
    monkeypatch.setattr("sys.argv", ["run_bench.py", "--engine", str(engine), "--model", "m", "--output-dir", str(tmp_path / "r")])
    assert run_bench.main() == 0
    assert tokens == ["from-dotenv"] * 5


def test_code_version_and_packages():
    version = run_bench.code_version()
    assert version["commit"] is None or len(version["commit"]) == 40
    assert "jiwer" in run_bench.installed_packages()


def test_finished_dataset_needs_no_access(bench, monkeypatch, capsys):
    """Rerunning a finished bench offline must not report its datasets as missing."""
    first = bench("m")
    capsys.readouterr()
    monkeypatch.setattr(run_bench, "check_access", lambda ds: False)
    monkeypatch.setattr(run_bench, "is_dataset_gated", lambda ds: False)
    assert bench("m") == first
    out = capsys.readouterr().out
    assert "Done: 1 of 5 datasets." in out
    assert "MISSING fleurs" not in out


def test_reusing_results_keeps_the_machine_and_package_record(bench, tmp_path, monkeypatch):
    first = bench("m")
    (tmp_path / "run" / "machine.json").write_text('{"original": true}', encoding="utf-8")
    monkeypatch.setattr(run_bench, "installed_packages", lambda: {"sdk": "2.0"})
    assert bench("m") == first
    assert json.loads((tmp_path / "run" / "machine.json").read_text(encoding="utf-8")) == {"original": True}
    assert bench("m", "--overwrite")["datasets"]["fleurs"]["run"]["packages"] == {"sdk": "2.0"}
    assert json.loads((tmp_path / "run" / "machine.json").read_text(encoding="utf-8")) == {}
