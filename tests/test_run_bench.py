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
    assert "Done: 7 of 9 datasets." in summary
    assert "MISSING ivrit_ai_eval_whatsapp: not accessible" in summary
    assert "MISSING saspeech: evaluate_model.py exited with code 1" in summary

    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["model"] == "m@he"
    assert meta["engine"] == "x_engine.py"
    ran = {"ivrit_ai_eval_d1", "fleurs", "hebrew_speech_kan", "common_voice_17", "hanna", "huji_corpus", "reversim"}
    assert set(meta["datasets"]) == ran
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
    assert len(calls) == 8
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
    assert tokens == ["from-dotenv"] * len(run_bench.DATASETS)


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
    assert "Done: 1 of 9 datasets." in out
    assert "MISSING fleurs" not in out


def test_reusing_results_keeps_the_machine_and_package_record(bench, tmp_path, monkeypatch):
    first = bench("m")
    (tmp_path / "run" / "machine.json").write_text('{"original": true}', encoding="utf-8")
    monkeypatch.setattr(run_bench, "installed_packages", lambda: {"sdk": "2.0"})
    assert bench("m") == first
    assert json.loads((tmp_path / "run" / "machine.json").read_text(encoding="utf-8")) == {"original": True}
    assert bench("m", "--overwrite")["datasets"]["fleurs"]["run"]["packages"] == {"sdk": "2.0"}
    assert json.loads((tmp_path / "run" / "machine.json").read_text(encoding="utf-8")) == {}


@pytest.mark.parametrize("error", [ConnectionError("offline"), OSError("offline")])
def test_unfinished_dataset_offline_is_missing_not_a_crash(bench, monkeypatch, capsys, error):
    bench("m")
    api = run_bench.HfApi
    monkeypatch.setattr(api, "auth_check", lambda *a, **k: (_ for _ in ()).throw(error))
    monkeypatch.setattr(run_bench, "check_access", lambda ds: False)
    bench("m")
    out = capsys.readouterr().out
    assert "MISSING ivrit_ai_eval_d1: not accessible" in out
    assert "MISSING fleurs" not in out


def test_interrupted_overwrite_is_resumed(tmp_path, monkeypatch, capsys):
    """Runs the real evaluate_model.py, so the two scripts must agree on what an interrupted run looks like."""
    import runpy

    import datasets
    import pandas
    from test_evaluate import TEXTS, small_dataset

    engine = tmp_path / "x_engine.py"
    log = tmp_path / "log.txt"
    out = tmp_path / "run"
    body = """
def create_app(**kwargs):
    def transcribe(entries):
        text = entries[0]["text"]
        if STOP_AT == text:
            raise RuntimeError("killed")
        with open({log!r}, "a", encoding="utf-8") as f:
            f.write(text + "\\n")
        return [(PREFIX + text, 0.5)]
    return transcribe
""".format(log=str(log))
    head = iter(["rev-1", "rev-2", "rev-3"])
    monkeypatch.setattr(run_bench, "collect_machine_info", lambda: {})
    monkeypatch.setattr(run_bench, "is_dataset_gated", lambda ds: False)
    monkeypatch.setattr(run_bench, "check_access", lambda ds: ds.startswith("google/fleurs"))
    monkeypatch.setattr(run_bench, "dataset_revision", lambda repo: next(head))
    small = small_dataset().rename_column("text", "transcription").add_column("text", TEXTS)
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: {"test": small})
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)

    def in_process(cmd, check):
        monkeypatch.setattr("sys.argv", cmd[1:])
        try:
            runpy.run_path(cmd[1], run_name="__main__")
        except RuntimeError:
            raise run_bench.subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(run_bench.subprocess, "run", in_process)

    def run(prefix, stop_at, *extra):
        engine.write_text(f"PREFIX = {prefix!r}\nSTOP_AT = {stop_at!r}\n{body}", encoding="utf-8")
        log.write_text("", encoding="utf-8")
        monkeypatch.setattr(
            "sys.argv", ["run_bench.py", "--engine", str(engine), "--model", "m", "--output-dir", str(out), *extra]
        )
        run_bench.main()
        fleurs = json.loads((out / "run.json").read_text(encoding="utf-8"))["datasets"]["fleurs"]
        predicted = list(pandas.read_csv(out / "fleurs.csv")["predicted_text"])
        return fleurs, predicted, log.read_text(encoding="utf-8").split()

    fleurs, old, _ = run("old", None)
    assert fleurs["revision"] == "rev-1" and fleurs["run"]["resumed"] is False

    fleurs, predicted, before = run("new", TEXTS[3], "--overwrite")
    assert predicted == old and fleurs["revision"] == "rev-1"  # untouched until the new run is complete

    fleurs, predicted, after = run("new", None)
    assert predicted == ["new" + t for t in TEXTS]
    assert sorted(before + after) == sorted(TEXTS)  # every clip was paid for once
    assert fleurs["revision"] == "rev-2" and fleurs["run"]["resumed"] is True  # the revision the run began with

    again, predicted_again, calls = run("other", None)
    assert (again, predicted_again, calls) == (fleurs, predicted, [])


@pytest.mark.parametrize("content", ["", "not json\n", '{"model": "m"}\n', '{"model": "other"}\n{"id": 0}\n', "[]\n{}\n"])
def test_partial_file_without_clips_of_this_run_is_not_resumed(tmp_path, content):
    output = tmp_path / "o.csv"
    assert run_bench.interrupted_run(str(output), {"model": "m"}) is None
    (tmp_path / "o.csv.partial.jsonl").write_text(content, encoding="utf-8")
    assert run_bench.interrupted_run(str(output), {"model": "m"}) is None


def test_select_datasets_keeps_the_given_order():
    picked = run_bench.select_datasets("reversim, hanna")
    assert [entry[2] for entry in picked] == ["reversim", "hanna"]
    assert run_bench.select_datasets(None) == run_bench.DATASETS


@pytest.mark.parametrize("labels", ["nope", "hanna,nope", ","])
def test_select_datasets_rejects_unknown_labels(labels):
    with pytest.raises(SystemExit, match="Unknown dataset labels"):
        run_bench.select_datasets(labels)


def test_datasets_option_runs_only_those(bench, monkeypatch):
    monkeypatch.setattr(run_bench, "check_access", lambda ds: True)
    meta = bench("m", "--datasets", "fleurs,ivrit_ai_eval_d1")
    assert list(meta["datasets"]) == ["fleurs", "ivrit_ai_eval_d1"]
