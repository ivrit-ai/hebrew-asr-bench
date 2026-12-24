import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("night_lanes", ROOT / "scripts" / "night_lanes.py")
night_lanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(night_lanes)


def job(model, provider="p", datasets=None):
    return {"engine": "engines/x_engine.py", "model": model, "output_dir": f"results/{model}", "provider": provider,
            "datasets": datasets}


@pytest.fixture
def lane(tmp_path, monkeypatch):
    """A lane whose jobs run a one-line script instead of run_bench.py: {model: (exit code, printed text)}."""
    monkeypatch.setattr(night_lanes, "RETRY_WAIT_S", 0)
    outcomes = {}

    def command(self, j):
        code, text = outcomes[j["model"]]
        return [sys.executable, "-c", f"print({text!r}); raise SystemExit({code})"]

    monkeypatch.setattr(night_lanes.Lane, "command", command)

    def make(jobs, results):
        outcomes.clear()
        outcomes.update(results)
        return night_lanes.Lane({"state_dir": str(tmp_path), "lanes": {"l": jobs}}, "l")

    return make


def states(lane):
    return {k.split("|")[0]: (v["state"], v["attempts"]) for k, v in lane.load()["jobs"].items()}


def test_runs_jobs_in_order_and_retries_a_failure_once(lane):
    l = lane([job("a"), job("b")], {"a": (1, "boom"), "b": (0, "ok")})
    l.run()
    assert states(l) == {"results/a": ("failed", 2), "results/b": ("done", 1)}
    log = l.log_path.read_text(encoding="utf-8")
    assert log.count("boom") == 2 and log.index("results/a") < log.index("results/b")


def test_credit_error_skips_the_rest_of_that_provider(lane):
    jobs = [job("a", "x"), job("b", "x"), job("c", "y")]
    l = lane(jobs, {"a": (1, "Error code: 402 - insufficient credits"), "b": (0, ""), "c": (0, "")})
    l.run()
    assert states(l) == {"results/a": ("failed: credit or quota", 1), "results/b": ("skipped: no credit", 0),
                         "results/c": ("done", 1)}


def test_progress_numbers_are_not_a_credit_error(lane):
    l = lane([job("a")], {"a": (1, "402/792 clips")})
    l.run()
    assert states(l)["results/a"] == ("failed", 2)


def test_finished_jobs_are_not_run_again(lane):
    l = lane([job("a"), job("b")], {"a": (0, ""), "b": (1, "")})
    l.run()
    l = lane([job("a"), job("b")], {"a": (1, "must not run"), "b": (0, "")})
    l.run()
    assert states(l) == {"results/a": ("done", 1), "results/b": ("done", 3)}
    assert "must not run" not in l.log_path.read_text(encoding="utf-8")


def test_command_passes_the_datasets():
    l = night_lanes.Lane({"state_dir": ".", "lanes": {"l": []}}, "l")
    cmd = l.command({**job("m", datasets="hanna,reversim"), "workers": 2})
    assert cmd[cmd.index("--datasets") + 1] == "hanna,reversim" and cmd[cmd.index("--workers") + 1] == "2"
    assert "--datasets" not in l.command(job("m"))
