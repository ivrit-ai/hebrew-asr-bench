"""scripts/run_all_evals.sh with a folder as the bucket and a fake gpu_eval.py: what runs, and what is kept or deleted."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

BASH = shutil.which("bash")
# On Windows only from Git Bash: elsewhere `bash` may be WSL, which can't see these paths.
pytestmark = pytest.mark.skipif(not BASH or (sys.platform == "win32" and "MSYSTEM" not in os.environ), reason="needs bash")

GCLOUD = r'''#!/usr/bin/env bash
# gs://b/... is $FAKE/bucket/...; a command that matches $FAIL_GCLOUD fails.
shift; verb=$1; shift
if [ -n "${FAIL_GCLOUD:-}" ] && [[ "$verb $*" =~ $FAIL_GCLOUD ]]; then exit 1; fi
paths=() keep_metrics=0
for arg in "$@"; do
    case "$arg" in --exclude=*_metrics*) keep_metrics=1 ;; --*) ;; *) paths+=("${arg/#gs:\/\/b/$FAKE/bucket}") ;; esac
done
case "$verb" in
    ls) [ -e "${paths[0]}" ] ;;
    cp) [ -f "${paths[0]}" ] && mkdir -p "$(dirname "${paths[1]}")" && cp "${paths[0]}" "${paths[1]}" ;;
    rm) [ -e "${paths[0]}" ] && rm -r "${paths[0]}" ;;
    rsync)
        [ -d "${paths[0]}" ] && mkdir -p "${paths[1]}" || exit 1
        for file in "${paths[0]}"/*; do
            if [ $keep_metrics -eq 1 ] && [[ "$file" == *_metrics.json ]]; then continue; fi
            cp "$file" "${paths[1]}/"
        done ;;
esac
'''

# Stands in for each environment's python. gpu_eval.py "scores" every dataset of the manifest, or fails half way.
PYTHON = r'''#!/usr/bin/env bash
case "$1" in
    scripts/result_is_current.py) exec "$REAL_PYTHON" "$@" ;;
    scripts/aggregate_results.py) exit 1 ;;
esac
echo "$*" >> "$FAKE/runs.txt"
while [ $# -gt 0 ]; do case "$1" in --output) out=$2 ;; --name) name=$2 ;; esac; shift; done
mkdir -p "$out"
rm -f "$out/${name}_metrics.json"
echo "$RESULT" > "$out/a.csv"
[ "$RESULT" != fail ] || exit 1
echo "$RESULT" > "$out/run.json"
"$REAL_PYTHON" - "$WORK_DIR/data/manifest.json" "$out/${name}_metrics.json" "$RESULT" <<'END'
import json, sys
manifest = json.load(open(sys.argv[1]))
json.dump({"result": sys.argv[3], "datasets": manifest}, open(sys.argv[2], "w"))
END
'''


@pytest.fixture
def vm(tmp_path):
    for path, text in {"bin/gcloud": GCLOUD, "bin/flock": "#!/usr/bin/env bash\n", "venvs/local/bin/python": PYTHON}.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8", newline="\n")
        (tmp_path / path).chmod(0o755)
    (tmp_path / "models.txt").write_text("m local x org/m 1\n", newline="\n")
    (tmp_path / "work" / "data").mkdir(parents=True)
    return VM(tmp_path)


class VM:
    def __init__(self, root):
        self.root = root
        self.results = root / "bucket" / "results"
        self.datasets("a")

    def datasets(self, *labels):
        manifest = {label: {"revision": "r1"} for label in labels}
        (self.root / "work" / "data" / "manifest.json").write_text(json.dumps(manifest))

    def run(self, result, *args, fail_gcloud=""):
        """Runs the script; returns its exit code and how many times gpu_eval.py was started."""
        root = self.root.as_posix()
        env = {**os.environ, "FAKE": root, "RESULT": result, "FAIL_GCLOUD": fail_gcloud, "REAL_PYTHON": sys.executable,
               "GCS_ROOT": "gs://b", "WORK_DIR": f"{root}/work", "VENV_ROOT": f"{root}/venvs", "HOME": root, "TMUX": "1",
               "RETRY_WAIT": "0"}
        runs = self.root / "runs.txt"
        runs.unlink(missing_ok=True)
        script = 'export PATH="$(cd "$FAKE/bin" && pwd):$PATH"; exec bash scripts/run_all_evals.sh "$@"'
        out = subprocess.run([BASH, "-c", script, "x", "--models", f"{root}/models.txt", "--no-shutdown", *args], env=env,
                             cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.output = out.stdout + out.stderr
        return out.returncode, len(runs.read_text().splitlines()) if runs.exists() else 0

    def stored(self, folder="full", name="m"):
        """(which run the metrics are from, which run the CSV is from) in the bucket."""
        metrics, csv = self.results / folder / name / f"{name}_metrics.json", self.results / folder / name / "a.csv"
        return (json.loads(metrics.read_text())["result"] if metrics.exists() else None,
                csv.read_text().strip() if csv.exists() else None)


def test_finished_model_runs_again_only_for_a_new_dataset(vm):
    assert vm.run("one") == (0, 1), vm.output
    assert vm.run("two") == (0, 0)
    vm.datasets("a", "hanna")
    shutil.rmtree(vm.root / "work" / "results")  # a new VM: the finished datasets come from the bucket
    assert vm.run("fail") == (1, 1)
    assert (vm.root / "work" / "results" / "full" / "m" / "run.json").read_text().strip() == "one"
    assert "--overwrite" not in (vm.root / "runs.txt").read_text()
    assert vm.run("two") == (0, 1), vm.output
    assert vm.stored() == ("two", "two")
    assert vm.run("three") == (0, 0)


def test_force_keeps_a_backup_until_the_new_result_is_complete(vm):
    vm.run("one")
    assert vm.run("fail", "--force") == (1, 1)
    assert vm.stored() == (None, "fail")  # not taken for a finished result
    assert vm.stored("full-backup") == ("one", "one")
    assert vm.run("fail", "--force") == (1, 1)  # must not replace the backup with the failed run
    assert vm.stored("full-backup") == ("one", "one")
    assert vm.run("two") == (0, 1), vm.output  # without --force: finishes the new run
    assert vm.stored() == ("two", "two")
    assert not (vm.results / "full-backup" / "m").exists()
    assert vm.run("three", "--force") == (0, 1)
    assert vm.stored() == ("three", "three") and not (vm.results / "full-backup" / "m").exists()


@pytest.mark.parametrize("step", ["rsync .*full-backup", "cp .*full-backup", "rm .*full/m/m_metrics"])
def test_force_without_a_backup_does_not_run(vm, step):
    vm.run("one")
    assert vm.run("two", "--force", fail_gcloud=step) == (1, 0)
    assert vm.stored() == ("one", "one")


def test_backup_is_kept_when_the_new_result_is_not_uploaded(vm):
    vm.run("one")
    assert vm.run("two", "--force", fail_gcloud="cp .*work/results/full/m/m_metrics") == (1, 1)
    assert vm.stored("full-backup") == ("one", "one")
    assert vm.run("three") == (0, 0)  # only uploads
    assert vm.stored() == ("two", "two") and not (vm.results / "full-backup" / "m").exists()


def test_precision_has_its_own_folder(vm):
    vm.run("one")
    assert vm.run("two", "--only", "m", "--precision", "fp16") == (0, 1), vm.output
    assert vm.stored() == ("one", "one") and vm.stored(name="m-fp16") == ("two", "two")
