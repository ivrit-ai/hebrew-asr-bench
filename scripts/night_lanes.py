#!/usr/bin/env python3
"""Run long API benchmark jobs unattended, in lanes: each lane runs its run_bench.py jobs one after another, and lanes
run side by side. Meant for a night (or a day) of runs nobody watches.

    python scripts/night_lanes.py --config lanes.json launch      start every lane not already running, detached
    python scripts/night_lanes.py --config lanes.json status      one line per job
    python scripts/night_lanes.py --config lanes.json run <lane>  run one lane in this console (launch uses this)

lanes.json:
    {"state_dir": "<folder for logs and status>",
     "lanes": {"rt-fast": [{"engine": "engines/openai_rt_engine.py", "model": "gpt-live-transcribe",
                            "output_dir": "results/openai-gpt-live-transcribe", "workers": 4,
                            "datasets": "hanna,huji_corpus,reversim", "provider": "openai"}, ...], ...}}

Launched lanes are separate processes, so they outlive the console or session that started them. Running `launch` again
resumes: finished jobs are skipped, and run_bench.py reuses finished CSVs and resumes interrupted datasets.

A failed job is retried once. If its log shows a credit or quota error, the lane skips the provider's remaining jobs,
because more requests would fail the same way. Either way the lane moves on to its next job.
"""

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ATTEMPTS = 2
RETRY_WAIT_S = 120
# Messages vendors send when the account is out of credit or over its quota (not a per-minute rate limit).
CREDIT_ERROR = re.compile(
    r"insufficient_quota|insufficient credit|out of credits?|quota_exceeded|exceeded your current quota|"
    r"payment required|error code: 402|status(?:_code)?[ =:]+402|credits? (?:exhausted|balance)|"
    r"RESOURCE_EXHAUSTED.*quota",
    re.IGNORECASE,
)


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def job_key(job: dict) -> str:
    return f"{job['output_dir']}|{job.get('datasets') or 'all'}"


class Lane:
    def __init__(self, config: dict, name: str):
        self.name = name
        self.jobs = config["lanes"][name]
        self.dir = Path(config["state_dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.dir / f"{name}.status.json"
        self.log_path = self.dir / f"{name}.log"

    def load(self) -> dict:
        if self.status_path.exists():
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        return {"lane": self.name, "jobs": {}}

    def save(self, status: dict) -> None:
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def command(self, job: dict) -> list[str]:
        cmd = [sys.executable, "-u", str(ROOT / "run_bench.py"), "--engine", job["engine"], "--model", job["model"],
               "--output-dir", job["output_dir"], "--workers", str(job.get("workers", 1))]
        if job.get("datasets"):
            cmd += ["--datasets", job["datasets"]]
        return cmd

    def run(self) -> None:
        status = self.load()
        status.update(pid=os.getpid(), started_at=now(), finished_at=None)
        self.save(status)
        out_of_credit: set[str] = set()
        for job in self.jobs:
            key = job_key(job)
            entry = status["jobs"].setdefault(key, {"model": job["model"], "state": "pending", "attempts": 0})
            if entry["state"] == "done":
                continue
            provider = job.get("provider", job["engine"])
            if provider in out_of_credit:
                entry.update(state="skipped: no credit", ended_at=now())
                self.save(status)
                continue
            for attempt in range(ATTEMPTS):
                entry.update(state="running", started_at=now(), attempts=entry["attempts"] + 1, exit_code=None)
                self.save(status)
                with self.log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\n=== {now()} {self.name}: {key} (attempt {attempt + 1})\n")
                    log.flush()
                    start = log.tell()
                    code = subprocess.call(self.command(job), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                with self.log_path.open(encoding="utf-8", errors="replace") as log:
                    log.seek(start)
                    output = log.read()
                entry.update(exit_code=code, ended_at=now())
                if code == 0:
                    entry["state"] = "done"
                    break
                if CREDIT_ERROR.search(output):
                    entry["state"] = "failed: credit or quota"
                    out_of_credit.add(provider)
                    break
                entry["state"] = "failed"
                self.save(status)
                if attempt + 1 < ATTEMPTS:
                    time.sleep(RETRY_WAIT_S)
            self.save(status)
        status.update(finished_at=now(), pid=None)
        self.save(status)


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def launch(config_path: Path, config: dict, names: list[str]) -> None:
    for name in names or list(config["lanes"]):
        lane = Lane(config, name)
        status = lane.load()
        if status.get("pid") and pid_alive(status["pid"]):
            print(f"{name}: already running (pid {status['pid']})")
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--config", str(config_path), "run", name]
        flags = 0
        if os.name == "nt":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with (lane.dir / f"{name}.runner.log").open("a", encoding="utf-8") as out:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    creationflags=flags, start_new_session=os.name != "nt", close_fds=True)
        print(f"{name}: started (pid {proc.pid})")


def show_status(config: dict) -> None:
    for name in config["lanes"]:
        lane = Lane(config, name)
        status = lane.load()
        alive = pid_alive(status.get("pid"))
        print(f"[{name}] {'running' if alive else 'not running'} (pid {status.get('pid')}), "
              f"finished_at {status.get('finished_at')}")
        for job in lane.jobs:
            entry = status["jobs"].get(job_key(job), {"state": "pending"})
            print(f"  {entry['state']:<24} {job['model']:<36} {job.get('datasets') or 'all':<30} "
                  f"attempts {entry.get('attempts', 0)} {entry.get('ended_at') or entry.get('started_at') or ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("action", choices=["launch", "status", "run"])
    parser.add_argument("lanes", nargs="*")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    unknown = [name for name in args.lanes if name not in config["lanes"]]
    if unknown:
        raise SystemExit(f"unknown lanes {unknown}")
    if args.action == "run":
        if len(args.lanes) != 1:
            raise SystemExit("run takes one lane")
        Lane(config, args.lanes[0]).run()
    elif args.action == "launch":
        launch(args.config.resolve(), config, args.lanes)
    else:
        show_status(config)


if __name__ == "__main__":
    main()
