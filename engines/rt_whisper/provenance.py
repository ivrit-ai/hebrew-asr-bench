"""What a run ran on and with: the framework's version and git commit, and the hardware."""

import json
import os
import platform
import subprocess
from importlib import metadata


def upstream(dist_name: str) -> str:
    """'<version>' or '<version>+git<commit>' when pip installed it from git (recorded in direct_url.json)."""
    try:
        dist = metadata.distribution(dist_name)
    except metadata.PackageNotFoundError:
        return "unknown"
    version = dist.version
    try:
        info = json.loads(dist.read_text("direct_url.json") or "{}")
    except (OSError, ValueError):
        info = {}
    commit = info.get("vcs_info", {}).get("commit_id")
    return f"{version}+git{commit[:12]}" if commit else version


def hardware_name(device: str, index: int = 0) -> str:
    """The GPU's name, or the CPU model with its core count."""
    if device == "cuda":
        try:
            out = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
        return f"cuda:{index}"
    name = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            name = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), name)
    except OSError:
        pass
    return f"{name}, {os.cpu_count()} vCPU"
