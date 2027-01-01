"""Update the leaderboard site's deploy repo from a fresh build, and check the live site against it.

The site is served from a separate git repo that holds only the built files (README, "The leaderboard page").
`site/build.py --out` deletes everything in its target, `.git` included, so this script builds into a temporary
folder and copies from there; it never builds into the deploy repo.

    python scripts/deploy_site.py                # build, list what would be added, changed or removed
    python scripts/deploy_site.py --apply        # also copy the new and changed files and commit
    python scripts/deploy_site.py --apply --remove   # and delete the files the build no longer makes
    python scripts/deploy_site.py --check        # after the deploy: does the live site serve the deploy repo's files?

The deploy repo comes from --repo or LEADERBOARD_DEPLOY_REPO (.env). Pushing and deploying stay manual: the
script prints the commands. --check fetches from the xhost origin by default, because Cloudflare in front of
leaderboard.ivrit.ai keeps /assets/ files for up to 4 hours.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
ORIGIN_URL = "https://hebrew-asr-leaderboard-yanirmr.xhostd.app"
PUBLIC_URL = "https://leaderboard.ivrit.ai"
# What --check compares: served path -> file in the deploy repo.
CHECKED = {
    "": "index.html",
    "en/": "en/index.html",
    "leaderboard.csv": "leaderboard.csv",
    "leaderboard.json": "leaderboard.json",
    "llms.txt": "llms.txt",
}


class DeployError(Exception):
    pass


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise DeployError(f"git {' '.join(args)} failed in {repo}:\n{done.stderr.strip()}")
    return done.stdout


def git_bytes(repo: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if done.returncode:
        raise DeployError(f"git {' '.join(args)} failed in {repo}:\n{done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def deploy_repo(arg: str | None) -> Path:
    value = arg or os.environ.get("LEADERBOARD_DEPLOY_REPO")
    if not value:
        raise DeployError("no deploy repo: pass --repo or set LEADERBOARD_DEPLOY_REPO in .env")
    repo = Path(value).resolve()
    if not (repo / ".git").exists():
        raise DeployError(f"{repo} is not a git repo")
    if repo == ROOT or ROOT in repo.parents:
        raise DeployError(f"{repo} is inside this checkout; the deploy repo must be a separate folder")
    return repo


def build_site(out: Path) -> None:
    """Build both pages into out with the same defaults as `python site/build.py`."""
    sys.path.insert(0, str(SITE))
    import build as site_build  # noqa: E402  (site/ is not a package)

    try:
        stats = site_build.build(
            ROOT / "results" / "summary.json",
            out,
            PUBLIC_URL,
            None,
            ROOT / "results" / "pricing.yaml",
            SITE / "datasets.yaml",
            SITE / "samples",
        )
    except site_build.BuildError as exc:
        raise DeployError(f"build failed:\n{exc}") from exc
    print(f"Built {stats['rows']} models, {stats['columns']} datasets, {stats['samples']} samples")


def built_files(out: Path) -> set[str]:
    return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}


def same_content(old: Path, new: Path) -> bool:
    """Equal bytes, or differing only in the build time: built_at in leaderboard.json, dateModified in the pages."""
    if old.read_bytes() == new.read_bytes():
        return True
    if new.suffix == ".html":
        a, b = (re.sub(rb'("dateModified":\s*)"[^"]*"', rb"\1null", p.read_bytes()) for p in (old, new))
        return a == b
    if new.name != "leaderboard.json":
        return False
    try:
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (old, new))
    except ValueError:
        return False
    return {**a, "built_at": None} == {**b, "built_at": None}


def compare(out: Path, repo: Path) -> dict[str, list[str]]:
    """Files the build adds, changes or no longer makes, relative to the deploy repo's tracked files."""
    tracked = set(git(repo, "ls-files", "-z").split("\0")) - {""}
    new = built_files(out)
    changed = [f for f in sorted(new & tracked) if not (repo / f).exists() or not same_content(repo / f, out / f)]
    return {"added": sorted(new - tracked), "changed": changed, "removed": sorted(tracked - new)}


def source_state() -> tuple[str, list[str]]:
    """This checkout's commit, and the problems that make the build differ from what is on main."""
    sha = git(ROOT, "rev-parse", "--short", "HEAD").strip()
    problems = []
    if git(ROOT, "status", "--porcelain", "--untracked-files=no").strip():
        problems.append("this checkout has uncommitted changes")
    # The build also picks up files git doesn't track, such as a draft in site/samples/. Ignored files are not listed.
    untracked = git(ROOT, "ls-files", "--others", "--exclude-standard", "--", "site", "results").split("\n")
    if untracked := [f for f in untracked if f]:
        problems.append(f"untracked files the build may publish: {', '.join(untracked[:5])}")
    try:
        git(ROOT, "fetch", "-q", "origin", "main")
    except DeployError:
        problems.append("could not fetch origin/main, so it may be out of date")
    try:
        main = git(ROOT, "rev-parse", "--short", "origin/main").strip()
        if main != sha:
            problems.append(f"HEAD {sha} is not origin/main {main}")
    except DeployError:
        problems.append("no origin/main to compare with")
    return sha, problems


def apply(out: Path, repo: Path, diff: dict[str, list[str]], remove: bool, sha: str) -> bool:
    if git(repo, "status", "--porcelain").strip():
        raise DeployError(f"{repo} has uncommitted changes; commit or discard them first")
    for f in diff["added"] + diff["changed"]:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / f, repo / f)
    if remove and diff["removed"]:
        git(repo, "rm", "-q", "--", *diff["removed"])
    git(repo, "add", "-A")
    if not git(repo, "status", "--porcelain").strip():
        print("Nothing to commit: the deploy repo already has this build")
        return False
    git(repo, "commit", "-q", "-m", f"Site from hebrew-asr-bench {sha}")
    print(f"Committed {git(repo, 'rev-parse', '--short', 'HEAD').strip()} in {repo}")
    return True


def fetch(url: str) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": "hebrew-asr-bench-deploy-check"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""


def check(repo: Path, base: str) -> bool:
    """Does base serve the deploy repo's committed files? Also asks the public address for each page."""
    ok = True
    print(f"Deploy repo HEAD {git(repo, 'rev-parse', '--short', 'HEAD').strip()}; checking {base}")
    for served, file in CHECKED.items():
        status, body = fetch(f"{base.rstrip('/')}/{served}")
        expected = git_bytes(repo, "show", f"HEAD:{file}")
        same = status == 200 and body == expected
        ok &= same
        print(f"  {'ok  ' if same else 'DIFF'} /{served} ({status})")
    if base.rstrip("/") != PUBLIC_URL:
        for served in ("", "en/"):
            status, _ = fetch(f"{PUBLIC_URL}/{served}")
            ok &= status == 200
            print(f"  {'ok  ' if status == 200 else 'FAIL'} {PUBLIC_URL}/{served} ({status})")
    return ok


def show(diff: dict[str, list[str]]) -> None:
    for kind in ("added", "changed", "removed"):
        files = diff[kind]
        print(f"{kind}: {len(files)}")
        for f in files[:40]:
            print(f"  {f}")
        if len(files) > 40:
            print(f"  ... and {len(files) - 40} more")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", help="the deploy repo (default: LEADERBOARD_DEPLOY_REPO)")
    parser.add_argument("--apply", action="store_true", help="copy the new and changed files and commit")
    parser.add_argument("--remove", action="store_true", help="with --apply: delete files the build no longer makes")
    parser.add_argument("--allow-dirty", action="store_true", help="build even if this checkout is not origin/main")
    parser.add_argument("--check", action="store_true", help="compare the live site with the deploy repo")
    parser.add_argument("--base", default=ORIGIN_URL, help=f"site to check (default {ORIGIN_URL})")
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env")

    try:
        repo = deploy_repo(args.repo)
        if args.check:
            return 0 if check(repo, args.base) else 1

        sha, problems = source_state()
        for problem in problems:
            print(f"Warning: {problem}")
        if problems and args.apply and not args.allow_dirty:
            raise DeployError("not applying a build that differs from origin/main; pass --allow-dirty to do it anyway")

        out = Path(tempfile.mkdtemp(prefix="leaderboard-build-"))
        try:
            build_site(out)
            diff = compare(out, repo)
            show(diff)
            if diff["removed"] and not args.remove:
                print("The removed files are kept; pass --remove with --apply to delete them")
            if args.apply and apply(out, repo, diff, args.remove, sha):
                print("\nNext, when asked to deploy:")
                print(
                    f'  git -C "{repo}" -c core.sshCommand="ssh -i ~/.ssh/xhost_ed25519 -o IdentitiesOnly=yes" push xhost main'
                )
                print("  xhost deploy: project hebrew-asr-leaderboard, environment prod, ref main")
                print("  python scripts/deploy_site.py --check")
        finally:
            shutil.rmtree(out, ignore_errors=True)
    except DeployError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
