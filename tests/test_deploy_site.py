import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def deploy_site():
    spec = importlib.util.spec_from_file_location("deploy_site", ROOT / "scripts" / "deploy_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A deploy repo with index.html, en/index.html and an old file the build no longer makes."""
    repo = tmp_path / "deploy"
    (repo / "en").mkdir(parents=True)
    (repo / "index.html").write_text("he old", encoding="utf-8")
    (repo / "en" / "index.html").write_text("en", encoding="utf-8")
    (repo / "old.csv").write_text("old", encoding="utf-8")
    run_git(repo, "init", "-q")
    run_git(repo, "config", "user.name", "test")
    run_git(repo, "config", "user.email", "test@example.com")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", "first")
    return repo


@pytest.fixture
def fake_build(deploy_site, monkeypatch):
    """Stands in for site/build.py: changes index.html, keeps en/, adds llms.txt, drops old.csv."""

    def build_site(out):
        (out / "en").mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text("he new", encoding="utf-8")
        (out / "en" / "index.html").write_text("en", encoding="utf-8")
        (out / "llms.txt").write_text("llms", encoding="utf-8")

    monkeypatch.setattr(deploy_site, "build_site", build_site)
    monkeypatch.setattr(deploy_site, "source_state", lambda: ("abc1234", []))


def test_plan_lists_changes_and_touches_nothing(deploy_site, repo, fake_build, capsys):
    assert deploy_site.main(["--repo", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "added: 1\n  llms.txt" in out
    assert "changed: 1\n  index.html" in out
    assert "removed: 1\n  old.csv" in out
    assert (repo / "index.html").read_text(encoding="utf-8") == "he old"
    assert not (repo / "llms.txt").exists()


def test_apply_commits_and_keeps_removed_files(deploy_site, repo, fake_build):
    assert deploy_site.main(["--repo", str(repo), "--apply"]) == 0
    assert (repo / "index.html").read_text(encoding="utf-8") == "he new"
    assert (repo / "llms.txt").exists()
    assert (repo / "old.csv").exists()
    log = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%s"], capture_output=True, text=True)
    assert log.stdout.strip() == "Site from hebrew-asr-bench abc1234"
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
    assert status.stdout == ""


def test_apply_remove_deletes_dropped_files(deploy_site, repo, fake_build):
    assert deploy_site.main(["--repo", str(repo), "--apply", "--remove"]) == 0
    assert not (repo / "old.csv").exists()
    tracked = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True).stdout.split()
    assert "old.csv" not in tracked


def test_apply_refuses_a_dirty_deploy_repo(deploy_site, repo, fake_build):
    (repo / "index.html").write_text("edited by hand", encoding="utf-8")
    assert deploy_site.main(["--repo", str(repo), "--apply"]) == 1
    assert (repo / "index.html").read_text(encoding="utf-8") == "edited by hand"


def test_apply_refuses_a_build_that_is_not_main(deploy_site, repo, fake_build, monkeypatch):
    monkeypatch.setattr(deploy_site, "source_state", lambda: ("abc1234", ["HEAD abc1234 is not origin/main def5678"]))
    assert deploy_site.main(["--repo", str(repo), "--apply"]) == 1
    assert not (repo / "llms.txt").exists()
    assert deploy_site.main(["--repo", str(repo), "--apply", "--allow-dirty"]) == 0
    assert (repo / "llms.txt").exists()


def test_the_deploy_repo_cannot_be_this_checkout(deploy_site):
    assert deploy_site.main(["--repo", str(ROOT)]) == 1


def test_no_deploy_repo_is_an_error(deploy_site, monkeypatch):
    monkeypatch.delenv("LEADERBOARD_DEPLOY_REPO", raising=False)
    monkeypatch.setattr(deploy_site, "load_dotenv", lambda *a, **k: None)
    assert deploy_site.main([]) == 1


def test_check_compares_the_live_site_with_the_repo(deploy_site, repo, monkeypatch, capsys):
    (repo / "leaderboard.csv").write_text("csv", encoding="utf-8")
    (repo / "leaderboard.json").write_text("{}", encoding="utf-8")
    (repo / "llms.txt").write_text("llms", encoding="utf-8")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", "second")
    live = {
        "": b"he old",
        "en/": b"en",
        "leaderboard.csv": b"csv",
        "leaderboard.json": b"{}",
        "llms.txt": b"llms",
    }
    base = deploy_site.ORIGIN_URL

    def fetch(url):
        if url.startswith(base):
            return 200, live[url[len(base) + 1 :]]
        return 200, b""

    monkeypatch.setattr(deploy_site, "fetch", fetch)
    assert deploy_site.main(["--repo", str(repo), "--check"]) == 0
    live["leaderboard.csv"] = b"stale"
    assert deploy_site.main(["--repo", str(repo), "--check"]) == 1
    assert "DIFF /leaderboard.csv" in capsys.readouterr().out


def test_a_new_build_time_alone_is_no_change(deploy_site, tmp_path):
    old, new, other = tmp_path / "a" / "leaderboard.json", tmp_path / "b" / "leaderboard.json", tmp_path / "c.json"
    old.parent.mkdir()
    new.parent.mkdir()
    old.write_text('{"built_at": "2026-12-24T10:00:00+00:00", "models": [1]}', encoding="utf-8")
    new.write_text('{"built_at": "2026-12-24T11:00:00+00:00", "models": [1]}', encoding="utf-8")
    assert deploy_site.same_content(old, new)
    new.write_text('{"built_at": "2026-12-24T11:00:00+00:00", "models": [2]}', encoding="utf-8")
    assert not deploy_site.same_content(old, new)
    other.write_text('{"built_at": "x"}', encoding="utf-8")
    assert not deploy_site.same_content(old, other)


def test_a_new_date_in_a_page_alone_is_no_change(deploy_site, tmp_path):
    old, new = tmp_path / "old.html", tmp_path / "new.html"
    old.write_text('<script>{"dateModified": "2027-01-01", "name": "a"}</script>', encoding="utf-8")
    new.write_text('<script>{"dateModified": "2027-01-02", "name": "a"}</script>', encoding="utf-8")
    assert deploy_site.same_content(old, new)
    new.write_text('<script>{"dateModified": "2027-01-02", "name": "b"}</script>', encoding="utf-8")
    assert not deploy_site.same_content(old, new)


@pytest.fixture
def checkout(deploy_site, tmp_path, monkeypatch):
    """A clone of a bare origin with one commit on main, standing in for this repo."""
    origin, clone = tmp_path / "origin.git", tmp_path / "clone"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    for path in (clone, tmp_path / "other"):
        subprocess.run(["git", "clone", "-q", str(origin), str(path)], check=True, capture_output=True)
        run_git(path, "config", "user.name", "test")
        run_git(path, "config", "user.email", "test@example.com")
        run_git(path, "checkout", "-q", "-B", "main")
        if path == clone:
            (path / "site").mkdir()
            (path / "site" / "build.py").write_text("", encoding="utf-8")
            (path / ".gitignore").write_text("site/dist/\n", encoding="utf-8")
            run_git(path, "add", "-A")
            run_git(path, "commit", "-q", "-m", "first")
            run_git(path, "push", "-q", "origin", "main")
    monkeypatch.setattr(deploy_site, "ROOT", clone)
    return clone


def test_source_state_reports_untracked_files_but_not_ignored_ones(deploy_site, checkout):
    (checkout / "site" / "dist").mkdir()
    (checkout / "site" / "dist" / "index.html").write_text("x", encoding="utf-8")
    assert deploy_site.source_state()[1] == []
    (checkout / "site" / "draft.json").write_text("{}", encoding="utf-8")
    assert deploy_site.source_state()[1] == ["untracked files the build may publish: site/draft.json"]


def test_source_state_fetches_main(deploy_site, checkout, tmp_path):
    """A merge on GitHub that was not pulled yet: the local origin/main alone would not show it."""
    other = tmp_path / "other"
    run_git(other, "pull", "-q", "origin", "main")
    (other / "new.txt").write_text("x", encoding="utf-8")
    run_git(other, "add", "-A")
    run_git(other, "commit", "-q", "-m", "second")
    run_git(other, "push", "-q", "origin", "main")
    (problem,) = deploy_site.source_state()[1]
    assert "is not origin/main" in problem


def test_source_state_when_the_fetch_fails(deploy_site, checkout, tmp_path):
    (tmp_path / "origin.git").rename(tmp_path / "gone.git")
    assert deploy_site.source_state()[1] == ["could not fetch origin/main, so it may be out of date"]
