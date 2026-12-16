from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from subsched.gitenv import GIT_LOCATION_OVERRIDE_VARS
from subsched.github.push import (
    PushResultKind,
    push_task_branch,
    validate_branch_name,
    validate_remote_name,
)


def test_validate_branch_and_remote_name() -> None:
    assert validate_branch_name("main") is False
    assert validate_branch_name("master") is False
    assert validate_branch_name("release") is False
    assert validate_branch_name("subsched/issue-103") is True
    assert validate_branch_name("issue/103-fix-bug") is True

    assert validate_remote_name("origin") is True
    assert validate_remote_name("upstream") is True
    assert validate_remote_name("--receive-pack=cmd") is False
    assert validate_remote_name("-bad") is False


def test_push_task_branch_disallows_protected_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("git must not run"))
    res = push_task_branch(tmp_path, "main")
    assert res.kind is PushResultKind.DISALLOWED_BRANCH


def test_push_task_branch_disallows_invalid_remote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("git must not run"))
    res = push_task_branch(tmp_path, "feature/valid", remote="--invalid")
    assert res.kind is PushResultKind.FAILURE


def test_push_task_branch_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="Everything up-to-date", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = push_task_branch(tmp_path, "feature/x")
    assert res.kind is PushResultKind.SUCCESS
    assert calls == [("git", "push", "-u", "--", "origin", "HEAD:refs/heads/feature/x")]


def test_push_task_branch_strips_git_location_override_env_vars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A leaked GIT_DIR/GIT_WORK_TREE must never redirect the push away from `worktree_dir`
    (issue #147)."""
    monkeypatch.setenv("GIT_DIR", "/leaked/.git")
    captured: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    push_task_branch(tmp_path, "feature/x")

    env = captured.get("env")
    assert isinstance(env, dict)
    for name in GIT_LOCATION_OVERRIDE_VARS:
        assert name not in env


def test_push_task_branch_classifications(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Non fast forward
    def fake_nff(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv, 1, stdout="", stderr="error: [rejected] (non-fast-forward)",
        )

    monkeypatch.setattr(subprocess, "run", fake_nff)
    res = push_task_branch(tmp_path, "feature/x")
    assert res.kind is PushResultKind.NON_FAST_FORWARD

    # 2. Permission denied
    def fake_perm(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv, 1, stdout="", stderr="remote: Permission denied to repo",
        )

    monkeypatch.setattr(subprocess, "run", fake_perm)
    res = push_task_branch(tmp_path, "feature/x")
    assert res.kind is PushResultKind.PERMISSION_DENIED


def test_push_task_branch_with_lease_uses_explicit_expected_sha(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    sha = "b" * 40
    res = push_task_branch(tmp_path, "subsched/issue-7", expected_remote_sha=sha)
    assert res.kind is PushResultKind.SUCCESS
    assert calls == [
        (
            "git",
            "push",
            "-u",
            f"--force-with-lease=refs/heads/subsched/issue-7:{sha}",
            "--",
            "origin",
            "HEAD:refs/heads/subsched/issue-7",
        )
    ]


@pytest.mark.parametrize("bad", ["", "abc", "Z" * 40, "a" * 40 + "\n", "--force"])
def test_push_task_branch_rejects_malformed_lease_sha(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad: str
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("git must not run"))
    res = push_task_branch(tmp_path, "subsched/issue-7", expected_remote_sha=bad)
    assert res.kind is PushResultKind.FAILURE


def test_push_task_branch_never_force_pushes_protected_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("git must not run"))
    for name in ("main", "master", "develop", "trunk", "release"):
        res = push_task_branch(tmp_path, name, expected_remote_sha="c" * 40)
        assert res.kind is PushResultKind.DISALLOWED_BRANCH


def test_push_task_branch_classifies_stale_lease_as_lease_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout="",
            stderr=" ! [rejected]        HEAD -> subsched/issue-7 (stale info)\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = push_task_branch(tmp_path, "subsched/issue-7", expected_remote_sha="d" * 40)
    assert res.kind is PushResultKind.LEASE_REJECTED


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], text=True, capture_output=True, check=True
    ).stdout.strip()


def test_force_with_lease_against_real_remote(tmp_path: Path) -> None:
    """Rewritten history is pushed only while the remote still holds the leased SHA."""
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True,
                   capture_output=True)
    work = tmp_path / "work"
    subprocess.run(["git", "clone", str(remote), str(work)], check=True, capture_output=True)
    _git(work, "config", "user.name", "T")
    _git(work, "config", "user.email", "t@example.invalid")
    (work / "a.txt").write_text("1\n", encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-m", "one")
    first = push_task_branch(work, "subsched/issue-7")
    assert first.kind is PushResultKind.SUCCESS
    pushed = _git(work, "rev-parse", "HEAD")

    _git(work, "commit", "--amend", "-m", "one rewritten")
    plain = push_task_branch(work, "subsched/issue-7")
    assert plain.kind is PushResultKind.NON_FAST_FORWARD
    leased = push_task_branch(work, "subsched/issue-7", expected_remote_sha=pushed)
    assert leased.kind is PushResultKind.SUCCESS
    rewritten = _git(work, "rev-parse", "HEAD")

    # Someone else pushes to the branch: the stale lease must be rejected.
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-b", "subsched/issue-7", str(remote), str(other)],
                   check=True, capture_output=True)
    _git(other, "config", "user.name", "H")
    _git(other, "config", "user.email", "h@example.invalid")
    (other / "b.txt").write_text("human\n", encoding="utf-8")
    _git(other, "add", ".")
    _git(other, "commit", "-m", "human")
    _git(other, "push", "origin", "subsched/issue-7")
    human = _git(other, "rev-parse", "HEAD")

    _git(work, "commit", "--amend", "-m", "rewritten again")
    stale = push_task_branch(work, "subsched/issue-7", expected_remote_sha=rewritten)
    assert stale.kind is PushResultKind.LEASE_REJECTED
    assert _git(remote, "rev-parse", "refs/heads/subsched/issue-7") == human
