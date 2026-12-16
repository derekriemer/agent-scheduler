"""#582: real-git coverage for updating an already-pushed task branch."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from subsched.github.pull_requests import PullRequestInfo, PullRequestResult, PullRequestResultKind
from subsched.models import AgentResult, AgentResultKind, Capacity, CapacityState, Issue, TaskState
from subsched.router import AgentConfig, Router
from subsched.scheduler import Scheduler
from subsched.storage import JsonStateStore
from subsched.tasks.worktree import GitWorktreeAdapter


def _available() -> Capacity:
    return Capacity(
        agent="claude",
        state=CapacityState.AVAILABLE,
        observed_at=datetime.now(UTC),
        source="provider",
        confidence="high",
    )


def _git(cwd: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(cwd), *args], text=True, capture_output=True, check=True)
    return r.stdout.strip()


def _identity(path: Path, name: str) -> None:
    _git(path, "config", "user.name", name)
    _git(path, "config", "user.email", f"{name.lower()}@example.invalid")


class _CommittingWorker:
    def __init__(self) -> None:
        self.rounds = 0

    def run(self, task, agent):  # type: ignore[no-untyped-def]
        self.rounds += 1
        wt = Path(task.worktree)
        (wt / f"work{self.rounds}.txt").write_text(f"{self.rounds}\n", encoding="utf-8")
        _git(wt, "add", f"work{self.rounds}.txt")
        _git(wt, "commit", "-m", f"task work {self.rounds}")
        return AgentResult(AgentResultKind.PASS)


def _setup(tmp_path: Path, mode: str) -> tuple[Path, Path, Path, Scheduler]:
    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-b", "main")
    _identity(seed, "Seed")
    (seed / ".gitignore").write_text(".ai/\n", encoding="utf-8")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "init")
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "--bare", str(seed), str(remote)], check=True,
                   capture_output=True)
    _git(seed, "remote", "add", "origin", str(remote))
    _git(seed, "fetch", "origin")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", str(remote), str(clone)], check=True, capture_output=True)
    _identity(clone, "Sched")
    scheduler = Scheduler(
        store=JsonStateStore(clone),
        router=Router([AgentConfig("claude", 100)]),
        worker=_CommittingWorker(),
        worktree_root=clone / ".ai" / "worktrees",
        worktree_adapter=GitWorktreeAdapter(clone, clone / ".ai" / "worktrees"),
        verification_commands=("true",),
        push_enabled=True,
        create_pr_enabled=True,
        repo="audit/fixture",
        base_branch="main",
        branch_update=mode,
    )
    scheduler.discover((Issue(1, "Task one"),))
    return seed, remote, clone, scheduler


def _advance_main(seed: Path, name: str) -> None:
    (seed / name).write_text("base\n", encoding="utf-8")
    _git(seed, "add", name)
    _git(seed, "commit", "-m", f"base {name}")
    _git(seed, "push", "origin", "main")


def _send_back(scheduler: Scheduler) -> None:
    task = scheduler.tasks[0]
    scheduler.queue = scheduler.queue.replace(task.transition(TaskState.REVISING))


_FAKE_PR = PullRequestResult(
    PullRequestResultKind.SUCCESS,
    PullRequestInfo(9, "https://example.invalid/pr/9", "fixture", "fixture"),
)


@pytest.mark.parametrize("mode", ["rebase", "merge"])
def test_already_pushed_branch_is_updated_after_base_moves(tmp_path: Path, mode: str) -> None:
    seed, remote, _clone, scheduler = _setup(tmp_path, mode)
    with patch("subsched.github.pull_requests.create_or_get_pull_request", return_value=_FAKE_PR):
        scheduler.tick([_available()])
        first = scheduler.tasks[0]
        assert first.status is TaskState.READY_FOR_REVIEW
        remote_head = _git(remote, "rev-parse", "refs/heads/subsched/issue-1")
        assert first.pushed_sha == remote_head

        _advance_main(seed, "base1.txt")
        _send_back(scheduler)
        scheduler.tick([_available()])

    task = scheduler.tasks[0]
    assert task.status is TaskState.READY_FOR_REVIEW, task.needs_human_reason
    new_remote = _git(remote, "rev-parse", "refs/heads/subsched/issue-1")
    assert task.pushed_sha == new_remote != remote_head
    files = _git(remote, "ls-tree", "--name-only", new_remote).splitlines()
    assert {"base1.txt", "work1.txt", "work2.txt"} <= set(files)
    is_ancestor = subprocess.run(
        ["git", "-C", str(remote), "merge-base", "--is-ancestor", remote_head, new_remote]
    ).returncode == 0
    # merge never rewrites pushed history; rebase does (and needed the lease).
    assert is_ancestor is (mode == "merge")


def test_rebase_mode_never_overwrites_someone_elses_push(tmp_path: Path) -> None:
    seed, remote, _clone, scheduler = _setup(tmp_path, "rebase")
    with patch("subsched.github.pull_requests.create_or_get_pull_request", return_value=_FAKE_PR):
        scheduler.tick([_available()])
        assert scheduler.tasks[0].status is TaskState.READY_FOR_REVIEW

        human = tmp_path / "human"
        subprocess.run(
            ["git", "clone", "-b", "subsched/issue-1", str(remote), str(human)],
            check=True, capture_output=True,
        )
        _identity(human, "Human")
        (human / "human.txt").write_text("mine\n", encoding="utf-8")
        _git(human, "add", "human.txt")
        _git(human, "commit", "-m", "human fix")
        _git(human, "push", "origin", "subsched/issue-1")
        human_head = _git(human, "rev-parse", "HEAD")

        _advance_main(seed, "base1.txt")
        _send_back(scheduler)
        scheduler.tick([_available()])

    task = scheduler.tasks[0]
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.needs_human_reason is not None
    assert "someone else pushed" in task.needs_human_reason
    assert _git(remote, "rev-parse", "refs/heads/subsched/issue-1") == human_head


class _ConflictResolvingWorker:
    """Second dispatch behaves like an agent following the conflict send-back prompt."""

    def run(self, task, agent):  # type: ignore[no-untyped-def]
        if task.revision_source != "conflict":
            wt = Path(task.worktree)
            (wt / "shared.txt").write_text("task version\n", encoding="utf-8")
            _git(wt, "add", "shared.txt")
            _git(wt, "commit", "-m", "task edits shared")
            return AgentResult(AgentResultKind.PASS)
        wt = Path(task.worktree)
        merged = subprocess.run(
            ["git", "-C", str(wt), "merge", "--no-edit", "origin/main"],
            capture_output=True, text=True,
        )
        assert merged.returncode != 0  # the fresh base really conflicts
        (wt / "shared.txt").write_text("base version\ntask version\n", encoding="utf-8")
        _git(wt, "add", "shared.txt")
        _git(wt, "commit", "--no-edit")
        return AgentResult(AgentResultKind.PASS)


def test_conflict_send_back_lets_agent_merge_fresh_base_in_merge_mode(tmp_path: Path) -> None:
    from dataclasses import replace

    seed, remote, _clone, scheduler = _setup(tmp_path, "merge")
    scheduler.worker = _ConflictResolvingWorker()
    with patch("subsched.github.pull_requests.create_or_get_pull_request", return_value=_FAKE_PR):
        scheduler.tick([_available()])
        first = scheduler.tasks[0]
        assert first.status is TaskState.READY_FOR_REVIEW
        pushed = first.pushed_sha

        (seed / "shared.txt").write_text("base version\n", encoding="utf-8")
        _git(seed, "add", "shared.txt")
        _git(seed, "commit", "-m", "base edits shared")
        _git(seed, "push", "origin", "main")

        # What `subsched reconcile` does for a CONFLICTING PR in merge mode.
        sent_back = replace(
            first.transition(TaskState.REVISING), send_back_rounds=1, revision_source="conflict"
        )
        scheduler.queue = scheduler.queue.replace(sent_back)
        scheduler.tick([_available()])

    task = scheduler.tasks[0]
    assert task.status is TaskState.READY_FOR_REVIEW, task.needs_human_reason
    head = _git(remote, "rev-parse", "refs/heads/subsched/issue-1")
    assert task.pushed_sha == head
    assert subprocess.run(
        ["git", "-C", str(remote), "merge-base", "--is-ancestor", str(pushed), head]
    ).returncode == 0
    base = _git(remote, "rev-parse", "refs/heads/main")
    assert subprocess.run(
        ["git", "-C", str(remote), "merge-base", "--is-ancestor", base, head]
    ).returncode == 0


def _human_send_back(scheduler: Scheduler, *, legacy: bool = False) -> None:
    """What `subsched send-back` does to the task (minus the note file)."""
    from dataclasses import replace

    task = scheduler.tasks[0]
    sent = replace(
        task.transition(TaskState.REVISING),
        send_back_rounds=task.send_back_rounds + 1,
        revision_source="human",
        pushed_sha=None if legacy else task.pushed_sha,
    )
    scheduler.queue = scheduler.queue.replace(sent)


def _hand_push(tmp_path: Path, remote: Path) -> str:
    human = tmp_path / "human"
    subprocess.run(
        ["git", "clone", "-b", "subsched/issue-1", str(remote), str(human)],
        check=True, capture_output=True,
    )
    _identity(human, "Human")
    (human / "human.txt").write_text("maintainer fix\n", encoding="utf-8")
    _git(human, "add", "human.txt")
    _git(human, "commit", "-m", "maintainer fix")
    _git(human, "push", "origin", "subsched/issue-1")
    return _git(human, "rev-parse", "HEAD")


def _contains(remote: Path, older: str, newer: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(remote), "merge-base", "--is-ancestor", older, newer]
    ).returncode == 0


@pytest.mark.parametrize("mode", ["rebase", "merge"])
def test_send_back_brings_in_hand_pushed_commits(tmp_path: Path, mode: str) -> None:
    """#582 follow-up A: a maintainer's hand-pushed fix is fast-forwarded into the
    worktree before the send-back dispatch, and survives the update in both modes."""
    seed, remote, _clone, scheduler = _setup(tmp_path, mode)
    with patch("subsched.github.pull_requests.create_or_get_pull_request", return_value=_FAKE_PR):
        scheduler.tick([_available()])
        human_head = _hand_push(tmp_path, remote)
        _advance_main(seed, "base1.txt")
        _human_send_back(scheduler)
        scheduler.tick([_available()])

    task = scheduler.tasks[0]
    assert task.status is TaskState.READY_FOR_REVIEW, task.needs_human_reason
    head = _git(remote, "rev-parse", "refs/heads/subsched/issue-1")
    assert task.pushed_sha == head
    files = set(_git(remote, "ls-tree", "--name-only", head).splitlines())
    assert {"human.txt", "base1.txt", "work1.txt", "work2.txt"} <= files
    assert _contains(remote, human_head, head) is (mode == "merge")


@pytest.mark.parametrize("mode", ["rebase", "merge"])
def test_legacy_pr_without_pushed_sha_is_updated_after_send_back(
    tmp_path: Path, mode: str
) -> None:
    """#582 follow-up B: a READY_FOR_REVIEW task from older state (PR, no pushed_sha)
    gets its pushed_sha backfilled at dispatch, so rebase mode can lease on it."""
    seed, remote, _clone, scheduler = _setup(tmp_path, mode)
    with patch("subsched.github.pull_requests.create_or_get_pull_request", return_value=_FAKE_PR):
        scheduler.tick([_available()])
        old_head = _git(remote, "rev-parse", "refs/heads/subsched/issue-1")
        _advance_main(seed, "base1.txt")
        _human_send_back(scheduler, legacy=True)
        assert scheduler.tasks[0].pushed_sha is None
        scheduler.tick([_available()])

    task = scheduler.tasks[0]
    assert task.status is TaskState.READY_FOR_REVIEW, task.needs_human_reason
    head = _git(remote, "rev-parse", "refs/heads/subsched/issue-1")
    assert task.pushed_sha == head
    assert "base1.txt" in _git(remote, "ls-tree", "--name-only", head).splitlines()
    # rebase rewrote the pushed history, which only the backfilled lease allows.
    assert _contains(remote, old_head, head) is (mode == "merge")


def test_send_back_with_diverged_branch_fails_closed_without_dispatch(tmp_path: Path) -> None:
    _seed, remote, _clone, scheduler = _setup(tmp_path, "merge")
    with patch("subsched.github.pull_requests.create_or_get_pull_request", return_value=_FAKE_PR):
        scheduler.tick([_available()])
        human_head = _hand_push(tmp_path, remote)
        worktree = Path(str(scheduler.tasks[0].worktree))
        (worktree / "local.txt").write_text("local\n", encoding="utf-8")
        _git(worktree, "add", "local.txt")
        _git(worktree, "commit", "-m", "unpushed local commit")
        _human_send_back(scheduler)
        rounds = scheduler.worker.rounds  # type: ignore[attr-defined]
        scheduler.tick([_available()])

    task = scheduler.tasks[0]
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.needs_human_reason is not None
    assert "diverged" in task.needs_human_reason
    assert scheduler.worker.rounds == rounds  # type: ignore[attr-defined]
    assert _git(remote, "rev-parse", "refs/heads/subsched/issue-1") == human_head
