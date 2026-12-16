"""#582: bringing an already-pushed task branch up to date (execution.branch_update)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from subsched import scheduler as scheduler_mod
from subsched.github import conflict as conflict_mod
from subsched.github import pull_requests as pr_mod
from subsched.github import push as push_mod
from subsched.models import (
    AgentResult,
    AgentResultKind,
    Capacity,
    CapacityState,
    Task,
    TaskState,
)
from subsched.router import AgentConfig, Router
from subsched.scheduler import Scheduler, ScriptedWorker
from subsched.storage import JsonStateStore

OLD_SHA = "a" * 40
NEW_SHA = "b" * 40


def _available(agent: str) -> Capacity:
    from datetime import UTC, datetime

    return Capacity(
        agent=agent,
        state=CapacityState.AVAILABLE,
        observed_at=datetime.now(UTC),
        source="provider",
        confidence="high",
    )


def _seed(tmp_path: Path, **overrides: Any) -> Task:
    worktree = tmp_path / "worktrees" / "issue-101"
    worktree.mkdir(parents=True)
    fields: dict[str, Any] = {
        "task_id": "github-101",
        "issue_number": 101,
        "title": "Task 101",
        "labels": (),
        "status": TaskState.REVISING,
        "worktree": str(worktree),
        "pr": 42,
        "pushed_sha": OLD_SHA,
    }
    fields.update(overrides)
    task = Task(**fields)
    JsonStateStore(tmp_path).save_tasks((task,))
    return task


def _scheduler(tmp_path: Path, **kwargs: Any) -> Scheduler:
    return Scheduler(
        store=JsonStateStore(tmp_path),
        router=Router([AgentConfig("claude", priority=100)]),
        worker=ScriptedWorker({(101, "claude"): (AgentResult(AgentResultKind.PASS),)}),
        worktree_root=tmp_path / "worktrees",
        push_enabled=True,
        repo="owner/repo",
        base_branch="main",
        **kwargs,
    )


class _Calls:
    def __init__(self) -> None:
        self.updates: list[str] = []
        self.pushes: list[dict[str, Any]] = []


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    update_status: conflict_mod.RebaseStatus = conflict_mod.RebaseStatus.SUCCESS,
    conflicted: tuple[str, ...] = (),
    push_kind: push_mod.PushResultKind = push_mod.PushResultKind.SUCCESS,
) -> _Calls:
    calls = _Calls()

    def rebase(worktree_dir: Path, base_branch: str = "main", **kw: object) -> Any:
        calls.updates.append("rebase")
        return conflict_mod.RebaseResult(status=update_status, conflicted_files=conflicted)

    def merge(worktree_dir: Path, base_branch: str = "main", **kw: object) -> Any:
        calls.updates.append("merge")
        return conflict_mod.RebaseResult(status=update_status, conflicted_files=conflicted)

    def push(worktree_dir: Path, branch_name: str, **kw: Any) -> push_mod.PushResult:
        calls.pushes.append({"branch": branch_name, **kw})
        return push_mod.PushResult(kind=push_kind, output="out", branch=branch_name)

    monkeypatch.setattr(conflict_mod, "rebase_onto_base", rebase)
    monkeypatch.setattr(conflict_mod, "merge_base_into", merge)
    monkeypatch.setattr(
        conflict_mod, "fetch_base", lambda wt, base, **kw: f"refs/remotes/origin/{base}"
    )
    monkeypatch.setattr(push_mod, "push_task_branch", push)
    monkeypatch.setattr(pr_mod, "find_close_keyword_commits", lambda *a, **k: ())
    monkeypatch.setattr(
        pr_mod,
        "create_or_get_pull_request",
        lambda task, branch_name, **kw: pr_mod.PullRequestResult(
            kind=pr_mod.PullRequestResultKind.SUCCESS,
            info=pr_mod.PullRequestInfo(
                number=42, url="https://example.invalid/pull/42", title="t", body="b"
            ),
        ),
    )
    monkeypatch.setattr(scheduler_mod, "git_head_commit", lambda *a, **k: NEW_SHA)
    return calls


def test_scheduler_rejects_unknown_branch_update(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="branch_update"):
        _scheduler(tmp_path, branch_update="squash")


def test_first_push_keeps_rebase_and_plain_push_in_merge_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, status=TaskState.READY, pr=None, pushed_sha=None)
    calls = _patch(monkeypatch)
    scheduler = _scheduler(tmp_path, branch_update="merge")
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert task.status is TaskState.READY_FOR_REVIEW
    assert calls.updates == ["rebase"]
    assert calls.pushes[0].get("expected_remote_sha") is None
    assert task.pushed_sha == NEW_SHA


def test_already_pushed_rebase_mode_pushes_with_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    calls = _patch(monkeypatch)
    scheduler = _scheduler(tmp_path)
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert calls.updates == ["rebase"]
    assert calls.pushes == [
        {"branch": "subsched/issue-101", "expected_remote_sha": OLD_SHA}
    ]
    assert task.status is TaskState.READY_FOR_REVIEW
    assert task.pushed_sha == NEW_SHA


def test_lease_rejection_escalates_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    calls = _patch(monkeypatch, push_kind=push_mod.PushResultKind.LEASE_REJECTED)
    scheduler = _scheduler(tmp_path)
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert len(calls.pushes) == 1
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.needs_human_reason is not None
    assert "someone else pushed" in task.needs_human_reason
    assert task.pushed_sha == OLD_SHA


def test_legacy_pr_without_recorded_sha_never_force_pushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, pushed_sha=None)
    calls = _patch(monkeypatch)
    scheduler = _scheduler(tmp_path)
    scheduler.tick([_available("claude")])

    assert calls.updates == ["rebase"]
    assert calls.pushes[0].get("expected_remote_sha") is None
    assert scheduler.tasks[0].pushed_sha == NEW_SHA


def test_already_pushed_merge_mode_merges_and_plain_pushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    calls = _patch(monkeypatch)
    scheduler = _scheduler(tmp_path, branch_update="merge")
    scheduler.tick([_available("claude")])

    assert calls.updates == ["merge"]
    assert calls.pushes[0].get("expected_remote_sha") is None
    assert scheduler.tasks[0].status is TaskState.READY_FOR_REVIEW


@pytest.mark.parametrize("mode", ["rebase", "merge"])
def test_update_conflict_escalates_with_files_and_no_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _seed(tmp_path)
    calls = _patch(
        monkeypatch,
        update_status=conflict_mod.RebaseStatus.CONFLICT,
        conflicted=("src/a.py",),
    )
    scheduler = _scheduler(tmp_path, branch_update=mode)
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert calls.updates == [mode]
    assert calls.pushes == []
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.needs_human_reason is not None
    assert "src/a.py" in task.needs_human_reason


def test_merge_failure_reason_names_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    _patch(monkeypatch, update_status=conflict_mod.RebaseStatus.FAILURE)
    scheduler = _scheduler(tmp_path, branch_update="merge")
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.needs_human_reason is not None
    assert task.needs_human_reason.startswith("merge failed")


def test_push_success_records_sha_even_when_pr_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, status=TaskState.READY, pr=None, pushed_sha=None)
    _patch(monkeypatch)
    monkeypatch.setattr(
        pr_mod,
        "create_or_get_pull_request",
        lambda task, branch_name, **kw: pr_mod.PullRequestResult(
            kind=pr_mod.PullRequestResultKind.FAILURE, info=None, output="gh down"
        ),
    )
    scheduler = _scheduler(tmp_path)
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.pushed_sha == NEW_SHA


def test_malformed_head_output_is_never_recorded_as_pushed_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, status=TaskState.READY, pr=None, pushed_sha=None)
    _patch(monkeypatch)
    monkeypatch.setattr(scheduler_mod, "git_head_commit", lambda *a, **k: "not a sha\n")
    scheduler = _scheduler(tmp_path)
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert task.status is TaskState.READY_FOR_REVIEW
    assert task.pushed_sha is None


@pytest.mark.parametrize("source", ["human", "conflict"])
def test_send_back_revision_skips_automated_review_and_cycle_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """#582: a send-back revision returns straight to READY_FOR_REVIEW even when
    pr_review_enabled, and never consumes max_review_cycles."""
    _seed(tmp_path, review_cycles=1, send_back_rounds=1, revision_source=source)
    _patch(monkeypatch)
    scheduler = _scheduler(tmp_path, pr_review_enabled=True, max_review_cycles=1)
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert task.status is TaskState.READY_FOR_REVIEW
    assert task.dispatch_status is TaskState.REVISING
    assert task.review_cycles == 1
    assert task.send_back_rounds == 1
    assert task.revision_source is None


def test_automated_revision_still_goes_through_pr_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, review_cycles=1)
    _patch(monkeypatch)
    scheduler = _scheduler(tmp_path, pr_review_enabled=True)
    scheduler.tick([_available("claude")])
    assert scheduler.tasks[0].status is TaskState.PR_REVIEW


class _OrderWorker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def run(self, task: Task, agent: str) -> AgentResult:
        self.events.append("worker")
        return AgentResult(AgentResultKind.PASS)


@pytest.mark.parametrize("source,fetched", [("conflict", True), ("human", False), (None, False)])
def test_conflict_send_back_fetches_base_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str | None, fetched: bool
) -> None:
    """#582: the agent merges origin/<base>, so it must be fresh before the dispatch."""
    _seed(tmp_path, revision_source=source, send_back_rounds=1 if source else 0)
    _patch(monkeypatch)
    events: list[str] = []

    def fetch(worktree_dir: Path, base_branch: str, **kw: object) -> str:
        events.append(f"fetch:{base_branch}")
        return f"refs/remotes/origin/{base_branch}"

    monkeypatch.setattr(conflict_mod, "fetch_base", fetch)
    scheduler = _scheduler(tmp_path)
    scheduler.worker = _OrderWorker(events)
    scheduler.tick([_available("claude")])

    assert events == (["fetch:main", "worker"] if fetched else ["worker"])
    assert scheduler.tasks[0].status is TaskState.READY_FOR_REVIEW


def test_conflict_send_back_fails_closed_when_base_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, revision_source="conflict", send_back_rounds=1)
    _patch(monkeypatch)
    events: list[str] = []
    monkeypatch.setattr(
        conflict_mod,
        "fetch_base",
        lambda *a, **k: conflict_mod.RebaseResult(
            status=conflict_mod.RebaseStatus.FAILURE, output="fetch failed; output hidden"
        ),
    )
    scheduler = _scheduler(tmp_path)
    scheduler.worker = _OrderWorker(events)
    scheduler.tick([_available("claude")])

    task = scheduler.tasks[0]
    assert events == []
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.needs_human_reason is not None
    assert "could not fetch" in task.needs_human_reason
