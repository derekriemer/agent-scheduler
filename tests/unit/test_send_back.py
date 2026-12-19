"""#582: human send-back of an open PR's task (READY_FOR_REVIEW -> REVISING)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subsched.cli import app
from subsched.models import Issue, Task, TaskState
from subsched.send_back import SendBackError, send_back_task, write_send_back_note
from subsched.storage import JsonStateStore

runner = CliRunner()
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
SECRET = "sk-" + "1234567890abcdef1234567890abcdef"


def _seed(tmp_path: Path, **overrides: object) -> tuple[JsonStateStore, Path]:
    (tmp_path / ".git").mkdir(exist_ok=True)
    store = JsonStateStore(tmp_path)
    worktree = store.worktrees_dir / "issue-10"
    worktree.mkdir(parents=True)
    fields: dict[str, object] = {
        "status": TaskState.READY_FOR_REVIEW,
        "pr": 77,
        "worktree": str(worktree),
        "review_cycles": 2,
    }
    fields.update(overrides)
    task = replace(Task.from_issue(Issue(number=10, title="Ten")), **fields)  # type: ignore[arg-type]
    store.save_tasks((task,))
    return store, worktree


def test_send_back_queues_revision_writes_note_and_audits(tmp_path: Path) -> None:
    store, worktree = _seed(tmp_path)

    result = send_back_task(store, 10, note=f"  Please rename foo. token {SECRET} ", now=NOW)

    assert result.previous_status is TaskState.READY_FOR_REVIEW
    assert result.new_status is TaskState.REVISING
    assert result.round_number == 1
    task = store.load_tasks()[0]
    assert task.status is TaskState.REVISING
    assert task.send_back_rounds == 1
    assert task.revision_source == "human"
    assert task.review_cycles == 2  # never counts toward max_review_cycles
    assert task.pr == 77

    note_file = worktree / ".ai" / "reviews" / "10-h1.md"
    content = note_file.read_text(encoding="utf-8")
    assert "Please rename foo." in content
    assert SECRET not in content
    assert "[REDACTED]" in content
    assert oct(note_file.stat().st_mode & 0o777) == oct(0o600)

    audit = tmp_path / ".ai" / "audit" / "send_backs.jsonl"
    entry = json.loads(audit.read_text(encoding="utf-8").splitlines()[0])
    assert entry["issue_number"] == 10
    assert entry["pr"] == 77
    assert entry["round"] == 1
    assert entry["source"] == "human"
    assert SECRET not in entry["note"]
    assert entry["timestamp"] == NOW.isoformat()


def test_second_send_back_uses_next_round(tmp_path: Path) -> None:
    store, worktree = _seed(tmp_path, send_back_rounds=1)
    result = send_back_task(store, 10, note="again", now=NOW)
    assert result.round_number == 2
    assert (worktree / ".ai" / "reviews" / "10-h2.md").is_file()
    assert store.load_tasks()[0].send_back_rounds == 2


@pytest.mark.parametrize("note", ["", "   \n\t"])
def test_send_back_rejects_empty_note(tmp_path: Path, note: str) -> None:
    store, _ = _seed(tmp_path)
    with pytest.raises(SendBackError, match="note"):
        send_back_task(store, 10, note=note, now=NOW)
    assert store.load_tasks()[0].status is TaskState.READY_FOR_REVIEW


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"status": TaskState.READY}, "READY_FOR_REVIEW"),
        ({"status": TaskState.NEEDS_HUMAN, "pr": None}, "no open PR"),
        ({"status": TaskState.PR_REVIEW}, "READY_FOR_REVIEW"),
        ({"pr": None}, "no open PR"),
        ({"worktree": None}, "worktree"),
        ({"worktree": "/tmp/elsewhere/issue-10"}, "worktree"),
    ],
)
def test_send_back_fails_closed_on_ineligible_task(
    tmp_path: Path, overrides: dict[str, object], match: str
) -> None:
    store, worktree = _seed(tmp_path, **overrides)
    before = store.load_tasks()
    with pytest.raises(SendBackError, match=match):
        send_back_task(store, 10, note="fix it", now=NOW)
    assert store.load_tasks() == before
    assert not (worktree / ".ai" / "reviews").exists()


def test_send_back_unknown_issue(tmp_path: Path) -> None:
    store, _ = _seed(tmp_path)
    with pytest.raises(SendBackError, match="not in scheduler state"):
        send_back_task(store, 99, note="x", now=NOW)


def test_send_back_rejects_symlinked_reviews_directory(tmp_path: Path) -> None:
    store, worktree = _seed(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (worktree / ".ai").mkdir()
    os.symlink(outside, worktree / ".ai" / "reviews")
    with pytest.raises(SendBackError, match="symlink"):
        send_back_task(store, 10, note="x", now=NOW)
    assert list(outside.iterdir()) == []
    assert store.load_tasks()[0].status is TaskState.READY_FOR_REVIEW


def test_send_back_rejects_symlinked_ai_directory(tmp_path: Path) -> None:
    store, worktree = _seed(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, worktree / ".ai")
    with pytest.raises(SendBackError, match="symlink"):
        send_back_task(store, 10, note="x", now=NOW)
    assert list(outside.iterdir()) == []


def test_send_back_rejects_symlinked_note_file(tmp_path: Path) -> None:
    store, worktree = _seed(tmp_path)
    reviews = worktree / ".ai" / "reviews"
    reviews.mkdir(parents=True)
    target = tmp_path / "target.txt"
    target.write_text("untouched", encoding="utf-8")
    os.symlink(target, reviews / "10-h1.md")
    with pytest.raises(SendBackError, match="symlink"):
        send_back_task(store, 10, note="x", now=NOW)
    assert target.read_text(encoding="utf-8") == "untouched"
    assert (reviews / "10-h1.md").is_symlink()


def test_send_back_rejects_symlinked_worktree(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    store = JsonStateStore(tmp_path)
    real = tmp_path / "real"
    real.mkdir()
    store.worktrees_dir.mkdir(parents=True)
    os.symlink(real, store.worktrees_dir / "issue-10")
    task = replace(
        Task.from_issue(Issue(number=10, title="Ten")),
        status=TaskState.READY_FOR_REVIEW,
        pr=77,
        worktree=str(store.worktrees_dir / "issue-10"),
    )
    store.save_tasks((task,))
    with pytest.raises(SendBackError, match="symlink"):
        send_back_task(store, 10, note="x", now=NOW)
    assert list(real.iterdir()) == []


def test_write_send_back_note_overwrites_own_regular_file_atomically(tmp_path: Path) -> None:
    path = write_send_back_note(tmp_path, 10, 1, "first")
    path2 = write_send_back_note(tmp_path, 10, 1, "second")
    assert path == path2
    assert "second" in path.read_text(encoding="utf-8")
    assert sorted(p.name for p in path.parent.iterdir()) == ["10-h1.md"]


def test_cli_send_back(tmp_path: Path) -> None:
    store, _worktree = _seed(tmp_path)
    result = runner.invoke(
        app, ["--repository", str(tmp_path), "send-back", "10", "--note", "Please add tests"]
    )
    assert result.exit_code == 0, result.output
    assert "#10" in result.output
    assert "READY_FOR_REVIEW -> REVISING" in result.output
    assert ".ai/reviews/10-h1.md" in result.output
    assert store.load_tasks()[0].status is TaskState.REVISING


def test_cli_send_back_requires_note_and_reports_errors(tmp_path: Path) -> None:
    _seed(tmp_path)
    missing = runner.invoke(app, ["--repository", str(tmp_path), "send-back", "10"])
    assert missing.exit_code != 0
    empty = runner.invoke(
        app, ["--repository", str(tmp_path), "send-back", "10", "--note", "  "]
    )
    assert empty.exit_code == 1
    assert "Send-back error" in empty.output
    unknown = runner.invoke(
        app, ["--repository", str(tmp_path), "send-back", "11", "--note", "x"]
    )
    assert unknown.exit_code == 1


def test_mcp_send_back(tmp_path: Path) -> None:
    from subsched.mcp_server import McpToolError, send_back

    store, _ = _seed(tmp_path)
    result = send_back(10, "Please add tests", repository_path=str(tmp_path))
    assert result == {
        "issue_number": 10,
        "status": "REVISING",
        "round": 1,
        "note_file": ".ai/reviews/10-h1.md",
    }
    assert store.load_tasks()[0].revision_source == "human"
    with pytest.raises(McpToolError, match="send-back failed"):
        send_back(10, "again", repository_path=str(tmp_path))


def test_send_back_from_needs_human_with_open_pr(tmp_path: Path) -> None:
    """#582 follow-up: an escalated task that still has its PR can be sent back."""
    store, worktree = _seed(
        tmp_path, status=TaskState.NEEDS_HUMAN, needs_human_reason="push failed"
    )
    result = send_back_task(store, 10, note="Fixed the remote; please retry", now=NOW)

    assert result.previous_status is TaskState.NEEDS_HUMAN
    task = store.load_tasks()[0]
    assert task.status is TaskState.REVISING
    assert task.revision_source == "human"
    assert task.needs_human_reason is None
    assert (worktree / ".ai" / "reviews" / "10-h1.md").is_file()


def test_send_back_starts_a_fresh_runtime_budget(tmp_path: Path) -> None:
    """A send-back round is new work: execution.max_task_runtime must not keep counting from
    the task's first dispatch days ago (which would re-expire it the moment it is READY,
    RETRY or WAITING_CAPACITY again)."""
    first_dispatch = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    store, _ = _seed(tmp_path, run_started_at=first_dispatch)

    send_back_task(store, 10, note="Please rename foo.", now=NOW)

    assert store.load_tasks()[0].run_started_at is None
