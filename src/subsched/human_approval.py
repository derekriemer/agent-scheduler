"""Per-label human plan approval gate (#578).

Issues carrying a label configured in `workflow.human_approval.labels` are planned
and then stopped in AWAITING_HUMAN_APPROVAL. An operator reads the plan (and, for the
'prototype' policy, auditions the artifacts) and either approves it, letting the next
dispatch implement it, or rejects it with feedback for the next planning attempt.
"""

from __future__ import annotations

import json
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from subsched.models import Task, TaskState
from subsched.plan_review import artifacts_dir, plan_path
from subsched.storage import JsonStateStore
from subsched.structured_logger import redact_sensitive_text

__all__ = [
    "ApprovalError",
    "PlanView",
    "approve_plan",
    "artifacts_dir",
    "gate_policy",
    "list_artifacts",
    "reject_plan",
    "show_plan",
]


class ApprovalError(ValueError):
    """Raised when an approval operation or artifact check cannot be applied safely."""


@dataclass(frozen=True, slots=True)
class PlanView:
    issue_number: int
    status: TaskState
    policy: str | None
    plan_file: Path
    plan_text: str | None
    artifacts_dir: Path
    artifacts: tuple[str, ...]


def gate_policy(labels: Iterable[str], policies: Sequence[tuple[str, str]]) -> str | None:
    """Return the strictest human-approval policy the labels trigger, or None.

    'prototype' wins over 'plan' because it is a superset of it.
    """
    present = set(labels)
    matched = {policy for label, policy in policies if label in present}
    if "prototype" in matched:
        return "prototype"
    if "plan" in matched:
        return "plan"
    return None


def _reject_symlinks(root: Path, relative: Path) -> None:
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ApprovalError(f"refusing to follow symlink: {current}")


def list_artifacts(worktree: Path, issue_number: int) -> tuple[str, ...]:
    """List artifact file names, failing closed on symlinks or non-regular entries."""
    relative = artifacts_dir(issue_number)
    _reject_symlinks(worktree, relative)
    directory = worktree / relative
    if not directory.exists():
        return ()
    if not directory.is_dir():
        raise ApprovalError(f"artifact path is not a directory: {directory}")
    names: list[str] = []
    for entry in directory.iterdir():
        mode = entry.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise ApprovalError(f"refusing symlinked artifact: {entry.name}")
        if not stat.S_ISREG(mode):
            raise ApprovalError(f"artifact is not a regular file: {entry.name}")
        names.append(entry.name)
    return tuple(sorted(names))


def _task_worktree(store: JsonStateStore, task: Task) -> Path:
    """Return the task's worktree only if it is the expected, non-symlinked path."""
    expected = store.worktrees_dir / f"issue-{task.issue_number}"
    if not task.worktree or Path(task.worktree).absolute() != expected.absolute():
        raise ApprovalError(
            f"issue #{task.issue_number} has no worktree at the expected path {expected}"
        )
    if store.worktrees_dir.is_symlink() or expected.is_symlink():
        raise ApprovalError(f"refusing to follow symlinked worktree: {expected}")
    if not expected.is_dir():
        raise ApprovalError(f"worktree is missing: {expected}")
    return expected


def _find(tasks: Sequence[Task], issue_number: int) -> Task:
    for task in tasks:
        if task.issue_number == issue_number:
            return task
    raise ApprovalError(f"issue #{issue_number} is not in scheduler state")


def _require_awaiting(task: Task) -> None:
    if task.status is not TaskState.AWAITING_HUMAN_APPROVAL:
        raise ApprovalError(
            f"issue #{task.issue_number} is not in AWAITING_HUMAN_APPROVAL "
            f"(status: {task.status.value})"
        )


def _audit(store: JsonStateStore, entry: dict[str, object]) -> None:
    audit_dir = store.path.parent / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    with (audit_dir / "plan_approvals.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _save(store: JsonStateStore, tasks: Sequence[Task], replacement: Task) -> None:
    updated = tuple(
        replacement if task.issue_number == replacement.issue_number else task for task in tasks
    )
    store.save_tasks(updated, paused=store.is_paused())


def approve_plan(
    store: JsonStateStore,
    issue_number: int,
    *,
    note: str | None,
    artifacts: Sequence[str],
    now: datetime | None = None,
) -> Task:
    """Approve an AWAITING_HUMAN_APPROVAL plan; the next dispatch implements it."""
    current = now or datetime.now(UTC)
    sanitized = redact_sensitive_text(note.strip()) if note and note.strip() else None
    with store.lock():
        tasks = store.load_tasks()
        task = _find(tasks, issue_number)
        _require_awaiting(task)
        chosen = tuple(dict.fromkeys(artifacts))
        if chosen:
            available = set(list_artifacts(_task_worktree(store, task), issue_number))
            missing = [name for name in chosen if name not in available]
            if missing:
                raise ApprovalError(f"artifact(s) not found: {', '.join(missing)}")
        approved = task.transition(TaskState.READY, now=current)
        approved = replace(
            approved,
            plan_approved=True,
            human_plan_approved=True,
            human_plan_note=sanitized,
            approved_artifacts=chosen,
        )
        _save(store, tasks, approved)
        _audit(
            store,
            {
                "issue_number": issue_number,
                "decision": "approve",
                "note": sanitized,
                "artifacts": list(chosen),
                "timestamp": current.isoformat(),
            },
        )
        return approved


def reject_plan(
    store: JsonStateStore,
    issue_number: int,
    *,
    note: str,
    now: datetime | None = None,
) -> Task:
    """Reject an AWAITING_HUMAN_APPROVAL plan; the next dispatch re-plans with the note."""
    current = now or datetime.now(UTC)
    sanitized = redact_sensitive_text(note.strip())
    if not sanitized:
        raise ApprovalError("a rejection note is required so the next plan can address it")
    with store.lock():
        tasks = store.load_tasks()
        task = _find(tasks, issue_number)
        _require_awaiting(task)
        rejected = task.transition(TaskState.READY, now=current)
        rejected = replace(
            rejected,
            plan_approved=False,
            human_plan_approved=False,
            human_plan_note=sanitized,
            approved_artifacts=(),
        )
        _save(store, tasks, rejected)
        _audit(
            store,
            {
                "issue_number": issue_number,
                "decision": "reject",
                "note": sanitized,
                "artifacts": [],
                "timestamp": current.isoformat(),
            },
        )
        return rejected


def show_plan(store: JsonStateStore, issue_number: int) -> PlanView:
    """Read an issue's plan and artifact list from its task worktree."""
    with store.lock():
        task = _find(store.load_tasks(), issue_number)
    worktree = _task_worktree(store, task)
    relative_plan = plan_path(issue_number)
    _reject_symlinks(worktree, relative_plan)
    plan_file = worktree / relative_plan
    plan_text = plan_file.read_text(encoding="utf-8") if plan_file.is_file() else None
    return PlanView(
        issue_number=issue_number,
        status=task.status,
        policy=task.human_approval_policy,
        plan_file=plan_file,
        plan_text=plan_text,
        artifacts_dir=worktree / artifacts_dir(issue_number),
        artifacts=list_artifacts(worktree, issue_number),
    )
