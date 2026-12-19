"""#582: send an open PR's task back to a worker without closing the PR.

A maintainer (`subsched send-back`) or the reconcile conflict check writes a
Scheduler-owned note to `.ai/reviews/{N}-h{k}.md` in the task worktree and moves the
task READY_FOR_REVIEW (or NEEDS_HUMAN) -> REVISING. The REVISING dispatch reads that note (see
`build_revision_prompt`). Send-back rounds never count toward max_review_cycles.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import stat
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from subsched.models import Task, TaskState
from subsched.storage import JsonStateStore

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


# States a send-back may start from (the task must also have a PR and its worktree).
SEND_BACK_STATES = frozenset({TaskState.READY_FOR_REVIEW, TaskState.NEEDS_HUMAN})


class SendBackError(RuntimeError):
    """Raised when a task cannot be safely sent back."""


@dataclass(frozen=True, slots=True)
class SendBackResult:
    issue_number: int
    previous_status: TaskState
    new_status: TaskState
    round_number: int
    note_file: str


def send_back_note_relpath(issue_number: int, round_number: int) -> str:
    return f".ai/reviews/{issue_number}-h{round_number}.md"


def validate_send_back_target(task: Task, worktrees_dir: Path) -> tuple[Path, int]:
    """Return the task worktree and PR number if it may be sent back; raise otherwise."""
    if task.status not in SEND_BACK_STATES:
        raise SendBackError(
            f"issue #{task.issue_number} is not READY_FOR_REVIEW or NEEDS_HUMAN "
            f"(status: {task.status.value})"
        )
    if task.pr is None:
        raise SendBackError(f"issue #{task.issue_number} has no open PR to send back")
    expected = worktrees_dir / f"issue-{task.issue_number}"
    if task.worktree is None or Path(task.worktree) != expected:
        raise SendBackError(
            f"issue #{task.issue_number} has a missing or unexpected worktree path"
        )
    return expected, task.pr


def queue_send_back(task: Task, *, source: str, now: datetime) -> Task:
    """READY_FOR_REVIEW/NEEDS_HUMAN -> REVISING for the next send-back round (pure).

    Clears `run_started_at` so execution.max_task_runtime measures this round from its own
    dispatch, not from the task's first dispatch (possibly days ago, while it sat in review).
    """
    return replace(
        task.transition(TaskState.REVISING, now=now),
        send_back_rounds=task.send_back_rounds + 1,
        revision_source=source,
        run_started_at=None,
    )


def write_send_back_note(
    worktree_dir: Path, issue_number: int, round_number: int, body: str
) -> Path:
    """Atomically write `.ai/reviews/{N}-h{k}.md` without following any symlink.

    Each directory is opened relative to its parent's descriptor with O_NOFOLLOW, so a
    symlinked worktree, `.ai`, or `reviews` (or one swapped in meanwhile) is refused
    instead of redirecting the write. An existing note path must be a regular file.
    """
    if issue_number <= 0 or round_number <= 0:
        raise SendBackError("invalid send-back note identity")
    name = f"{issue_number}-h{round_number}.md"
    try:
        current = os.open(worktree_dir, _DIR_FLAGS)
    except OSError as error:
        raise SendBackError(
            "refusing to write send-back note: worktree is a symlink or not a directory"
        ) from error
    opened = [current]
    try:
        for part in (".ai", "reviews"):
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, 0o700, dir_fd=current)
            try:
                current = os.open(part, _DIR_FLAGS, dir_fd=current)
            except OSError as error:
                raise SendBackError(
                    f"refusing to write send-back note: {part} is a symlink or not a directory"
                ) from error
            opened.append(current)
        try:
            existing = os.stat(name, dir_fd=current, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        if existing is not None and not stat.S_ISREG(existing.st_mode):
            raise SendBackError(
                "refusing to write send-back note: note path is a symlink or not a regular file"
            )
        temporary = f".{name}.{secrets.token_hex(8)}.tmp"
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=current,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, name, src_dir_fd=current, dst_dir_fd=current)
            os.fsync(current)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary, dir_fd=current)
            raise
    except OSError as error:
        raise SendBackError(f"could not write send-back note: {type(error).__name__}") from error
    finally:
        for descriptor in reversed(opened):
            os.close(descriptor)
    return worktree_dir / ".ai" / "reviews" / name


def human_note_body(issue_number: int, pr: int, round_number: int, note: str) -> str:
    return (
        f"# Maintainer send-back (round {round_number})\n\n"
        f"The maintainer of PR #{pr} for issue #{issue_number} sent it back with this note:\n\n"
        f"{note}\n"
    )


def append_send_back_audit(
    store: JsonStateStore,
    *,
    issue_number: int,
    pr: int | None,
    round_number: int,
    source: str,
    note: str,
    now: datetime,
) -> None:
    """Append one entry to `.ai/audit/send_backs.jsonl` (same style as resolutions)."""
    audit_dir = store.path.parent / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "issue_number": issue_number,
        "pr": pr,
        "round": round_number,
        "source": source,
        "note": note,
        "timestamp": now.isoformat(),
    }
    with (audit_dir / "send_backs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def send_back_task(
    store: JsonStateStore,
    issue_number: int,
    note: str,
    *,
    now: datetime | None = None,
) -> SendBackResult:
    """Send a READY_FOR_REVIEW or NEEDS_HUMAN task with a PR back to a worker with a
    maintainer note."""
    from subsched.structured_logger import redact_sensitive_text

    current = now or datetime.now(UTC)
    sanitized_note = redact_sensitive_text(note.strip())
    if not sanitized_note:
        raise SendBackError("send-back note must not be empty")

    with store.lock():
        tasks = store.load_tasks()
        matches = [t for t in tasks if t.issue_number == issue_number]
        if not matches:
            raise SendBackError(f"issue #{issue_number} is not in scheduler state")
        task = matches[0]
        worktree, pr = validate_send_back_target(task, store.worktrees_dir)
        round_number = task.send_back_rounds + 1
        write_send_back_note(
            worktree,
            issue_number,
            round_number,
            human_note_body(issue_number, pr, round_number, sanitized_note),
        )
        replacement = queue_send_back(task, source="human", now=current)
        store.save_tasks(
            tuple(replacement if t.issue_number == issue_number else t for t in tasks),
            paused=store.is_paused(),
        )
        append_send_back_audit(
            store,
            issue_number=issue_number,
            pr=pr,
            round_number=round_number,
            source="human",
            note=sanitized_note,
            now=current,
        )
    return SendBackResult(
        issue_number=issue_number,
        previous_status=task.status,
        new_status=replacement.status,
        round_number=round_number,
        note_file=send_back_note_relpath(issue_number, round_number),
    )
