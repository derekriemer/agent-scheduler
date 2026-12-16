from __future__ import annotations

import contextlib
import re
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from subsched.agents.process import redact_sensitive_command_audit
from subsched.config import ConfigError, validate_base_branch
from subsched.gitenv import git_safe_env
from subsched.models import ALLOWED_TRANSITIONS, Task, TaskState


class RebaseStatus(StrEnum):
    SUCCESS = "SUCCESS"
    CONFLICT = "CONFLICT"
    ALREADY_UP_TO_DATE = "ALREADY_UP_TO_DATE"
    FAILURE = "FAILURE"


@dataclass(frozen=True, slots=True)
class RebaseResult:
    status: RebaseStatus
    conflicted_files: tuple[str, ...] = ()
    output: str = ""


def fetch_base(
    worktree_dir: Path, base_branch: str, timeout_seconds: float = 60.0
) -> str | RebaseResult:
    """Validate and fetch `base_branch`; return its remote-tracking ref or a FAILURE."""
    try:
        validated_base = validate_base_branch(base_branch)
    except ConfigError as error:
        return RebaseResult(status=RebaseStatus.FAILURE, output=str(error))

    fetch_argv = ["git", "fetch", "--no-tags", "origin", "--", validated_base]
    try:
        fetch_proc = subprocess.run(
            fetch_argv,
            cwd=str(worktree_dir),
            env=git_safe_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        return RebaseResult(
            status=RebaseStatus.FAILURE,
            output=f"fetch execution failed: {err}",
        )

    if fetch_proc.returncode != 0:
        return RebaseResult(
            status=RebaseStatus.FAILURE,
            output="fetch failed; output hidden",
        )
    return f"refs/remotes/origin/{validated_base}"


def _run_update(
    worktree_dir: Path, argv: list[str], abort_argv: list[str], label: str, timeout_seconds: float
) -> RebaseResult:
    """Run a rebase/merge; on failure list conflicted files and always abort cleanly."""
    update_env = git_safe_env()
    update_env["LC_ALL"] = "C"
    try:
        proc = subprocess.run(
            argv,
            cwd=str(worktree_dir),
            env=update_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        return RebaseResult(
            status=RebaseStatus.FAILURE,
            output=f"{label} execution failed: {err}",
        )

    output = f"{proc.stdout}\n{proc.stderr}"
    redacted = redact_sensitive_command_audit(tuple(output.splitlines()))
    clean_output = "\n".join(redacted)

    if proc.returncode == 0:
        lowered = clean_output.casefold()
        if "up to date" in lowered or "up-to-date" in lowered:
            return RebaseResult(
                status=RebaseStatus.ALREADY_UP_TO_DATE,
                output=clean_output,
            )
        return RebaseResult(status=RebaseStatus.SUCCESS, output=clean_output)

    # Check for conflicted files
    conflicted_files: list[str] = []
    with contextlib.suppress(Exception):
        diff_proc = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=U"],
            cwd=str(worktree_dir),
            env=git_safe_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10.0,
            check=False,
        )
        if diff_proc.returncode == 0 and diff_proc.stdout.strip():
            conflicted_files = [f.strip() for f in diff_proc.stdout.splitlines() if f.strip()]

    # Always abort to leave worktree in a clean recoverable state
    with contextlib.suppress(Exception):
        subprocess.run(
            abort_argv,
            cwd=str(worktree_dir),
            env=git_safe_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )

    if conflicted_files or "conflict" in clean_output.casefold():
        return RebaseResult(
            status=RebaseStatus.CONFLICT,
            conflicted_files=tuple(conflicted_files),
            output=clean_output,
        )

    return RebaseResult(status=RebaseStatus.FAILURE, output=clean_output)


def rebase_onto_base(
    worktree_dir: Path,
    base_branch: str = "main",
    timeout_seconds: float = 60.0,
) -> RebaseResult:
    """Fetch and rebase onto the latest remote base, aborting cleanly on conflict."""
    remote_base_ref = fetch_base(worktree_dir, base_branch, timeout_seconds)
    if isinstance(remote_base_ref, RebaseResult):
        return remote_base_ref
    return _run_update(
        worktree_dir,
        ["git", "rebase", remote_base_ref],
        ["git", "rebase", "--abort"],
        "rebase",
        timeout_seconds,
    )


def merge_base_into(
    worktree_dir: Path,
    base_branch: str = "main",
    timeout_seconds: float = 60.0,
) -> RebaseResult:
    """#582: fetch the remote base and merge it into the task branch without rewriting
    already-pushed history, aborting cleanly (`git merge --abort`) on conflict."""
    remote_base_ref = fetch_base(worktree_dir, base_branch, timeout_seconds)
    if isinstance(remote_base_ref, RebaseResult):
        return remote_base_ref
    return _run_update(
        worktree_dir,
        ["git", "merge", "--no-edit", remote_base_ref],
        ["git", "merge", "--abort"],
        "merge",
        timeout_seconds,
    )


def handle_rebase_outcome(
    task: Task, result: RebaseResult, *, operation: str = "rebase"
) -> tuple[Task, str]:
    """Transition task according to rebase (or #582 merge) outcome."""
    if result.status in {RebaseStatus.SUCCESS, RebaseStatus.ALREADY_UP_TO_DATE}:
        if task.status == TaskState.NEEDS_REBASE:
            return (
                task.transition(TaskState.READY),
                f"{operation} completed cleanly; transitioned to READY",
            )
        return task, f"{operation} completed cleanly"
    elif result.status == RebaseStatus.CONFLICT:
        files = list(result.conflicted_files)
        msg = f"merge conflict detected in {files}; escalated to NEEDS_HUMAN"
        if TaskState.NEEDS_HUMAN in ALLOWED_TRANSITIONS.get(task.status, frozenset()):
            return task.transition(TaskState.NEEDS_HUMAN, reason=msg), msg
        if task.status == TaskState.IN_PROGRESS:
            verifying = task.transition(TaskState.VERIFYING)
            return verifying.transition(TaskState.NEEDS_HUMAN, reason=msg), msg
        if task.status == TaskState.FAILED:
            return task, msg
        return task.transition(TaskState.FAILED), msg
    else:
        msg = f"{operation} failed: {result.output}; escalated to NEEDS_HUMAN"
        if TaskState.NEEDS_HUMAN in ALLOWED_TRANSITIONS.get(task.status, frozenset()):
            return task.transition(TaskState.NEEDS_HUMAN, reason=msg), msg
        if task.status == TaskState.IN_PROGRESS:
            verifying = task.transition(TaskState.VERIFYING)
            return verifying.transition(TaskState.NEEDS_HUMAN, reason=msg), msg
        if task.status == TaskState.FAILED:
            return task, msg
        return task.transition(TaskState.FAILED), msg


class BranchSyncKind(StrEnum):
    UP_TO_DATE = "UP_TO_DATE"
    FAST_FORWARDED = "FAST_FORWARDED"
    # The worktree already contains the remote head plus unpushed local commits
    # (e.g. a retry after a failed verification of an earlier send-back dispatch).
    LOCAL_AHEAD = "LOCAL_AHEAD"
    FAILURE = "FAILURE"


@dataclass(frozen=True, slots=True)
class BranchSyncResult:
    kind: BranchSyncKind
    # The remote branch head (what is actually pushed), when known.
    head: str | None = None
    reason: str = ""


_TASK_BRANCH_RE = re.compile(r"subsched/issue-[1-9][0-9]*")
_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _git_in(
    worktree_dir: Path, args: list[str], timeout_seconds: float
) -> subprocess.CompletedProcess[str] | None:
    env = git_safe_env()
    env["LC_ALL"] = "C"
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(worktree_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _sync_failure(reason: str, head: str | None = None) -> BranchSyncResult:
    return BranchSyncResult(kind=BranchSyncKind.FAILURE, head=head, reason=reason)


def sync_pushed_branch(
    worktree_dir: Path, branch_name: str, timeout_seconds: float = 60.0
) -> BranchSyncResult:
    """#582: bring commits pushed to the PR branch by someone else (typically the
    maintainer) into the task worktree before a send-back dispatch.

    Fetches `refs/heads/<branch>` from origin, then compares it with the worktree HEAD:
    equal -> UP_TO_DATE; HEAD is an ancestor -> `git merge --ff-only` (never a reset),
    refused when the worktree has tracked changes or untracked files outside the
    Scheduler-owned `.ai/`; remote is an ancestor of HEAD -> LOCAL_AHEAD (unpushed local
    commits, nothing to bring in). Anything else (diverged, missing remote branch, any
    git failure) -> FAILURE, and the worktree is left untouched.
    """
    if not _TASK_BRANCH_RE.fullmatch(branch_name):
        return _sync_failure(f"refusing to sync non-task branch {branch_name!r}")
    tracking = f"refs/remotes/origin/{branch_name}"
    fetched = _git_in(
        worktree_dir,
        ["fetch", "--no-tags", "origin", "--", f"+refs/heads/{branch_name}:{tracking}"],
        timeout_seconds,
    )
    if fetched is None or fetched.returncode != 0:
        return _sync_failure(
            f"could not fetch {branch_name} from origin (missing remote branch or fetch "
            "failure; output hidden)"
        )
    remote = _git_in(worktree_dir, ["rev-parse", "--verify", f"{tracking}^{{commit}}"], 10.0)
    local = _git_in(worktree_dir, ["rev-parse", "--verify", "HEAD^{commit}"], 10.0)
    if remote is None or local is None or remote.returncode != 0 or local.returncode != 0:
        return _sync_failure("could not resolve the remote or local branch head")
    remote_head = remote.stdout.strip()
    local_head = local.stdout.strip()
    if not _SHA_RE.fullmatch(remote_head) or not _SHA_RE.fullmatch(local_head):
        return _sync_failure("git returned a malformed commit id")
    if remote_head == local_head:
        return BranchSyncResult(kind=BranchSyncKind.UP_TO_DATE, head=remote_head)

    def is_ancestor(older: str, newer: str) -> bool | None:
        res = _git_in(worktree_dir, ["merge-base", "--is-ancestor", older, newer], 30.0)
        if res is None or res.returncode not in (0, 1):
            return None
        return res.returncode == 0

    local_behind = is_ancestor(local_head, remote_head)
    if local_behind is None:
        return _sync_failure("could not compare the local and remote branch heads")
    if not local_behind:
        local_ahead = is_ancestor(remote_head, local_head)
        if local_ahead is None:
            return _sync_failure("could not compare the local and remote branch heads")
        if local_ahead:
            return BranchSyncResult(kind=BranchSyncKind.LOCAL_AHEAD, head=remote_head)
        return _sync_failure(
            f"{branch_name} on origin ({remote_head}) and the task worktree ({local_head}) "
            "have diverged (history was rewritten or both sides committed)"
        )

    status = _git_in(worktree_dir, ["status", "--porcelain=v1", "-z", "-uall"], 30.0)
    if status is None or status.returncode != 0:
        return _sync_failure("could not check the task worktree for uncommitted changes")
    for entry in status.stdout.split("\0"):
        if not entry:
            continue
        parts = entry[3:].split("/")
        if entry[:2] != "??" or len(parts) < 2 or parts[0] != ".ai":
            return _sync_failure(
                f"the task worktree has uncommitted or untracked changes; refusing to "
                f"fast-forward it to the commits pushed to {branch_name}"
            )
    merged = _git_in(worktree_dir, ["merge", "--ff-only", remote_head], timeout_seconds)
    if merged is None or merged.returncode != 0:
        return _sync_failure(f"could not fast-forward the task worktree to {remote_head}")
    return BranchSyncResult(kind=BranchSyncKind.FAST_FORWARDED, head=remote_head)
