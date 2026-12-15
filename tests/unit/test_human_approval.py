"""Unit tests for the per-label human plan approval gate (#578)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subsched.cli import app
from subsched.contract import build_plan_prompt, build_worker_prompt
from subsched.human_approval import (
    ApprovalError,
    approve_plan,
    artifacts_dir,
    gate_policy,
    list_artifacts,
    reject_plan,
    show_plan,
)
from subsched.models import Issue, Task, TaskState
from subsched.plan_review import plan_path
from subsched.storage import JsonStateStore

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
POLICIES = (("a11y-interface", "plan"), ("earcon", "prototype"))
runner = CliRunner()


# --- gate_policy ---------------------------------------------------------------------


def test_gate_policy_none_for_ungated_labels() -> None:
    assert gate_policy(("python", "library"), POLICIES) is None
    assert gate_policy((), POLICIES) is None
    assert gate_policy(("a11y-interface",), ()) is None


def test_gate_policy_returns_matching_policy() -> None:
    assert gate_policy(("a11y-interface",), POLICIES) == "plan"
    assert gate_policy(("earcon",), POLICIES) == "prototype"


def test_gate_policy_prototype_wins_over_plan() -> None:
    assert gate_policy(("a11y-interface", "earcon"), POLICIES) == "prototype"
    assert gate_policy(("earcon", "a11y-interface"), POLICIES) == "prototype"


# --- artifacts -----------------------------------------------------------------------


def test_artifacts_dir_is_under_plans() -> None:
    assert artifacts_dir(418) == Path(".ai/plans/418/artifacts")
    with pytest.raises(ValueError):
        artifacts_dir(0)


def test_list_artifacts_missing_dir_is_empty(tmp_path: Path) -> None:
    assert list_artifacts(tmp_path, 418) == ()


def test_list_artifacts_returns_sorted_regular_files(tmp_path: Path) -> None:
    directory = tmp_path / artifacts_dir(418)
    directory.mkdir(parents=True)
    (directory / "sent-b.wav").write_bytes(b"RIFF")
    (directory / "sent-a.wav").write_bytes(b"RIFF")
    assert list_artifacts(tmp_path, 418) == ("sent-a.wav", "sent-b.wav")


def test_list_artifacts_rejects_symlinked_file(tmp_path: Path) -> None:
    directory = tmp_path / artifacts_dir(418)
    directory.mkdir(parents=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("x", encoding="utf-8")
    (directory / "sent.wav").symlink_to(outside)
    with pytest.raises(ApprovalError, match="symlink"):
        list_artifacts(tmp_path, 418)


def test_list_artifacts_rejects_symlinked_directory(tmp_path: Path) -> None:
    real = tmp_path / "elsewhere"
    real.mkdir()
    (real / "sent.wav").write_bytes(b"RIFF")
    link = tmp_path / artifacts_dir(418)
    link.parent.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ApprovalError, match="symlink"):
        list_artifacts(tmp_path, 418)


def test_list_artifacts_rejects_symlinked_parent(tmp_path: Path) -> None:
    real = tmp_path / "elsewhere"
    (real / "artifacts").mkdir(parents=True)
    (real / "artifacts" / "sent.wav").write_bytes(b"RIFF")
    (tmp_path / ".ai" / "plans").mkdir(parents=True)
    (tmp_path / ".ai" / "plans" / "418").symlink_to(real, target_is_directory=True)
    with pytest.raises(ApprovalError, match="symlink"):
        list_artifacts(tmp_path, 418)


def test_list_artifacts_rejects_subdirectory(tmp_path: Path) -> None:
    directory = tmp_path / artifacts_dir(418)
    (directory / "nested").mkdir(parents=True)
    with pytest.raises(ApprovalError, match="regular file"):
        list_artifacts(tmp_path, 418)


# --- approve / reject / show ---------------------------------------------------------


def _awaiting(
    tmp_path: Path, *, issue: int = 418, artifacts: tuple[str, ...] = ()
) -> JsonStateStore:
    (tmp_path / ".git").mkdir(exist_ok=True)
    store = JsonStateStore(tmp_path)
    worktree = store.worktrees_dir / f"issue-{issue}"
    plan_file = worktree / plan_path(issue)
    plan_file.parent.mkdir(parents=True)
    plan_file.write_text("# Plan\nUse a falling minor third.\n", encoding="utf-8")
    if artifacts:
        directory = worktree / artifacts_dir(issue)
        directory.mkdir(parents=True)
        for name in artifacts:
            (directory / name).write_bytes(b"RIFF")
    task = replace(
        Task.from_issue(Issue(number=issue, title="earcons", labels=("earcon",))),
        status=TaskState.AWAITING_HUMAN_APPROVAL,
        worktree=str(worktree),
        plan_approved=False,
        human_approval_policy="prototype",
    )
    store.save_tasks((task,))
    return store


def test_approve_plan_moves_to_ready_with_approval_recorded(tmp_path: Path) -> None:
    store = _awaiting(tmp_path, artifacts=("sent-a.wav", "sent-b.wav"))

    result = approve_plan(store, 418, note="Ship sent-b", artifacts=("sent-b.wav",), now=NOW)

    assert result.status is TaskState.READY
    loaded = store.load_tasks()[0]
    assert loaded.status is TaskState.READY
    assert loaded.plan_approved is True
    assert loaded.human_plan_approved is True
    assert loaded.human_plan_note == "Ship sent-b"
    assert loaded.approved_artifacts == ("sent-b.wav",)
    audit = (store.path.parent / "audit" / "plan_approvals.jsonl").read_text(encoding="utf-8")
    entry = json.loads(audit.strip().splitlines()[-1])
    assert entry["issue_number"] == 418
    assert entry["decision"] == "approve"
    assert entry["artifacts"] == ["sent-b.wav"]


def test_approve_plan_rejects_unknown_artifact(tmp_path: Path) -> None:
    store = _awaiting(tmp_path, artifacts=("sent-a.wav",))
    with pytest.raises(ApprovalError, match="not found"):
        approve_plan(store, 418, note=None, artifacts=("../../etc/passwd",), now=NOW)
    assert store.load_tasks()[0].status is TaskState.AWAITING_HUMAN_APPROVAL


def test_approve_plan_requires_awaiting_state(tmp_path: Path) -> None:
    store = _awaiting(tmp_path)
    task = store.load_tasks()[0]
    store.save_tasks((replace(task, status=TaskState.NEEDS_HUMAN),))
    with pytest.raises(ApprovalError, match="AWAITING_HUMAN_APPROVAL"):
        approve_plan(store, 418, note=None, artifacts=(), now=NOW)


def test_approve_plan_unknown_issue(tmp_path: Path) -> None:
    store = _awaiting(tmp_path)
    with pytest.raises(ApprovalError, match="not in scheduler state"):
        approve_plan(store, 999, note=None, artifacts=(), now=NOW)


def test_approve_plan_redacts_secrets_in_note(tmp_path: Path) -> None:
    store = _awaiting(tmp_path)
    secret = "ghp_" + "secret1234567890abcdef"
    approve_plan(store, 418, note=f"ok token={secret}", artifacts=(), now=NOW)
    loaded = store.load_tasks()[0]
    assert loaded.human_plan_note is not None
    assert secret not in loaded.human_plan_note
    audit = (store.path.parent / "audit" / "plan_approvals.jsonl").read_text(encoding="utf-8")
    assert secret not in audit


def test_reject_plan_returns_to_ready_for_replanning(tmp_path: Path) -> None:
    store = _awaiting(tmp_path, artifacts=("sent-a.wav",))

    result = reject_plan(store, 418, note="failed-* too similar to sent", now=NOW)

    assert result.status is TaskState.READY
    loaded = store.load_tasks()[0]
    assert loaded.plan_approved is False
    assert loaded.human_plan_approved is False
    assert loaded.human_plan_note == "failed-* too similar to sent"
    assert loaded.approved_artifacts == ()
    # human rejections do not consume the agent plan-revision budget
    assert loaded.plan_revisions == 0


def test_reject_plan_requires_note(tmp_path: Path) -> None:
    store = _awaiting(tmp_path)
    with pytest.raises(ApprovalError, match="note"):
        reject_plan(store, 418, note="   ", now=NOW)


def test_show_plan_returns_plan_and_artifacts(tmp_path: Path) -> None:
    store = _awaiting(tmp_path, artifacts=("mention-c.wav", "mention-a.wav"))

    view = show_plan(store, 418)

    assert view.status is TaskState.AWAITING_HUMAN_APPROVAL
    assert view.plan_text is not None and "falling minor third" in view.plan_text
    assert view.artifacts == ("mention-a.wav", "mention-c.wav")
    assert view.artifacts_dir == Path(store.load_tasks()[0].worktree or "") / artifacts_dir(418)


def test_show_plan_rejects_symlinked_plan(tmp_path: Path) -> None:
    store = _awaiting(tmp_path)
    worktree = Path(store.load_tasks()[0].worktree or "")
    plan_file = worktree / plan_path(418)
    plan_file.unlink()
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    plan_file.symlink_to(outside)
    with pytest.raises(ApprovalError, match="symlink"):
        show_plan(store, 418)


# --- CLI -----------------------------------------------------------------------------


def test_cli_show_approve_and_reject(tmp_path: Path) -> None:
    store = _awaiting(tmp_path, artifacts=("sent-a.wav", "sent-b.wav"))

    shown = runner.invoke(app, ["--repository", str(tmp_path), "show-plan", "418"])
    assert shown.exit_code == 0, shown.output
    assert "falling minor third" in shown.output
    assert "sent-a.wav" in shown.output
    assert str(artifacts_dir(418)) in shown.output

    rejected = runner.invoke(
        app, ["--repository", str(tmp_path), "reject-plan", "418", "--note", "too long"]
    )
    assert rejected.exit_code == 0, rejected.output
    assert store.load_tasks()[0].status is TaskState.READY

    task = store.load_tasks()[0]
    store.save_tasks((replace(task, status=TaskState.AWAITING_HUMAN_APPROVAL),))
    approved = runner.invoke(
        app,
        [
            "--repository", str(tmp_path), "approve-plan", "418",
            "--note", "good", "--artifact", "sent-b.wav",
        ],
    )
    assert approved.exit_code == 0, approved.output
    loaded = store.load_tasks()[0]
    assert loaded.status is TaskState.READY
    assert loaded.approved_artifacts == ("sent-b.wav",)


def test_cli_approve_plan_error_exits_nonzero(tmp_path: Path) -> None:
    _awaiting(tmp_path)
    result = runner.invoke(
        app, ["--repository", str(tmp_path), "approve-plan", "418", "--artifact", "nope.wav"]
    )
    assert result.exit_code == 1


# --- prompts -------------------------------------------------------------------------


def _task(**changes: object) -> Task:
    return replace(Task.from_issue(Issue(number=418, title="earcons")), **changes)  # type: ignore[arg-type]


def test_plan_prompt_prototype_asks_for_artifacts() -> None:
    prompt = build_plan_prompt(_task(human_approval_policy="prototype"))
    assert ".ai/plans/418/artifacts/" in prompt
    assert "A human will read and approve this plan" in prompt


def test_plan_prompt_plan_policy_does_not_ask_for_artifacts() -> None:
    prompt = build_plan_prompt(_task(human_approval_policy="plan"))
    assert "artifacts/" not in prompt
    assert "A human will read and approve this plan" in prompt


def test_plan_prompt_without_policy_has_no_human_approval_text() -> None:
    prompt = build_plan_prompt(_task(human_plan_note="stale note"))
    assert "A human will read and approve this plan" not in prompt
    assert "artifacts/" not in prompt
    assert "stale note" not in prompt


def test_plan_prompt_includes_human_rejection_feedback() -> None:
    prompt = build_plan_prompt(
        _task(human_approval_policy="plan", human_plan_note="announce only the count")
    )
    assert "announce only the count" in prompt


def test_worker_prompt_points_at_approved_plan() -> None:
    prompt = build_worker_prompt(_task(plan_approved=True))
    assert ".ai/plans/418.md" in prompt


def test_worker_prompt_without_plan_does_not_mention_plan_file() -> None:
    assert ".ai/plans/418.md" not in build_worker_prompt(_task())


def test_worker_prompt_includes_human_approval_note_and_artifacts() -> None:
    prompt = build_worker_prompt(
        _task(
            plan_approved=True,
            human_plan_approved=True,
            human_plan_note="use sent-b",
            approved_artifacts=("sent-b.wav", "failed-a.wav"),
        )
    )
    assert "use sent-b" in prompt
    assert ".ai/plans/418/artifacts/sent-b.wav" in prompt
    assert ".ai/plans/418/artifacts/failed-a.wav" in prompt


def test_show_plan_rejects_unexpected_worktree_path(tmp_path: Path) -> None:
    store = _awaiting(tmp_path)
    task = store.load_tasks()[0]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    store.save_tasks((replace(task, worktree=str(elsewhere)),))
    with pytest.raises(ApprovalError, match="worktree"):
        show_plan(store, 418)


def test_show_plan_rejects_symlinked_worktree(tmp_path: Path) -> None:
    store = _awaiting(tmp_path)
    worktree = store.worktrees_dir / "issue-418"
    real = tmp_path / "real-worktree"
    worktree.rename(real)
    worktree.symlink_to(real, target_is_directory=True)
    with pytest.raises(ApprovalError, match="symlink"):
        show_plan(store, 418)
