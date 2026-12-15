"""Integration tests for the per-label human plan approval gate (#578)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from subsched.config import HumanApprovalConfig, WorkflowConfig, WorkflowStagesConfig
from subsched.human_approval import approve_plan, artifacts_dir, reject_plan
from subsched.models import (
    AgentResult,
    AgentResultKind,
    Capacity,
    CapacityState,
    Issue,
    Task,
    TaskState,
)
from subsched.plan_review import plan_path
from subsched.router import AgentConfig, Router
from subsched.scheduler import Scheduler, ScriptedWorker
from subsched.storage import JsonStateStore

NOW = datetime(2026, 12, 15, 22, tzinfo=UTC)
APPROVE = AgentResult(AgentResultKind.PASS, output='{"verdict": "APPROVE", "summary": "ok"}')
PASS = AgentResult(AgentResultKind.PASS)
POLICIES = HumanApprovalConfig(labels=(("a11y-interface", "plan"), ("earcon", "prototype")))


def available(agent: str, now: datetime) -> Capacity:
    return Capacity(
        agent=agent,
        state=CapacityState.AVAILABLE,
        used_percentage=10,
        reset_at=now + timedelta(hours=5),
        observed_at=now,
        source="provider",
        confidence="high",
    )


class PlanWritingWorker:
    """ScriptedWorker that also writes the plan (and optionally artifacts) a real
    PLANNING-stage agent would produce, and records the stage of each dispatch."""

    def __init__(
        self,
        scripts: dict[tuple[int, str], tuple[AgentResult, ...]],
        *,
        artifacts: tuple[str, ...] = (),
    ) -> None:
        self._inner = ScriptedWorker(scripts)
        self._artifacts = artifacts
        self.stages: list[TaskState] = []
        self.seen: list[Task] = []

    def run(self, task: Task, agent: str) -> AgentResult:
        self.stages.append(task.status)
        self.seen.append(task)
        result = self._inner.run(task, agent)
        if task.status is TaskState.PLANNING and result.kind is AgentResultKind.PASS:
            assert task.worktree is not None
            plan_file = Path(task.worktree) / plan_path(task.issue_number)
            plan_file.parent.mkdir(parents=True, exist_ok=True)
            plan_file.write_text("# Plan\n", encoding="utf-8")
            if self._artifacts:
                directory = Path(task.worktree) / artifacts_dir(task.issue_number)
                directory.mkdir(parents=True, exist_ok=True)
                for name in self._artifacts:
                    (directory / name).write_bytes(b"RIFF")
        return result


def _scheduler(tmp_path: Path, worker: PlanWritingWorker, workflow: WorkflowConfig) -> Scheduler:
    return Scheduler(
        store=JsonStateStore(tmp_path),
        router=Router((AgentConfig("claude", 100),)),
        worker=worker,
        worktree_root=tmp_path / ".ai" / "worktrees",
        workflow=workflow,
    )


def test_ungated_issue_in_standard_mode_runs_straight_through(tmp_path: Path) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS,)})
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="library", labels=("python",)),))

    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    assert scheduler.tasks[0].status is TaskState.COMPLETE
    assert worker.stages == [TaskState.IN_PROGRESS]


def test_gated_issue_in_standard_mode_stops_for_human_after_agent_review(
    tmp_path: Path,
) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS, APPROVE, PASS)})
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="announce", labels=("a11y-interface",)),))

    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    task = scheduler.tasks[0]
    assert task.status is TaskState.AWAITING_HUMAN_APPROVAL
    assert task.human_approval_policy == "plan"
    assert task.plan_approved is False
    assert worker.stages == [TaskState.PLANNING, TaskState.PLAN_REVIEW]
    # The persisted state agrees: a restart must not auto-advance the task.
    reloaded = JsonStateStore(tmp_path).load_tasks()[0]
    assert reloaded.status is TaskState.AWAITING_HUMAN_APPROVAL


def test_gated_issue_without_agent_review_still_waits_for_human(tmp_path: Path) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS, PASS)})
    workflow = WorkflowConfig(
        stages=WorkflowStagesConfig(plan_review=False), human_approval=POLICIES
    )
    scheduler = _scheduler(tmp_path, worker, workflow)
    scheduler.discover((Issue(number=1, title="announce", labels=("a11y-interface",)),))

    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    assert scheduler.tasks[0].status is TaskState.AWAITING_HUMAN_APPROVAL
    assert worker.stages == [TaskState.PLANNING]


def test_gated_issue_in_multi_stage_mode_with_planning_disabled_still_plans(
    tmp_path: Path,
) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS, APPROVE)})
    workflow = WorkflowConfig(
        mode="multi-stage",
        stages=WorkflowStagesConfig(planning=False),
        human_approval=POLICIES,
    )
    scheduler = _scheduler(tmp_path, worker, workflow)
    scheduler.discover((Issue(number=1, title="announce", labels=("a11y-interface",)),))

    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    assert scheduler.tasks[0].status is TaskState.AWAITING_HUMAN_APPROVAL


def test_human_approval_then_implementation_without_replanning(tmp_path: Path) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS, APPROVE, PASS)})
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="announce", labels=("a11y-interface",)),))
    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    approve_plan(scheduler.store, 1, note="count only", artifacts=(), now=NOW)

    resumed = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    resumed.run_until_waiting((available("claude", NOW),), now=NOW)

    task = resumed.tasks[0]
    assert task.status is TaskState.COMPLETE
    assert worker.stages == [TaskState.PLANNING, TaskState.PLAN_REVIEW, TaskState.IN_PROGRESS]
    implementation = worker.seen[-1]
    assert implementation.human_plan_approved is True
    assert implementation.human_plan_note == "count only"


def test_human_rejection_replans_with_feedback(tmp_path: Path) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS, APPROVE, PASS, APPROVE)})
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="announce", labels=("a11y-interface",)),))
    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    reject_plan(scheduler.store, 1, note="too verbose", now=NOW)

    resumed = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    resumed.run_until_waiting((available("claude", NOW),), now=NOW)

    assert resumed.tasks[0].status is TaskState.AWAITING_HUMAN_APPROVAL
    assert worker.stages == [TaskState.PLANNING, TaskState.PLAN_REVIEW] * 2
    assert worker.seen[2].human_plan_note == "too verbose"


def test_prototype_without_artifacts_escalates_to_needs_human(tmp_path: Path) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS, APPROVE)})
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="earcons", labels=("earcon",)),))

    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    task = scheduler.tasks[0]
    assert task.status is TaskState.NEEDS_HUMAN
    assert task.needs_human_reason is not None
    assert "artifact" in task.needs_human_reason


def test_prototype_with_artifacts_waits_for_human(tmp_path: Path) -> None:
    worker = PlanWritingWorker(
        {(1, "claude"): (PASS, APPROVE)}, artifacts=("sent-a.wav", "sent-b.wav")
    )
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="earcons", labels=("earcon", "a11y-interface")),))

    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)

    task = scheduler.tasks[0]
    assert task.status is TaskState.AWAITING_HUMAN_APPROVAL
    assert task.human_approval_policy == "prototype"
    assert worker.seen[0].human_approval_policy == "prototype"


def test_agent_approved_plan_is_not_enough_when_gate_label_added_later(
    tmp_path: Path,
) -> None:
    """Fail closed: a task whose plan an agent approved before a gated label was added
    must still be stopped for a human before implementation."""
    worker = PlanWritingWorker({(1, "claude"): (PASS, APPROVE)})
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="announce", labels=("a11y-interface",)),))
    store = scheduler.store
    from dataclasses import replace

    task = store.load_tasks()[0]
    store.save_tasks((replace(task, plan_approved=True),))

    resumed = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    resumed.run_until_waiting((available("claude", NOW),), now=NOW)

    assert resumed.tasks[0].status is TaskState.AWAITING_HUMAN_APPROVAL
    assert worker.stages == [TaskState.PLANNING, TaskState.PLAN_REVIEW]


def test_awaiting_task_with_newly_excluded_label_moves_to_needs_human(tmp_path: Path) -> None:
    worker = PlanWritingWorker({(1, "claude"): (PASS, APPROVE)})
    scheduler = _scheduler(tmp_path, worker, WorkflowConfig(human_approval=POLICIES))
    scheduler.discover((Issue(number=1, title="announce", labels=("a11y-interface",)),))
    scheduler.run_until_waiting((available("claude", NOW),), now=NOW)
    assert scheduler.tasks[0].status is TaskState.AWAITING_HUMAN_APPROVAL

    scheduler.discover(
        (Issue(number=1, title="announce", labels=("a11y-interface", "blocked")),),
        exclude_labels=frozenset({"blocked"}),
    )

    assert scheduler.tasks[0].status is TaskState.NEEDS_HUMAN
