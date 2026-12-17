# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage a structured-verdict repair after replaying two private file controls."""

import argparse
import asyncio
import hashlib
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from pydantic import Base64Bytes, BaseModel, ConfigDict
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Command, MachineSpec

from taskcompendium.grading_result import INFRASTRUCTURE_OUTCOMES, GradeResult, Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import ConversationTrace, FileReward, GraderMachine, GradingAttempt, ScriptGrader, TaskSpec
from taskcompendium.pipeline.controls import FILE_SUBMISSION_MESSAGE, control_machine_spec
from taskcompendium.pipeline.dropped_verifier_verdict import (
    NUMERIC_REWARD,
    STRUCTURED_VERDICT,
    RewardFileObservation,
    detect_dropped_verifier_verdict,
    has_numeric_only_verifier_reward,
    with_structured_reward,
)
from taskcompendium.pipeline.repair_records import RepairReceipt, RepairStatus
from taskcompendium.runtime.grading import Verifier, grade_in_sandbox

_DEFAULT_MEMORY_MB = 2048


@dataclass(frozen=True)
class VerdictRepairResult:
    receipt: RepairReceipt
    task: TaskSpec | None = None


async def _observe_reward_files(
    task: TaskSpec, attempt: GradingAttempt, machines: ShellboxContext, request: MachineSpec, input_sha256: str
) -> tuple[GradeResult, RewardFileObservation | None]:
    observation = None

    async def capture(verifier: Verifier) -> GradeResult:
        nonlocal observation
        async with AsyncExitStack() as lifetime:
            async with asyncio.timeout_at(verifier.startup_deadline):
                machine = await lifetime.enter_async_context(machines.allocate_machine(verifier.request))
            result = await verifier.grade(machine)
            if result.status != Outcome.GRADED or result.diagnostics.get("exit_code") != 0:
                return result
            files = []
            for path in (NUMERIC_REWARD.path, STRUCTURED_VERDICT.path):
                read = await machine.run(
                    Command(("sh", "-c", 'cat "$1"', "reward-observation", path), timeout=10, output_limit_bytes=65536)
                )
                if read.exit_code != 0 or read.stdout_truncated:
                    return result
                files.append(read.stdout)
            numeric, verdict = files
            observation = RewardFileObservation(input_sha256, 0, numeric, verdict)
            return result

    result = await grade_in_sandbox(task, attempt, machines, request, verify=capture)
    return result, observation


async def run_dropped_verifier_verdict_repair(
    task: TaskSpec,
    *,
    correct: GradingAttempt,
    incorrect: GradingAttempt,
    machines: ShellboxContext,
    memory_mb: int = _DEFAULT_MEMORY_MB,
) -> VerdictRepairResult | None:
    """Return a task only when both controls retain their scores and recover verdict detail.

    The caller owns the deployment and any batch scheduling. No finding is emitted
    when no scored replay establishes that this task dropped a verdict.
    """
    grader = task.grader
    if (
        not has_numeric_only_verifier_reward(task)
        or not isinstance(grader, ScriptGrader)
        or not isinstance(grader.placement, GraderMachine)
        or grader.placement.artifacts
        or grader.judge is not None
    ):
        return None
    assert isinstance(grader.reward, FileReward)
    request = control_machine_spec(grader.placement.environment, memory_mb)
    digest = canonical_sha256(task.model_dump(mode="json"))
    # Preserve the numeric reader as first choice. Declaring both paths instructs
    # the runtime to clear both after setup; only exit-zero runs qualify as evidence.
    pair = grader.reward.model_copy(update={"files": (NUMERIC_REWARD, STRUCTURED_VERDICT)})
    observed_task = task.model_copy(update={"grader": grader.model_copy(update={"reward": pair})})

    controls = ((correct, 1.0), (incorrect, 0.0))
    baseline = [
        await _observe_reward_files(observed_task, attempt, machines, request, digest) for attempt, _ in controls
    ]
    findings = [detect_dropped_verifier_verdict(task, evidence) if evidence else None for _, evidence in baseline]
    finding = next((item for item in findings if item is not None), None)
    if finding is None:
        return None

    verified_task = None
    evidence: dict[str, object] = {
        "baseline": [
            {
                "status": grade.status,
                "reward": grade.reward,
                "verdict_sha256": hashlib.sha256(obs.structured_verdict).hexdigest() if obs else None,
            }
            for grade, obs in baseline
        ],
    }
    baseline_grades = [grade for grade, _ in baseline]
    if any(grade.status in INFRASTRUCTURE_OUTCOMES for grade in baseline_grades):
        status, reason = RepairStatus.INFRASTRUCTURE_ERROR, "baseline_replay_unavailable"
    elif any(item is None for item in findings) or any(
        (grade.status, grade.reward) != (Outcome.GRADED, expected)
        for grade, (_, expected) in zip(baseline_grades, controls, strict=True)
    ):
        status, reason = RepairStatus.CONTROLS_FAILED, "baseline_controls_failed"
    else:
        candidate = with_structured_reward(task, finding)
        repaired = [await grade_in_sandbox(candidate, attempt, machines, request) for attempt, _ in controls]
        evidence["repaired"] = [
            {"status": grade.status, "reward": grade.reward, "has_detail": bool(grade.detail)} for grade in repaired
        ]
        if any(grade.status in INFRASTRUCTURE_OUTCOMES for grade in repaired):
            status, reason = RepairStatus.INFRASTRUCTURE_ERROR, "repaired_replay_unavailable"
        elif any(
            (after.status, after.reward, after.passed) != (before.status, before.reward, before.passed)
            or not after.detail
            for before, after in zip(baseline_grades, repaired, strict=True)
        ):
            status, reason = RepairStatus.CONTROLS_FAILED, "score_or_detail_changed"
        else:
            status, reason = RepairStatus.VERIFIED, "scores_preserved_and_detail_recovered"
            verified_task = candidate
    receipt = RepairReceipt(
        finding=finding,
        status=status,
        reason=reason,
        output_sha256=canonical_sha256(verified_task.model_dump(mode="json")) if verified_task else None,
        evidence_sha256=canonical_sha256(evidence),
    )
    return VerdictRepairResult(receipt, verified_task)


class FileControls(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correct_files: dict[str, Base64Bytes]
    incorrect_files: dict[str, Base64Bytes]


async def _run_cli(args: argparse.Namespace) -> None:
    task = TaskSpec.model_validate_json(args.task.read_bytes())
    if canonical_sha256(task.model_dump(mode="json")) != args.input_sha256:
        raise ValueError("Task does not match its expected digest")
    controls = FileControls.model_validate_json(args.controls.read_bytes())
    trace = ConversationTrace(events=(*task.context.events, FILE_SUBMISSION_MESSAGE))
    deployment = ShellboxConfig.model_validate_json(args.deployment.read_bytes())
    async with asyncio.timeout(args.timeout), deployment.context() as machines:
        result = await run_dropped_verifier_verdict_repair(
            task,
            correct=GradingAttempt(trace, controls.correct_files),
            incorrect=GradingAttempt(trace, controls.incorrect_files),
            machines=machines,
            memory_mb=args.memory_mb,
        )
    if result is None:
        print("No dropped verifier verdict confirmed")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "receipt.json").write_text(result.receipt.model_dump_json(indent=2) + "\n")
    if result.task is not None:
        (args.output / "task.json").write_text(result.task.model_dump_json() + "\n")
    print(result.receipt.status.value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True, help="Canonical TaskSpec JSON.")
    parser.add_argument("--input-sha256", required=True, help="Canonical TaskSpec digest.")
    parser.add_argument("--controls", type=Path, required=True, help="Private JSON with base64 file controls.")
    parser.add_argument("--deployment", type=Path, required=True, help="Shellbox deployment JSON.")
    parser.add_argument("--output", type=Path, required=True, help="New local staging directory.")
    parser.add_argument("--memory-mb", type=int, default=_DEFAULT_MEMORY_MB)
    parser.add_argument("--timeout", type=int, default=600, help="Total replay budget in seconds.")
    args = parser.parse_args()
    if args.memory_mb < 1 or args.timeout < 1:
        parser.error("Resource bounds must be positive")
    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
