"""Evidence-based task-check diagnoses and bounded, auditable remediation proposals."""

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import ValidationError
from rigging.task_errors import CONTEXT_LENGTH_EXCEEDED_ERROR
from rolloutengine.models import CLEANUP_ERRORS_DIAGNOSTIC, TaskRolloutSpec
from shellbox.machine import CommandSemantics
from skyrl_gym.rollout_specs import is_shell_harness, shell_harness
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import AnswerType, TaskSpec
from taskcompendium.pipeline.models import NormalizationChange
from taskcompendium.runtime.shell import resolve_shell_tool

from skyrl_train.rollouts.training_record import TrainingRollout


class DiagnosisCode(StrEnum):
    MISSING_WORKSPACE_ACTION = "missing_workspace_action"
    INVALID_TASK_SPEC = "invalid_task_spec"
    RUNTIME_BINDING_ERROR = "runtime_binding_error"
    MACHINE_SETUP_ERROR = "machine_setup_error"
    AGENT_EXECUTION_ERROR = "agent_execution_error"
    MODEL_TRANSPORT_ERROR = "model_transport_error"
    GRADER_ERROR = "grader_error"
    CLEANUP_ERROR = "cleanup_error"
    MODEL_BUDGET_EXHAUSTED = "model_budget_exhausted"
    MODEL_OUTPUT_ERROR = "model_output_error"
    INPUT_BUDGET_EXCEEDED = "input_budget_exceeded"
    UNRESOLVED_NON_PASS = "unresolved_non_pass"
    UNGRADED = "ungraded"
    PIPELINE_ERROR = "pipeline_error"


@dataclass(frozen=True)
class Diagnosis:
    code: DiagnosisCode
    stage: str
    attribution: str
    explanation: str
    evidence: dict[str, Any] = field(default_factory=dict)


class RemediationStatus(StrEnum):
    NOT_ATTEMPTED = "not_attempted"
    BLOCKED = "blocked"
    NOT_FIXED = "not_fixed"
    INCONCLUSIVE = "inconclusive"
    VERIFIED_FOR_PROBE = "verified_for_probe"


@dataclass(frozen=True)
class RemediationProposal:
    rule: str
    parent_digest: str
    candidate_digest: str
    task: TaskSpec
    changes: tuple[NormalizationChange, ...]


@dataclass(frozen=True)
class RemediationAssessment:
    status: RemediationStatus
    contract_issue_resolved: bool
    grader_accepted: bool
    action_observed: bool
    cleanup_confirmed: bool
    explanation: str
    qualification: str = "not_admitted"
    grader_controls: str = "not_run"


def task_digest(task: TaskSpec) -> str:
    return canonical_sha256(task.model_dump(mode="json"))


def contract_diagnoses(spec: TaskRolloutSpec) -> tuple[Diagnosis, ...]:
    """Identify missing actions only for the actual configured built-in shell harness."""
    task = spec.task
    if not is_shell_harness(spec.harness) or task.answer_type != AnswerType.WORKSPACE_STATE:
        return ()
    # Other agents supply their own tools. Declared function/provider interfaces need their
    # own capability analysis; absence of a shell alone is not evidence they cannot edit.
    if task.final_tools or task.interaction_tools or task.tool_bindings or task.environment_requirements.tool_providers:
        return ()
    if resolve_shell_tool(task, shell_harness(spec.harness).shell_tool) is not None:
        return ()
    return (
        Diagnosis(
            DiagnosisCode.MISSING_WORKSPACE_ACTION,
            "execution_contract",
            "task_or_runner_contract",
            "The resolved shell harness advertises no actions for a workspace-state task. "
            "The source, conversion, or intended agent binding must be reviewed; this does not prove a bad image.",
            {
                "harness": spec.harness,
                "answer_type": str(task.answer_type),
                "capabilities": list(task.environment_requirements.capabilities),
                "interactive_tools": 0,
                "provider_requirements": 0,
                "task_digest": task_digest(task),
            },
        ),
    )


def exception_diagnosis(stage: str, error: Exception) -> Diagnosis:
    """Classify observable boundary failures without guessing from arbitrary log text."""
    if isinstance(error, ValidationError):
        code = DiagnosisCode.INVALID_TASK_SPEC if error.title == "TaskSpec" else DiagnosisCode.RUNTIME_BINDING_ERROR
        return Diagnosis(
            code,
            stage,
            "task" if error.title == "TaskSpec" else "task_or_runner_contract",
            "Structured input validation rejected the task or runtime binding.",
            {
                "exception_type": type(error).__name__,
                "validation_model": error.title,
                "errors": [
                    {"type": item["type"], "location": list(item["loc"])}
                    for item in error.errors(include_input=False, include_url=False)
                ],
            },
        )
    code = {
        "configuration": DiagnosisCode.RUNTIME_BINDING_ERROR,
        "load": DiagnosisCode.RUNTIME_BINDING_ERROR,
        "preflight": DiagnosisCode.RUNTIME_BINDING_ERROR,
        "cleanup": DiagnosisCode.CLEANUP_ERROR,
    }.get(stage, DiagnosisCode.PIPELINE_ERROR)
    return Diagnosis(
        code,
        stage,
        "unresolved",
        "The probe could not complete this stage; no model score is inferred.",
        {"exception_type": type(error).__name__},
    )


def diagnose(spec: TaskRolloutSpec, result: TrainingRollout) -> tuple[Diagnosis, ...]:
    """Separate execution-contract failures, native failures, and unresolved model non-passes."""
    issues = list(contract_diagnoses(spec))
    if result.grade.diagnostics.get(CLEANUP_ERRORS_DIAGNOSTIC):
        issues.append(
            Diagnosis(
                DiagnosisCode.CLEANUP_ERROR,
                "cleanup",
                "infrastructure_or_runner",
                "The native attempt reported unconfirmed cleanup.",
            )
        )
    if result.failure is not None:
        operation = result.failure.operation or "unknown"
        code = {
            "start": DiagnosisCode.MACHINE_SETUP_ERROR,
            "prepare": DiagnosisCode.AGENT_EXECUTION_ERROR,
            "model": DiagnosisCode.MODEL_TRANSPORT_ERROR,
            "advance": DiagnosisCode.AGENT_EXECUTION_ERROR,
            "grade": DiagnosisCode.GRADER_ERROR,
            "close": DiagnosisCode.CLEANUP_ERROR,
        }.get(operation)
        if result.failure.exception_type == CONTEXT_LENGTH_EXCEEDED_ERROR:
            code = DiagnosisCode.MODEL_BUDGET_EXHAUSTED
        if code is None:
            code = (
                DiagnosisCode.GRADER_ERROR
                if result.grade.failure is not None
                or result.grade.status in {Outcome.INFRA_ERROR, Outcome.INVALID_TASK}
                else DiagnosisCode.PIPELINE_ERROR
            )
        issues.append(
            Diagnosis(
                code,
                operation,
                "unresolved",
                "The native worker preserved an execution failure.",
                result.failure.model_dump(mode="json"),
            )
        )
        return tuple(issues)
    if result.grade.status in {Outcome.INFRA_ERROR, Outcome.INVALID_TASK} or result.grade.failure is not None:
        issues.append(
            Diagnosis(
                DiagnosisCode.GRADER_ERROR,
                "grade",
                "grader_or_runtime",
                "The grader did not produce a healthy task verdict.",
                {"status": str(result.grade.status), "failure": result.grade.failure},
            )
        )
        return tuple(issues)
    if result.grade.status == Outcome.SUBMISSION_FAILURE:
        issues.append(
            Diagnosis(
                DiagnosisCode.MODEL_OUTPUT_ERROR,
                "submission",
                "model_or_submission_contract",
                "The native submission validator rejected the candidate; this is not a proven task defect.",
            )
        )
    if result.stop_reason in {"length", "max_turns", "budget_reached"}:
        issues.append(
            Diagnosis(
                DiagnosisCode.MODEL_BUDGET_EXHAUSTED,
                "model",
                "policy_or_runtime_budget",
                "The configured generation budget stopped the attempt; this alone is not a task defect.",
                {"stop_reason": result.stop_reason},
            )
        )
    if result.grade.status == Outcome.UNAVAILABLE:
        issues.append(Diagnosis(DiagnosisCode.UNGRADED, "grade", "unresolved", "No task verdict is available."))
    elif not issues and not grader_accepted(result):
        issues.append(
            Diagnosis(
                DiagnosisCode.UNRESOLVED_NON_PASS,
                "assessment",
                "unresolved",
                "The model did not receive a full positive verdict. A non-solve and a weak/broken grader "
                "cannot be distinguished from the reward alone.",
                {"reported_reward": result.grade.reward},
            )
        )
    return tuple(issues)


def grader_accepted(result: TrainingRollout) -> bool:
    return (
        result.failure is None
        and result.grade.failure is None
        and result.grade.status == Outcome.GRADED
        and result.grade.passed is not False
        and result.grade.reward is not None
        and result.grade.score_max > result.grade.score_min
        and result.grade.reward >= result.grade.score_max
    )


def propose_remediation(spec: TaskRolloutSpec) -> RemediationProposal | None:
    """Propose one shell declaration repair, never a change to grading, images, or limits."""
    if not contract_diagnoses(spec) or spec.task_machine is None:
        return None
    task = spec.task
    if (
        task.environment_requirements.command_semantics != CommandSemantics.LINUX_PROCESS
        or task.environment_requirements.capabilities
        or task.tool_bindings
    ):
        return None
    payload = task.model_dump(mode="json")
    previous = payload["environment_requirements"]["capabilities"]
    replacement = [*previous, "shell"]
    payload["environment_requirements"]["capabilities"] = replacement
    candidate = TaskSpec.model_validate(payload)
    return RemediationProposal(
        "declare-shell-action-v1",
        task_digest(task),
        task_digest(candidate),
        candidate,
        (
            NormalizationChange(
                field="environment_requirements.capabilities",
                reason="Diagnostic hypothesis: the selected shell harness needs an explicit shell declaration.",
                original=json.dumps(previous),
                replacement=json.dumps(replacement),
            ),
        ),
    )


def executed_actions(spec: TaskRolloutSpec, result: TrainingRollout) -> int:
    """Count successful native shell observations, not model requests or fabricated tool text."""
    if not is_shell_harness(spec.harness):
        return 0
    tool = resolve_shell_tool(spec.task, shell_harness(spec.harness).shell_tool)
    if tool is None:
        return 0
    count = 0
    for conversation in result.conversations:
        for step in conversation.steps:
            call_ids = {
                call["id"]
                for call in step.turn.message.get("tool_calls", [])
                if call["function"]["name"] == tool.definition.name
            }
            for message in step.transition.observations:
                if message.get("role") != "tool" or message.get("tool_call_id") not in call_ids:
                    continue
                observation = json.loads(message["content"])
                if observation.get("exit_code") == 0:
                    count += 1
    return count


def assess_remediation(
    original: TaskRolloutSpec,
    spec: TaskRolloutSpec,
    result: TrainingRollout | None,
    *,
    cleanup_confirmed: bool,
    blocked: bool = False,
) -> RemediationAssessment:
    """Require a resolved interface, actual action, positive grader evidence, and confirmed cleanup."""
    expected = propose_remediation(original)
    same_runtime = original.model_dump(exclude={"task", "judge_connection"}) == spec.model_dump(
        exclude={"task", "judge_connection"}
    )
    if same_runtime and task_digest(spec.task) == task_digest(original.task):
        return RemediationAssessment(
            RemediationStatus.NOT_FIXED,
            False,
            False,
            False,
            cleanup_confirmed,
            "The candidate left the original task contract unchanged.",
        )
    if expected is None or task_digest(spec.task) != expected.candidate_digest or not same_runtime:
        return RemediationAssessment(
            RemediationStatus.BLOCKED,
            False,
            False,
            False,
            cleanup_confirmed,
            "The candidate is not the recorded task-only repair under the unchanged runtime; comparison is invalid.",
        )
    if result is not None and result.task_id != spec.task.id:
        return RemediationAssessment(
            RemediationStatus.BLOCKED, False, False, False, cleanup_confirmed, "The result belongs to a different task."
        )
    resolved = not contract_diagnoses(spec)
    accepted = result is not None and grader_accepted(result)
    action = result is not None and executed_actions(spec, result) > 0
    if (
        blocked
        or result is None
        or not cleanup_confirmed
        or result.failure is not None
        or result.grade.status in {Outcome.INFRA_ERROR, Outcome.INVALID_TASK}
        or result.grade.failure is not None
        or result.grade.diagnostics.get(CLEANUP_ERRORS_DIAGNOSTIC)
    ):
        return RemediationAssessment(
            RemediationStatus.BLOCKED,
            resolved,
            accepted,
            action,
            cleanup_confirmed,
            "Candidate execution or cleanup could not be verified; no repair success is claimed.",
        )
    if not resolved:
        return RemediationAssessment(
            RemediationStatus.NOT_FIXED,
            False,
            accepted,
            action,
            cleanup_confirmed,
            "The original missing-action contract issue remains present.",
        )
    if accepted and action:
        return RemediationAssessment(
            RemediationStatus.VERIFIED_FOR_PROBE,
            True,
            True,
            True,
            True,
            "The unchanged grader accepted a candidate after actual tool execution and cleanup. "
            "This supports the diagnosis for this probe, not source qualification.",
        )
    return RemediationAssessment(
        RemediationStatus.INCONCLUSIVE,
        resolved,
        accepted,
        action,
        cleanup_confirmed,
        "The interface gap is resolved, but a passing action-bearing rerun was not demonstrated.",
    )
