"""Task qualification findings remain separate from rewards and repair hypotheses."""

import json
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from cloud.iris.check_tasks import candidate_row
from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from rigging.task_errors import ErrorIdentity
from rolloutengine.harness.shell import task_prompt
from rolloutengine.models import CLEANUP_ERRORS_DIAGNOSTIC, ConversationRecord, ModelTurn, RolloutStep, Transition
from shellbox.machine import CommandSemantics
from skyrl_gym.rollout_specs import shell_harness
from skyrl_train.config.utils import get_default_config
from skyrl_train.rollouts.task_diagnostics import (
    DiagnosisCode,
    RemediationStatus,
    assess_remediation,
    contract_diagnoses,
    diagnose,
    exception_diagnosis,
    propose_remediation,
)
from skyrl_train.rollouts.training_record import TrainingRollout
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import AgentMachine, AnswerType, EnvironmentRequirements, ScriptGrader, TaskSpec
from taskcompendium.runtime.shell import resolve_shell_tool
from tests.cpu.task_specs import lowered_task, text_task
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def workspace_spec(harness: str = "shellbox"):
    task = text_task().model_copy(
        update={
            "answer_type": AnswerType.WORKSPACE_STATE,
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, docker_image="fixture@sha256:" + "0" * 64
            ),
            "grader": ScriptGrader(argv=("true",), placement=AgentMachine(), answer_path=None),
        }
    )
    return lowered_task(task, harness, backend="daytona")


def observation(reward: float = 0.0, *, successful_action: bool = False) -> TrainingRollout:
    conversations = ()
    if successful_action:
        turn = ModelTurn(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "action-1",
                        "type": "function",
                        "function": {"name": "shell", "arguments": '{"command":"write candidate"}'},
                    }
                ],
            },
            (),
            (),
            None,
            "tool_calls",
            "",
        )
        step = RolloutStep(
            turn,
            Transition(
                True,
                ({"role": "tool", "tool_call_id": "action-1", "content": '{"exit_code":0,"stdout":"","stderr":""}'},),
            ),
            -1,
            (),
        )
        conversations = (ConversationRecord((), (), (), (), None, (step,)),)
    return TrainingRollout(
        "task", (), (), (), (), None, GradeResult(Outcome.GRADED, reward), "stop", conversations=conversations
    )


def test_missing_actions_is_a_shell_contract_diagnosis_not_a_universal_task_defect():
    spec = workspace_spec()
    (issue,) = contract_diagnoses(spec)
    assert issue.code == DiagnosisCode.MISSING_WORKSPACE_ACTION
    assert issue.attribution == "task_or_runner_contract"
    assert contract_diagnoses(workspace_spec("pi")) == ()
    assert propose_remediation(workspace_spec("pi")) is None


def test_candidate_restores_model_visible_actions_without_altering_grading_or_context():
    spec = workspace_spec()
    proposal = propose_remediation(spec)
    assert proposal is not None
    harness = shell_harness(spec.harness)
    original = task_prompt(spec.task, resolve_shell_tool(spec.task, harness.shell_tool), ())
    repaired = task_prompt(proposal.task, resolve_shell_tool(proposal.task, harness.shell_tool), ())
    assert not original.options.get("tools")
    assert repaired.options["tools"][0]["function"]["name"] == "shell"
    harness.check(proposal.task, spec.limits)
    assert proposal.task.grader == spec.task.grader
    assert proposal.task.context == spec.task.context
    assert proposal.task.resources == spec.task.resources
    assert proposal.task.environment_requirements.docker_image == spec.task.environment_requirements.docker_image
    assert spec.task.environment_requirements.capabilities == ()
    assert proposal.parent_digest != proposal.candidate_digest


def test_task_schema_rejection_is_classified_without_exposing_the_invalid_payload():
    payload = text_task().model_dump(mode="json")
    payload["integrity_contract"] = None
    with pytest.raises(ValidationError) as failure:
        TaskSpec.model_validate(payload)
    issue = exception_diagnosis("load", failure.value)
    assert issue.code == DiagnosisCode.INVALID_TASK_SPEC
    assert issue.attribution == "task"
    assert issue.evidence["errors"] == [{"type": "extra_forbidden", "location": ["integrity_contract"]}]


def test_a_reward_zero_without_failure_evidence_is_not_labeled_a_task_defect():
    (issue,) = diagnose(lowered_task(text_task()), observation())
    assert issue.code == DiagnosisCode.UNRESOLVED_NON_PASS
    assert issue.attribution == "unresolved"


@pytest.mark.parametrize(
    "operation,expected",
    [
        ("model", DiagnosisCode.MODEL_TRANSPORT_ERROR),
        ("grade", DiagnosisCode.GRADER_ERROR),
        ("close", DiagnosisCode.CLEANUP_ERROR),
        ("start", DiagnosisCode.MACHINE_SETUP_ERROR),
    ],
)
def test_native_failure_stage_is_preserved_in_the_classification(operation, expected):
    result = replace(observation(), failure=ErrorIdentity(exception_type="ReportedFailure", operation=operation))
    (issue,) = diagnose(lowered_task(text_task()), result)
    assert issue.code == expected
    assert issue.evidence["operation"] == operation
    assert issue.attribution == "unresolved"


@pytest.mark.parametrize(
    "reward,action,expected",
    [
        (1.0, True, RemediationStatus.VERIFIED_FOR_PROBE),
        (1.0, False, RemediationStatus.INCONCLUSIVE),
        (0.0, True, RemediationStatus.INCONCLUSIVE),
    ],
)
def test_repair_verification_needs_actions_grading_and_cleanup(reward, action, expected):
    original = workspace_spec()
    proposal = propose_remediation(original)
    candidate = original.model_copy(update={"task": proposal.task})
    result = observation(reward, successful_action=action)
    assessment = assess_remediation(original, candidate, result, cleanup_confirmed=True)
    assert assessment.status == expected
    assert assessment.qualification == "not_admitted"
    assert assessment.grader_controls == "not_run"
    assert assess_remediation(original, candidate, result, cleanup_confirmed=False).status == RemediationStatus.BLOCKED


def test_grader_failure_without_an_operation_keeps_its_known_grading_classification():
    result = replace(
        observation(),
        grade=GradeResult(Outcome.INFRA_ERROR, None, failure=GradingFailure.EXECUTION),
        failure=ErrorIdentity(exception_type="VerifierRuntimeError"),
    )
    (issue,) = diagnose(lowered_task(text_task()), result)
    assert issue.code == DiagnosisCode.GRADER_ERROR


def test_changed_runtime_or_grader_cannot_be_reported_as_the_original_task_only_fix():
    original = workspace_spec()
    proposal = propose_remediation(original)
    candidate = original.model_copy(update={"task": proposal.task})
    result = observation(1.0, successful_action=True)
    changed_runtime = candidate.model_copy(update={"limits": candidate.limits.model_copy(update={"max_turns": 100})})
    assert (
        assess_remediation(original, changed_runtime, result, cleanup_confirmed=True).status
        == RemediationStatus.BLOCKED
    )
    changed_grader = candidate.model_copy(
        update={"task": candidate.task.model_copy(update={"grader": text_task().grader})}
    )
    assert (
        assess_remediation(original, changed_grader, result, cleanup_confirmed=True).status == RemediationStatus.BLOCKED
    )
    assert assess_remediation(original, original, result, cleanup_confirmed=True).status == RemediationStatus.NOT_FIXED


def test_reported_cleanup_failure_cannot_be_laundered_by_a_later_absence_check():
    spec = workspace_spec()
    proposal = propose_remediation(spec)
    candidate = spec.model_copy(update={"task": proposal.task})
    result = observation(1.0, successful_action=True)
    result = replace(result, grade=replace(result.grade, diagnostics={CLEANUP_ERRORS_DIAGNOSTIC: ["close failed"]}))
    assert assess_remediation(spec, candidate, result, cleanup_confirmed=True).status == RemediationStatus.BLOCKED


def test_candidate_reload_reports_a_budget_block_instead_of_widening_the_limit(tmp_path: Path):
    spec = workspace_spec()
    proposal = propose_remediation(spec)
    config = get_default_config()
    config.trainer.max_prompt_length = 1
    config.environment.task_sessions.task_spec.task_machine_by_dataset = {
        "fixture": spec.task_machine.model_dump(mode="json")
    }
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message.content }} {% endfor %}",
    )
    output = StoragePath(str(tmp_path / "candidate"))
    output.mkdirs()
    row, issue = candidate_row(proposal, tokenizer, config, output)
    assert row is None
    assert issue.code == DiagnosisCode.INPUT_BUDGET_EXCEEDED
    assert config.generator.max_input_length == 1
    stored = pq.read_table(str(output / "candidate.parquet")).to_pylist()[0]
    assert TaskSpec.model_validate_json(stored["task_spec"]).grader == spec.task.grader
    manifest = json.loads((output / "proposal.json").read_text())
    assert manifest["candidate_digest"] == proposal.candidate_digest
    assert manifest["changes"][0]["field"] == "environment_requirements.capabilities"
