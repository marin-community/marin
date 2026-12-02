# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Engine timeout producers and training exports persist task retry identity."""

from dataclasses import replace

import pytest
from finestore.rl.run_records import iter_evaluation_traces
from omegaconf import OmegaConf
from rigging.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition
from rolloutengine.models import GradedRolloutInterrupted, ModelTurn, Rollout, RolloutOperation
from skyrl_train.evaluate import _EvaluationRollouts, _persist_evaluation
from skyrl_train.rollouts.task_projections import WholeTaskProjection
<<<<<<< HEAD
from skyrl_train.rollouts.task_worker import _failed_rollout, _interruption_identity
from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition
from skyrl_train.task_error_handling import ErrorHandlingConfig
>>>>>>> e999e5f723 (Classify failed wall-clock timeouts through error_handling again)
from skyrl_train.task_errors import TIMED_OUT_DIAGNOSTIC
from skyrl_train.trajectory_runners.model_clients import ContextLengthExceededError
from skyrl_train.trajectory_runners.trajectory_processing import normalize_trajectory_batches
from skyrl_train.trajectory_runners.types import BatchFields, TaskRequestBatch
from skyrl_train.task_inputs import TrajectoryMetadata
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome

from tests.cpu.task_specs import lowered_task, task_input, text_task


@pytest.mark.parametrize("cause", [None, TimeoutError, PermissionError])
@pytest.mark.parametrize(
    "exception_type, operation, disposition, category",
    [
        ("TrialTimeoutError", RolloutOperation.ATTEMPT, RetryDisposition.TRANSIENT, ErrorCategory.INFRASTRUCTURE),
        (
            "EnvironmentStartTimeoutError",
            RolloutOperation.START,
            RetryDisposition.TRANSIENT,
            ErrorCategory.INFRASTRUCTURE,
        ),
        ("AgentSetupTimeoutError", RolloutOperation.PREPARE, RetryDisposition.TRANSIENT, ErrorCategory.INFRASTRUCTURE),
        ("AgentTimeoutError", RolloutOperation.MODEL, RetryDisposition.UNKNOWN, ErrorCategory.AGENT),
        ("VerifierTimeoutError", RolloutOperation.GRADE, RetryDisposition.UNKNOWN, ErrorCategory.UNKNOWN),
    ],
)
def test_engine_timeout_identity_survives_serialization(exception_type, operation, disposition, category, cause):
    interruption = GradedRolloutInterrupted(
        Rollout("timeout", (), "error"), operation, GradeResult(Outcome.UNAVAILABLE, None)
    )
    interruption.__cause__ = TimeoutError("deadline expired")
    if cause is not None:
        interruption.__cause__.__cause__ = cause("phase deadline")
    engine = _interruption_identity(interruption)
    persisted = ErrorIdentity.model_validate_json(engine.model_dump_json())
    assert persisted.exception_type == exception_type
    assert persisted.operation == operation.value
    assert persisted.category is category
    expected = RetryDisposition.PERMANENT if cause is PermissionError else disposition
    assert persisted.retry_disposition is expected


@pytest.mark.parametrize(
    "failure, exception_type",
    [
        (GradingFailure.VERIFIER_DEADLINE, "VerifierTimeoutError"),
        (GradingFailure.EXECUTION, "ContextLengthExceededError"),
    ],
)
def test_a_verifier_timeout_after_a_model_failure_names_the_attempt(failure, exception_type):
    interruption = GradedRolloutInterrupted(
        Rollout("model-failure", (), "error"),
        RolloutOperation.MODEL,
        GradeResult(Outcome.INFRA_ERROR, None, failure=failure),
    )
    interruption.__cause__ = ContextLengthExceededError("context_overflow", "request", 400)
    assert _interruption_identity(interruption).exception_type == exception_type


class EvidenceTokenizer:
    eos_token_id = 99

    def decode(self, token_ids):
        return " ".join(str(token) for token in token_ids)


def test_failure_fields_survive_projection_mixed_batches_and_trace_storage(tmp_path):
    failure = ErrorIdentity(
        exception_type="TaskMachineError",
        category=ErrorCategory.INFRASTRUCTURE,
        cause_type="DaytonaConnectionError",
        operation="start",
        provider_status_code=503,
        retry_disposition=RetryDisposition.TRANSIENT,
        diagnostics={TIMED_OUT_DIAGNOSTIC: False, "private_request": "fixture capability"},
    )
    failed = TrainingRollout(
        task_id="fixture",
        messages=(),
        prompt_token_ids=(1,),
        response_token_ids=(),
        loss_mask=(),
        logprobs=None,
        grade=GradeResult(Outcome.INFRA_ERROR, None),
        stop_reason="error",
        failure=failure,
    )
    succeeded = replace(
        failed, failure=None, grade=GradeResult(Outcome.GRADED, 1.0), response_token_ids=(2,), loss_mask=(1,)
    )
    config = OmegaConf.create({"sampling_params": {"logprobs": None}, "apply_overlong_filtering": False})
    tokenizer = EvidenceTokenizer()
    projection = WholeTaskProjection(config, tokenizer)
    request = TaskRequestBatch(rows=(task_input(lowered_task(text_task())),))
    batches = [projection.project([rollout], request) for rollout in (succeeded, failed)]
    combined = normalize_trajectory_batches(
        batches, fields=BatchFields.from_groups([BatchFields.from_batch(batch) for batch in batches])
    )
    metadata = [
        TrajectoryMetadata("success", "taskcompendium", "fixture"),
        TrajectoryMetadata("failure", "taskcompendium", "fixture"),
    ]
    rollouts = _EvaluationRollouts(
        batch=combined,
        uids=["success", "failure"],
        metadata=metadata,
        ordinals=[0, 1],
        example_prompt=[],
        example_batch=combined,
    )
    evaluation_config = OmegaConf.create(
        {
            "runtime": {"attempt_id": "attempt"},
            "trainer": {"export_path": str(tmp_path), "dump_eval_results": True},
        }
    )
    _persist_evaluation(evaluation_config, 0, tokenizer, rollouts, val_set_name=None)

    succeeded_row, failed_row = iter_evaluation_traces(str(tmp_path), attempt_id="attempt", step=0)
    assert succeeded_row.failure is None
    assert failed_row.failure is not None
    assert failed_row.failure.model_dump() == failure.model_dump(exclude={"diagnostics"})


<<<<<<< HEAD
def test_failed_rollout_truncates_incomplete_advance_turn():
    prompt = {"role": "user", "content": "Solve."}
    reply1 = {"role": "assistant", "content": "Step 1."}
    observation = {"role": "user", "content": "Continue."}
    reply2 = {"role": "assistant", "content": "Step 2."}
    step1 = TrainingStep(
        ModelTurn(reply1, (1,), (2, 3), (-0.1, -0.2), "stop"),
        TrainingTransition(done=False, observations=(observation,), grade=GradeResult(Outcome.GRADED, 1.0)),
        response_end=1,
        message_index=1,
    )
    step2 = TrainingStep(
        ModelTurn(reply2, (1, 2, 3, 4), (5, 6), (-0.3, -0.4), "stop"),
        TrainingTransition(done=True, metrics={"advance_incomplete": 1}),
        response_end=4,
        message_index=3,
    )
    rollout = TrainingRollout(
        task_id="fixture",
        messages=(prompt, reply1, observation, reply2),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3, 4, 5, 6),
        loss_mask=(1, 1, 0, 1, 1),
        logprobs=(-0.1, -0.2, 0.0, -0.3, -0.4),
        grade=GradeResult(Outcome.UNAVAILABLE, None),
        stop_reason="error",
        steps=(step1, step2),
    )
    interruption = GradedRolloutInterrupted(
        Rollout("advance-failure", (), "error"),
        RolloutOperation.ADVANCE,
        GradeResult(Outcome.UNAVAILABLE, None),
    )
    interruption.__cause__ = RuntimeError("grader crashed")

    # Shell harnesses keep the incomplete turn, so the task needs a native harness.
    recovered = _failed_rollout(interruption, lowered_task(text_task(), "cat_count"), rollout)

    assert recovered.messages == (prompt, reply1)
    assert recovered.response_token_ids == (2, 3)
    assert recovered.loss_mask == (1, 1)
    assert recovered.logprobs == (-0.1, -0.2)
    assert recovered.steps == (step1,)


def _timeout_rollout(stop_reason: str, reward: float | None) -> TrainingRollout:
    return TrainingRollout(
        task_id="fixture",
        messages=(),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3),
        loss_mask=(1, 1),
        logprobs=None,
        grade=GradeResult(Outcome.GRADED, reward),
        stop_reason=stop_reason,
    )


def _project_decision(rollout: TrainingRollout, handling: ErrorHandlingConfig):
    config = OmegaConf.create({"sampling_params": {"logprobs": None}, "apply_overlong_filtering": False})
    projection = WholeTaskProjection(config, EvidenceTokenizer(), error_handling=handling)
    request = TaskRequestBatch(rows=(task_input(lowered_task(text_task())),))
    return projection.project([rollout], request)


def test_failed_wall_clock_timeout_defaults_to_zero_reward():
    """The default config treats a failed total-turn timeout as an agent error (ZERO)."""
    batch = _project_decision(
        _timeout_rollout("total_turn_timeout", 0.0), ErrorHandlingConfig(enable_error_classification=True)
    )
    assert batch["error_treatments"] == ["zero"]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]


def test_failed_wall_clock_timeout_masks_through_existing_config():
    """mask_exceptions governs wall-clock timeouts through the Harbor-era identity."""
    batch = _project_decision(
        _timeout_rollout("total_turn_timeout", 0.0),
        ErrorHandlingConfig(enable_error_classification=True, mask_exceptions=frozenset({"AgentTimeoutError"})),
    )
    assert batch["error_treatments"] == ["mask"]
    assert batch["exclude_from_baseline"] == [True]
    assert batch["loss_masks"] == [[0, 0]]
    metrics = batch["rollout_metrics"]
    assert metrics["generate/task_rollout/masked_timeout_fraction"] == 1.0


def test_passing_wall_clock_timeout_keeps_its_reward():
    """A timeout that passes final-state grading is not classified."""
    batch = _project_decision(
        _timeout_rollout("total_turn_timeout", 1.0), ErrorHandlingConfig(enable_error_classification=True)
    )
    assert "error_treatments" not in batch or batch.get("error_treatments") == [None]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]
    metrics = batch["rollout_metrics"]
    assert metrics["generate/task_rollout/masked_timeout_fraction"] == 0.0


def test_repeat_stall_timeout_classification_unchanged():
    """repeat_stall keeps the .744 treatment: not an error, shaping still runs."""
    batch = _project_decision(
        _timeout_rollout("repeat_stall", 0.0), ErrorHandlingConfig(enable_error_classification=True)
    )
    assert "error_treatments" not in batch or batch.get("error_treatments") == [None]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]
