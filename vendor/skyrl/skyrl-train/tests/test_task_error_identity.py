# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Engine timeout producers and training exports persist task retry identity."""

from collections.abc import Sequence
from dataclasses import replace

import pytest
from finestore.rl.run_records import iter_evaluation_traces
from omegaconf import OmegaConf
from rigging.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition
from rolloutengine.models import GradedRolloutInterrupted, ModelTurn, Rollout, RolloutOperation
from skyrl_train.evaluate import _EvaluationRollouts, _persist_evaluation
from skyrl_train.rollouts.task_projections import StepTaskProjection, WholeTaskProjection
from skyrl_train.rollouts.task_worker import _failed_rollout, _interruption_identity
from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition
from skyrl_train.task_error_handling import ErrorHandlingConfig
from skyrl_train.task_errors import TIMED_OUT_DIAGNOSTIC
from skyrl_train.trajectory_runners.model_clients import ContextLengthExceededError
from skyrl_train.trajectory_runners.trajectory_processing import (
    normalize_trajectory_batches,
    rollout_counter_metrics,
)
from skyrl_train.trajectory_runners.types import (
    ERROR_IDENTITIES_KEY,
    BatchFields,
    TaskRequestBatch,
    TrajectoryBatch,
    TrajectoryID,
)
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


def _masked_timeout_group_test_batch(
    rollouts: Sequence[TrainingRollout], instance_ids: Sequence[str]
) -> TrajectoryBatch:
    """Project whole-task rollouts whose prompt groups share ``instance_ids``."""
    config = OmegaConf.create({"sampling_params": {"logprobs": None}, "apply_overlong_filtering": False})
    projection = WholeTaskProjection(
        config,
        EvidenceTokenizer(),
        error_handling=ErrorHandlingConfig(
            enable_error_classification=True, mask_exceptions=frozenset({"AgentTimeoutError"})
        ),
    )
    rows = tuple(task_input(lowered_task(text_task(f"task-{name}"))) for name in instance_ids)
    ids = tuple(TrajectoryID(name, 0) for name in instance_ids)
    return projection.project(rollouts, TaskRequestBatch(rows=rows, trajectory_ids=ids))


def test_fully_masked_groups_count_prompt_groups_not_rows():
    # Two prompts, two samples each: one prompt loses both rows to masking,
    # the other keeps one trainable row because its timeout passed grading.
    rollouts = [
        _timeout_rollout("total_turn_timeout", 0.0),
        _timeout_rollout("total_turn_timeout", 0.0),
        _timeout_rollout("total_turn_timeout", 0.0),
        _timeout_rollout("total_turn_timeout", 1.0),
    ]
    batch = _masked_timeout_group_test_batch(rollouts, ("lost", "lost", "kept", "kept"))
    metrics = batch["rollout_metrics"]
    assert metrics["generate/task_rollout/masked_timeout_fraction"] == 0.75
    assert metrics["generate/task_rollout/fully_masked_groups"] == 1.0


def test_failed_wall_clock_timeout_defaults_to_zero_reward():
    batch = _project_decision(
        _timeout_rollout("total_turn_timeout", 0.0), ErrorHandlingConfig(enable_error_classification=True)
    )
    assert batch["error_treatments"] == ["zero"]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]


def test_failed_wall_clock_timeout_masks_through_existing_config():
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
    batch = _project_decision(
        _timeout_rollout("total_turn_timeout", 1.0), ErrorHandlingConfig(enable_error_classification=True)
    )
    assert "error_treatments" not in batch or batch.get("error_treatments") == [None]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]
    metrics = batch["rollout_metrics"]
    assert metrics["generate/task_rollout/masked_timeout_fraction"] == 0.0


@pytest.mark.parametrize(
    "stop_reason, reward",
    [("total_turn_timeout", 1.0), ("repeat_stall", 0.0)],
    ids=["passing-timeout", "repeat-stall"],
)
def test_non_failed_stops_stay_trainable(stop_reason, reward):
    # Only a wall-clock timeout that failed grading is classified; a passing
    # timeout keeps its reward and a repeat-stall stop never becomes a failure.
    batch = _project_decision(
        _timeout_rollout(stop_reason, reward), ErrorHandlingConfig(enable_error_classification=True)
    )
    assert "error_treatments" not in batch or batch.get("error_treatments") == [None]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]


def _multi_turn_timeout_rollout() -> TrainingRollout:
    """A two-turn rollout whose wall-clock deadline expired with a failed grade."""
    turns = [
        ModelTurn(
            message={"role": "assistant", "content": "first"},
            prompt_token_ids=(1,),
            response_token_ids=(2,),
            logprobs=None,
            stop_reason="stop",
        ),
        ModelTurn(
            message={"role": "assistant", "content": "second"},
            prompt_token_ids=(1, 2),
            response_token_ids=(3,),
            logprobs=None,
            stop_reason="length",
        ),
    ]
    steps = tuple(
        TrainingStep(
            turn,
            TrainingTransition(done=index == len(turns) - 1, **(data[index] or {})),
            response_end=index,
            message_index=index * 2 + 1,
        )
        for index, turn in enumerate(turns)
    )
    return TrainingRollout(
        task_id="fixture",
        messages=(),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3),
        loss_mask=(1, 1),
        logprobs=None,
        grade=GradeResult(Outcome.GRADED, 0.0),
        stop_reason="total_turn_timeout",
        steps=steps,
    )


def test_step_projection_masks_every_turn_of_a_failed_timeout():
    config = OmegaConf.create({"sampling_params": {"logprobs": None}, "apply_overlong_filtering": False})
    projection = StepTaskProjection(
        config,
        EvidenceTokenizer(),
        error_handling=ErrorHandlingConfig(
            enable_error_classification=True, mask_exceptions=frozenset({"AgentTimeoutError"})
        ),
    )
    rows = (task_input(lowered_task(text_task("fixture"))),)
    request = TaskRequestBatch(rows=rows, trajectory_ids=(TrajectoryID("fixture", 0),))
    batch = projection.project([_multi_turn_timeout_rollout()], request)
    # Both turns of the timeout are masked, not only the turn the deadline hit.
    assert batch["error_treatments"] == ["mask", "mask"]
    assert batch["loss_masks"] == [[0], [0]]
    assert batch["exclude_from_baseline"] == [True, True]
    assert [failure.exception_type for failure in batch[ERROR_IDENTITIES_KEY]] == ["AgentTimeoutError"] * 2
    metrics = batch["rollout_metrics"]
    assert metrics["generate/outcome/rollout_failure"] == 1.0
    assert metrics["generate/task_rollout/fully_masked_groups"] == 1.0


def test_masked_timeout_fraction_aggregates_from_counts_across_batches():
    # rollout_counter_metrics sums the whole task_rollout prefix, so the
    # fraction must be recomputed from the summed counts, not summed itself.
    first = _masked_timeout_group_test_batch(
        [_timeout_rollout("total_turn_timeout", 0.0), _timeout_rollout("total_turn_timeout", 0.0)],
        ("lost", "lost"),
    )["rollout_metrics"]
    second = _masked_timeout_group_test_batch(
        [_timeout_rollout("total_turn_timeout", 0.0), _timeout_rollout("total_turn_timeout", 1.0)],
        ("half", "half"),
    )["rollout_metrics"]
    assert first["generate/task_rollout/masked_timeout_fraction"] == 1.0
    assert second["generate/task_rollout/masked_timeout_fraction"] == 0.5
    merged = rollout_counter_metrics([first, second])
    assert merged["generate/task_rollout/masked_timeouts"] == 3.0
    assert merged["generate/task_rollout/timeouts"] == 4.0
    assert merged["generate/task_rollout/masked_timeout_fraction"] == 0.75
