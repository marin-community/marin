# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Engine timeout producers and training exports persist task retry identity."""

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest
from finestore.rl.rollouts import iter_rollouts
from finestore.rl.run_records import run_records_root
from omegaconf import OmegaConf
from rltypes.task_errors import AGENT_TIMEOUT_ERROR, ErrorCategory, ErrorIdentity, RetryDisposition
from rltypes.rollouts import (
    ChatMessage,
    ConversationRecord,
    GradedRollout,
    ModelTurn,
    Rollout,
    RolloutOperation,
    RolloutStep,
    Transition,
)
from rolloutengine.models import GradedRolloutInterrupted
from skyrl_train.metric_names import MASKED_TIMEOUT_FRACTION_METRIC
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.task_projections import (
    StepTaskProjection,
    WholeTaskProjection,
    with_timeout_failure,
)
from skyrl_train.rollouts.task_worker import _failed_rollout, _interruption_identity
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_error_handling import ErrorHandlingConfig
from skyrl_train.task_errors import TIMED_OUT_DIAGNOSTIC
from skyrl_train.trajectory_runners.model_clients import ContextLengthExceededError
from skyrl_train.trajectory_runners.trajectory_processing import (
    NormalizedReward,
    normalize_trajectory_batches,
    rollout_counter_metrics,
)
from skyrl_train.trajectory_runners.types import (
    ERROR_IDENTITIES_KEY,
    BatchFields,
    BatchMetadata,
    TaskRequestBatch,
    TrajectoryBatch,
    TrajectoryID,
)
from rltypes.grading import GradeResult, GradingFailure, Outcome

from tests.cpu.task_specs import lowered_task, task_input, text_task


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
def test_engine_timeout_identity_maps_each_operation(exception_type, operation, disposition, category):
    interruption = GradedRolloutInterrupted(
        Rollout("timeout", (), "error"), operation, GradeResult(Outcome.UNAVAILABLE, None)
    )
    interruption.__cause__ = TimeoutError("deadline expired")
    engine = _interruption_identity(interruption)
    assert (engine.exception_type, engine.operation, engine.category, engine.retry_disposition) == (
        exception_type,
        operation.value,
        category,
        disposition,
    )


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
    failed_conversation = ConversationRecord((), (1,), (), (), None)
    failed_grade = GradeResult(Outcome.INFRA_ERROR, None)
    failed = TrainingRollout(
        task_id="fixture",
        graded=GradedRollout(Rollout("failure", (failed_conversation,), "error", failure=failure), failed_grade),
        conversation=failed_conversation,
        grade=failed_grade,
    )
    succeeded_conversation = ConversationRecord((), (1,), (2,), (1,), None)
    succeeded_grade = GradeResult(Outcome.GRADED, 1.0)
    succeeded = TrainingRollout(
        task_id="fixture",
        graded=GradedRollout(Rollout("success", (succeeded_conversation,), "stop"), succeeded_grade),
        conversation=succeeded_conversation,
        grade=succeeded_grade,
    )
    config = OmegaConf.create({"sampling_params": {"logprobs": None}, "apply_overlong_filtering": False})
    tokenizer = EvidenceTokenizer()
    projection = WholeTaskProjection(config, tokenizer)
    row = task_input(lowered_task(text_task()))
    request = TaskRequestBatch(rows=(row,))
    batches = [projection.project([rollout], request) for rollout in (succeeded, failed)]
    combined = normalize_trajectory_batches(
        batches, fields=BatchFields.from_groups([BatchFields.from_batch(batch) for batch in batches])
    )
    assert combined[ERROR_IDENTITIES_KEY] == [None, failure]
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    try:
        archive.write_group(
            (
                CompletedRollout(succeeded, row, TrajectoryID("fixture", 0), "group", 0, 100),
                CompletedRollout(failed, row, TrajectoryID("fixture", 1), "group", 0, 101, error_treatment="mask"),
            ),
            BatchMetadata(0, "eval", "eval/"),
            {},
        )
    finally:
        archive.close()

    by_id = {
        item.attempt.rollout_id: item.attempt
        for item in iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt", evaluation_step=0)
    }
    assert by_id["success"].failure is None
    assert by_id["success"].error_treatment is None
    failed_attempt = by_id["failure"]
    assert failed_attempt.failure is not None
    assert failed_attempt.error_treatment == "mask"
    assert failed_attempt.failure.model_dump(exclude={"diagnostics_json"}) == failure.model_dump(exclude={"diagnostics"})
    assert json.loads(failed_attempt.failure.diagnostics_json) == failure.diagnostics


def test_failed_rollout_truncates_incomplete_advance_turn():
    prompt = ChatMessage(role="user", content="Solve.")
    reply1 = ChatMessage(role="assistant", content="Step 1.")
    observation = ChatMessage(role="user", content="Continue.")
    reply2 = ChatMessage(role="assistant", content="Step 2.")
    step1 = RolloutStep(
        ModelTurn(reply1, (1,), (2, 3), (-0.1, -0.2), "stop"),
        Transition(done=False, observations=(observation,), grade=GradeResult(Outcome.GRADED, 1.0)),
        response_end=1,
        message_index=1,
    )
    step2 = RolloutStep(
        ModelTurn(reply2, (1, 2, 3, 4), (5, 6), (-0.3, -0.4), "stop"),
        Transition(done=True, metrics={"advance_incomplete": 1}),
        response_end=4,
        message_index=3,
    )
    conversation = ConversationRecord(
        (prompt, reply1, observation, reply2),
        (1,),
        (2, 3, 4, 5, 6),
        (1, 1, 0, 1, 1),
        (-0.1, -0.2, 0.0, -0.3, -0.4),
        (step1, step2),
    )
    grade = GradeResult(Outcome.UNAVAILABLE, None)
    rollout = TrainingRollout(
        task_id="fixture",
        graded=GradedRollout(Rollout("fixture", (conversation,), "error"), grade),
        conversation=conversation,
        grade=grade,
    )
    interruption = GradedRolloutInterrupted(
        Rollout("advance-failure", (), "error"),
        RolloutOperation.ADVANCE,
        GradeResult(Outcome.UNAVAILABLE, None),
    )
    interruption.__cause__ = RuntimeError("grader crashed")

    # Shell harnesses keep the incomplete turn, so the task needs a native harness.
    recovered = _failed_rollout(interruption, lowered_task(text_task(), "cat_count"), rollout)

    assert recovered.conversation.messages == (prompt, reply1)
    assert recovered.conversation.response_token_ids == (2, 3)
    assert recovered.conversation.loss_mask == (1, 1)
    assert recovered.conversation.logprobs == (-0.1, -0.2)
    assert recovered.conversation.steps == (step1,)


def _timeout_rollout(stop_reason: str, reward: float | None) -> TrainingRollout:
    conversation = ConversationRecord((), (1,), (2, 3), (1, 1), None)
    grade = GradeResult(Outcome.GRADED, reward)
    return TrainingRollout(
        task_id="fixture",
        graded=GradedRollout(Rollout("fixture", (conversation,), stop_reason), grade),
        conversation=conversation,
        grade=grade,
    )


def _projection_config():
    return OmegaConf.create({"sampling_params": {"logprobs": None}, "apply_overlong_filtering": False})


def _opted_in_error_handling(masked: bool) -> ErrorHandlingConfig:
    """An error policy that opts failed timeouts into MASK or ZERO treatment."""
    return ErrorHandlingConfig(
        enable_error_classification=True,
        **(
            {"mask_exceptions": frozenset({AGENT_TIMEOUT_ERROR})}
            if masked
            else {"zero_exceptions": frozenset({AGENT_TIMEOUT_ERROR})}
        ),
    )


def _attached_project(
    projection: WholeTaskProjection | StepTaskProjection,
    rollouts: Sequence[TrainingRollout],
    request: TaskRequestBatch,
) -> TrajectoryBatch:
    """Project rollouts the way the worker does: attach, then project."""
    handling = projection.error_handling
    attached = [with_timeout_failure(rollout, handling) for rollout in rollouts]
    return projection.project(attached, request)


def _project_decision(rollout: TrainingRollout, handling: ErrorHandlingConfig):
    projection = WholeTaskProjection(_projection_config(), EvidenceTokenizer(), error_handling=handling)
    request = TaskRequestBatch(rows=(task_input(lowered_task(text_task())),))
    return _attached_project(projection, [rollout], request)


def _masked_timeout_group_test_batch(
    rollouts: Sequence[TrainingRollout], instance_ids: Sequence[str], *, masked: bool = True
) -> TrajectoryBatch:
    """Project whole-task rollouts whose prompt groups share ``instance_ids``.

    ``masked`` picks the run's opt-in: MASK excludes the rows from training,
    ZERO classifies them but keeps them trainable.
    """
    projection = WholeTaskProjection(
        _projection_config(), EvidenceTokenizer(), error_handling=_opted_in_error_handling(masked)
    )
    rows = tuple(task_input(lowered_task(text_task(f"task-{name}"))) for name in instance_ids)
    ids = tuple(TrajectoryID(name, 0) for name in instance_ids)
    return _attached_project(projection, rollouts, TaskRequestBatch(rows=rows, trajectory_ids=ids))


def test_fully_masked_groups_count_prompt_groups_not_rows():
    # Two prompts, two samples each: one prompt loses both rows to masking,
    # the other keeps one trainable row because its timeout passed grading.
    # The passing timeout never enters the masking audit's denominator.
    rollouts = [
        _timeout_rollout("total_turn_timeout", 0.0),
        _timeout_rollout("total_turn_timeout", 0.0),
        _timeout_rollout("total_turn_timeout", 0.0),
        _timeout_rollout("total_turn_timeout", 1.0),
    ]
    batch = _masked_timeout_group_test_batch(rollouts, ("lost", "lost", "kept", "kept"))
    metrics = rollout_counter_metrics([batch["rollout_metrics"]])
    assert metrics["generate/task_rollout/masked_timeouts"] == 3.0
    assert metrics["generate/task_rollout/timeouts"] == 3.0
    assert metrics["generate/task_rollout/masked_timeout_fraction"] == 1.0
    assert metrics["generate/task_rollout/fully_masked_groups"] == 1.0


def test_default_run_keeps_failed_timeout_rewards():
    # Without an explicit mask_exceptions/zero_exceptions listing for
    # AgentTimeoutError, a graded failed timeout keeps failure=None and
    # trains as an ordinary graded negative: its grade reward, step rewards
    # and teacher token credit intact.
    batch = _project_decision(
        _step_rewarded_timeout_rollout(), ErrorHandlingConfig(enable_error_classification=True)
    )
    assert "error_treatments" not in batch or batch.get("error_treatments") == [None]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]
    reward = NormalizedReward.from_output(batch["rewards"][0])
    assert reward.total == pytest.approx(0.5)
    assert batch["token_level_shaping"] == [[0.25, 0.0]]


def test_failed_timeout_zero_treatment_wipes_step_rewards_and_credit():
    # A run that lists AgentTimeoutError in zero_exceptions opts its failed
    # timeouts into classification: the ZERO treatment zeroes the optimization
    # reward and the step rewards, token credit and components with it.
    batch = _masked_timeout_group_test_batch(
        [_step_rewarded_timeout_rollout()], ("fixture",), masked=False
    )
    assert batch["error_treatments"] == ["zero"]
    assert all(
        reward == 0.0 if isinstance(reward, float) else all(value == 0.0 for value in reward)
        for reward in batch["rewards"]
    )
    assert batch["token_level_shaping"] == [[0.0, 0.0]]


def test_failed_wall_clock_timeout_masks_through_existing_config():
    batch = _project_decision(
        _timeout_rollout("total_turn_timeout", 0.0), _opted_in_error_handling(masked=True)
    )
    assert batch["error_treatments"] == ["mask"]
    assert batch["exclude_from_baseline"] == [True]
    assert batch["loss_masks"] == [[0, 0]]
    assert rollout_counter_metrics([batch["rollout_metrics"]])["generate/task_rollout/masked_timeout_fraction"] == 1.0


@pytest.mark.parametrize(
    "stop_reason, reward",
    [("total_turn_timeout", 1.0), ("repeat_stall", 0.0)],
    ids=["passing-timeout", "repeat-stall"],
)
def test_non_failed_stops_stay_trainable(stop_reason, reward):
    # Only a wall-clock timeout that failed grading is classified; a passing
    # timeout keeps its reward and a repeat-stall stop never becomes a failure,
    # even in a run that opted into AgentTimeoutError classification.
    batch = _project_decision(
        _timeout_rollout(stop_reason, reward), _opted_in_error_handling(masked=True)
    )
    assert "error_treatments" not in batch or batch.get("error_treatments") == [None]
    assert batch["exclude_from_baseline"] == [False]
    assert batch["loss_masks"] == [[1, 1]]
    # A passing timeout is never classified, so it is absent from the audit.
    metrics = batch["rollout_metrics"]
    assert metrics["generate/task_rollout/timeouts"] == 0.0
    assert MASKED_TIMEOUT_FRACTION_METRIC not in metrics


def _multi_turn_timeout_rollout(step_data: Sequence[dict[str, Any] | None] = ()) -> TrainingRollout:
    """A two-turn rollout whose wall-clock deadline expired with a failed grade.

    ``step_data`` optionally supplies per-turn transition fields (reward,
    token_rewards, ...); a short or empty sequence fills the remaining turns
    with bare transitions.
    """
    turns = [
        ModelTurn(
            message=ChatMessage(role="assistant", content="first"),
            prompt_token_ids=(1,),
            response_token_ids=(2,),
            logprobs=None,
            stop_reason="stop",
        ),
        ModelTurn(
            message=ChatMessage(role="assistant", content="second"),
            prompt_token_ids=(1, 2),
            response_token_ids=(3,),
            logprobs=None,
            stop_reason="length",
        ),
    ]
    data = tuple(step_data) + (None,) * max(0, len(turns) - len(step_data))
    steps = tuple(
        RolloutStep(
            turn,
            Transition(done=index == len(turns) - 1, **(data[index] or {})),
            response_end=index,
            message_index=index * 2 + 1,
        )
        for index, turn in enumerate(turns)
    )
    conversation = ConversationRecord((), (1,), (2, 3), (1, 1), None, steps)
    grade = GradeResult(Outcome.GRADED, 0.0)
    return TrainingRollout(
        task_id="fixture",
        graded=GradedRollout(Rollout("fixture", (conversation,), "total_turn_timeout"), grade),
        conversation=conversation,
        grade=grade,
    )


def _step_rewarded_timeout_rollout() -> TrainingRollout:
    """A failed timeout whose first turn carries a positive step reward and token credit."""
    return _multi_turn_timeout_rollout(
        step_data=[
            {"reward": 0.5, "token_rewards": (0.5,), "token_credit": (0.25,), "reward_components": {"tool_call": 0.5}},
            None,
        ]
    )


def test_step_projection_masks_every_turn_of_a_failed_timeout():
    projection = StepTaskProjection(
        _projection_config(), EvidenceTokenizer(), error_handling=_opted_in_error_handling(masked=True)
    )
    rows = (task_input(lowered_task(text_task("fixture"))),)
    request = TaskRequestBatch(rows=rows, trajectory_ids=(TrajectoryID("fixture", 0),))
    batch = _attached_project(projection, [_multi_turn_timeout_rollout()], request)
    # Both turns of the timeout are masked, not only the turn the deadline hit.
    assert batch["error_treatments"] == ["mask", "mask"]
    assert batch["loss_masks"] == [[0], [0]]
    assert batch["exclude_from_baseline"] == [True, True]
    assert [failure.exception_type for failure in batch[ERROR_IDENTITIES_KEY]] == [AGENT_TIMEOUT_ERROR] * 2
    metrics = batch["rollout_metrics"]
    assert metrics["generate/outcome/rollout_failure"] == 1.0
    assert metrics["generate/task_rollout/fully_masked_groups"] == 1.0
    merged = rollout_counter_metrics([metrics])
    assert merged["generate/task_rollout/masked_timeout_fraction"] == 1.0


def test_masked_timeout_fraction_aggregates_from_counts_across_batches():
    # rollout_counter_metrics sums the whole task_rollout prefix and derives
    # the fraction from the summed counts; summing per-batch fractions would
    # weight batches wrongly.
    masked_batch = _masked_timeout_group_test_batch(
        [_timeout_rollout("total_turn_timeout", 0.0), _timeout_rollout("total_turn_timeout", 0.0)],
        ("lost", "lost"),
    )["rollout_metrics"]
    unmasked_batch = _masked_timeout_group_test_batch(
        [_timeout_rollout("total_turn_timeout", 0.0), _timeout_rollout("total_turn_timeout", 0.0)],
        ("zeroed", "zeroed"),
        masked=False,
    )["rollout_metrics"]
    # Batches carry counts only; the fraction exists once aggregated.
    assert MASKED_TIMEOUT_FRACTION_METRIC not in masked_batch
    assert MASKED_TIMEOUT_FRACTION_METRIC not in unmasked_batch
    merged = rollout_counter_metrics([masked_batch, unmasked_batch])
    assert merged["generate/task_rollout/masked_timeouts"] == 2.0
    assert merged["generate/task_rollout/timeouts"] == 4.0
    # A summed-fraction would give 1.0; the derived fraction weights the
    # batches by their timeout counts.
    assert merged["generate/task_rollout/masked_timeout_fraction"] == 0.5


def test_masked_timeout_fraction_counts_only_failed_timeouts():
    # A failed timeout under an opt-in ZERO treatment is classified but not
    # masked, and a passing timeout is never classified; the fraction is the
    # masked share of classified (failed) timeouts only.
    unmasked = _masked_timeout_group_test_batch(
        [_timeout_rollout("total_turn_timeout", 0.0), _timeout_rollout("total_turn_timeout", 1.0)],
        ("zeroed", "zeroed"),
        masked=False,
    )["rollout_metrics"]
    assert unmasked["generate/task_rollout/masked_timeouts"] == 0.0
    assert unmasked["generate/task_rollout/timeouts"] == 1.0
    merged = rollout_counter_metrics([unmasked])
    assert merged["generate/task_rollout/masked_timeout_fraction"] == 0.0
