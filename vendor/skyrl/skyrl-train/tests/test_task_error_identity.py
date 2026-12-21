# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Engine timeout producers and training exports persist task retry identity."""

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from finestore.rl.run_records import iter_evaluation_traces
from omegaconf import OmegaConf
from rigging.task_errors import (
    AGENT_TIMEOUT_ERROR,
    ErrorCategory,
    ErrorIdentity,
    RetryDisposition,
    TRIAL_TIMEOUT_ERROR,
)
from rolloutengine.models import (
    CLEANUP_ERRORS_DIAGNOSTIC,
    GradedRolloutInterrupted,
    ModelTurn,
    Rollout,
    RolloutOperation,
)
from skyrl_train.evaluate import _EvaluationRollouts, _persist_evaluation
from skyrl_train.metric_names import MASKED_TIMEOUT_FRACTION_METRIC
from skyrl_train.rollouts import loop_judge
from skyrl_train.rollouts.finalization import finalize_trajectory_batch
from skyrl_train.rollouts.loop_judge import LoopJudgeCallback, LoopJudgeConfig, METRIC_PREFIX
from skyrl_train.rollouts.task_projections import (
    StepTaskProjection,
    WholeTaskProjection,
    with_timeout_failure,
)
from skyrl_train.rollouts.task_worker import _failed_rollout, _interruption_identity, _reject_unconfirmed_cleanup
from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition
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
    JUDGE_TIMEOUT_LOSS_MASKS_KEY,
    ROUTED_EXPERTS_KEY,
    BatchFields,
    BatchMetadata,
    TaskRequestBatch,
    TrajectoryBatch,
    TrajectoryID,
)
from skyrl_train.task_inputs import TrajectoryMetadata
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome

from verifyit.modes.grade_judge import JudgeReply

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
    # Without the judge opt-in, the projection retains no transcript for the row.
    assert JUDGE_TIMEOUT_LOSS_MASKS_KEY not in batch


def test_judge_opt_in_retains_the_transcript_of_a_masked_timeout_only():
    handling = _opted_in_error_handling(masked=True)
    judgment = {"enabled": True, "judge_masked_timeouts": True}
    logprobs_required = OmegaConf.create(
        {
            "sampling_params": {"logprobs": 0},
            "apply_overlong_filtering": False,
            "loop_judge": judgment,
        }
    )
    config = OmegaConf.create(
        {"sampling_params": {"logprobs": None}, "apply_overlong_filtering": False, "loop_judge": judgment}
    )

    def project(rollout, *, runner_config=config, error_handling=handling):
        projection = WholeTaskProjection(runner_config, EvidenceTokenizer(), error_handling=error_handling)
        request = TaskRequestBatch(rows=(task_input(lowered_task(text_task())),))
        return _attached_project(projection, [rollout], request)

    def masks(rollout, *, runner_config=config, error_handling=handling):
        return project(rollout, runner_config=runner_config, error_handling=error_handling)[
            JUDGE_TIMEOUT_LOSS_MASKS_KEY
        ]

    batch = project(_timeout_rollout("total_turn_timeout", 0.0))
    # The transcript stays withheld until a verdict restores it, and the row
    # still leaves the baseline.
    assert batch[JUDGE_TIMEOUT_LOSS_MASKS_KEY] == [[1, 1]]
    assert batch["loss_masks"] == [[0, 0]]
    assert batch["exclude_from_baseline"] == [True]
    # A preserved behavior logprob per response token is part of the opt-in.
    preserved = replace(_timeout_rollout("total_turn_timeout", 0.0), logprobs=(-0.1, -0.2))
    assert masks(preserved, runner_config=logprobs_required) == [[1, 1]]
    # A run that overlong-filters still withholds a truncated timeout transcript.
    overlong = OmegaConf.merge(config, {"apply_overlong_filtering": True})
    assert masks(preserved, runner_config=overlong) == [None]
    ended = replace(preserved, response_token_ids=(2, EvidenceTokenizer.eos_token_id))
    assert masks(ended, runner_config=overlong) == [[1, 1]]
    # Every condition that leaves the row without a usable masked transcript keeps
    # it out of the judge's reach.
    assert masks(_timeout_rollout("total_turn_timeout", 0.0), runner_config=logprobs_required) == [None]
    assert masks(replace(_timeout_rollout("total_turn_timeout", 0.0), loss_mask=(0, 0))) == [None]
    assert masks(_timeout_rollout("repeat_stall", 0.0)) == [None]
    assert masks(_timeout_rollout("total_turn_timeout", 1.0)) == [None]
    masked_tool_error = ErrorHandlingConfig(
        enable_error_classification=True,
        mask_exceptions=frozenset({AGENT_TIMEOUT_ERROR, "ToolError"}),
    )
    tool_error = replace(
        _timeout_rollout("total_turn_timeout", 0.0),
        failure=ErrorIdentity(exception_type="ToolError", category=ErrorCategory.AGENT),
    )
    assert masks(tool_error, error_handling=masked_tool_error) == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "evidence", ["aligned", "router_aligned", "no_logprobs", "no_trainable_tokens", "router_missing", "cleanup_failed"]
)
async def test_attempt_timeout_only_offers_safe_tokens_to_loop_judge(tmp_path, monkeypatch, evidence):
    transcript = "Partial response"
    router_aligned = evidence == "router_aligned"
    eligible = evidence == "aligned" or router_aligned
    handling = ErrorHandlingConfig(
        enable_error_classification=True,
        mask_exceptions=frozenset({TRIAL_TIMEOUT_ERROR}),
    )
    config = OmegaConf.merge(
        _projection_config(),
        {
            "sampling_params": {"logprobs": 0},
            "loop_judge": {"enabled": True, "judge_masked_timeouts": True},
            "engine_init_kwargs": {"enable_return_routed_experts": router_aligned or evidence == "router_missing"},
        },
    )
    steps = ()
    if router_aligned:
        turn = ModelTurn(
            message={"role": "assistant", "content": transcript},
            prompt_token_ids=(1,),
            response_token_ids=(2, 3),
            logprobs=(-0.1, -0.2),
            stop_reason="stop",
            metadata={ROUTED_EXPERTS_KEY: np.ones((2, 1, 1), dtype=np.int32)},
        )
        steps = (TrainingStep(turn, TrainingTransition(done=False), response_end=1, message_index=0),)
    rollout = TrainingRollout(
        task_id="fixture",
        messages=({"role": "assistant", "content": transcript},),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3),
        stop_reason="error",
        steps=steps,
        grade=GradeResult(Outcome.UNAVAILABLE, None),
        logprobs=None if evidence == "no_logprobs" else (-0.1, -0.2),
        loss_mask=(0, 0) if evidence == "no_trainable_tokens" else (1, 1),
        failure=ErrorIdentity(
            exception_type=TRIAL_TIMEOUT_ERROR,
            category=ErrorCategory.INFRASTRUCTURE,
            operation=RolloutOperation.ATTEMPT.value,
            diagnostics={TIMED_OUT_DIAGNOSTIC: True},
        ),
    )
    if evidence == "cleanup_failed":
        grade = replace(rollout.grade, diagnostics={CLEANUP_ERRORS_DIAGNOSTIC: ["cleanup timed out"]})
        rollout = _reject_unconfirmed_cleanup(replace(rollout, grade=grade))
        assert rollout.grade.status == Outcome.INFRA_ERROR
    projection = WholeTaskProjection(config, EvidenceTokenizer(), error_handling=handling)
    request = TaskRequestBatch(
        rows=(task_input(lowered_task(text_task())),),
        trajectory_ids=(TrajectoryID("fixture", 0),),
        batch_metadata=BatchMetadata(global_step=1, training_phase="train"),
    )
    batch = projection.project([rollout], request)

    assert batch[JUDGE_TIMEOUT_LOSS_MASKS_KEY] == [[1, 1] if eligible else None]
    assert batch["loss_masks"] == [[0, 0]]
    assert batch["exclude_from_baseline"] == [True]
    assert batch["verification_results"][0].score is None

    flagged = {
        name: {"flag": name == "looping", "confidence": 0.9, "evidence_span": transcript}
        for name in ("looping", "rambling", "off_policy")
    }

    def judge_reply(*_):
        if not eligible:
            pytest.fail("An ineligible timeout reached the loop judge")
        return JudgeReply(json.dumps(flagged), {})

    monkeypatch.setattr(loop_judge, "judge_reply", judge_reply)
    callback = LoopJudgeCallback(
        LoopJudgeConfig(enabled=True, trace_root=str(tmp_path), judge_masked_timeouts=True, penalty=0.7),
        EvidenceTokenizer(),
    )
    batch = finalize_trajectory_batch(request, batch, config)
    await callback.apply(request, batch)

    assert batch["rollout_metrics"][METRIC_PREFIX + "timeouts_judged"] == int(eligible)
    assert batch["loss_masks"] == [[1, 1] if eligible else [0, 0]]
    assert batch["exclude_from_baseline"] == [not eligible]
    assert NormalizedReward.from_output(batch["rewards"][0]).total == pytest.approx(-0.7 if eligible else 0)
    assert batch["verification_results"][0].score is None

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
    data = tuple(step_data) + (None,) * max(0, len(turns) - len(step_data))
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
