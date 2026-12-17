import math
import threading

import numpy as np
import pytest
import torch
from finestore.rl.run_diagnostics import Fate, FateReason, TimeoutKind, TraceFlag, read_update_health
from finestore.rl.run_records import run_records_root
from finestore.store import DataStore
from loguru import logger
from rigging.task_errors import AGENT_TIMEOUT_ERROR, ErrorIdentity
from skyrl_train.batch_metrics import advantage_metrics
from skyrl_train.rollout_diagnostics import GroupDisposition, TrajectorySummary
from skyrl_train.rollouts.buffer import RolloutGroup, RowFacts
from skyrl_train.run_diagnostics import (
    TRACE_CAP,
    DiagnosticsWriter,
    RatioBounds,
    ScoredRollout,
    TokenDecisions,
    UpdateTotals,
    consumed_fates,
    rejected_fates,
    step_records,
)
from skyrl_train.training_batch import TrainingInputBatch
from skyrl_train.utils.tracking import RecordsTarget

# Fates read only the run identity; tests that write open their own store.
RUN = RecordsTarget(None, "run", "attempt", "execution")
BOUNDS = RatioBounds(tis_cap=2.0, clip_low=0.8, clip_high=1.2)
TOTALS = UpdateTotals(
    step=6, loss=0.5, grad_norm=1.0, entropy=2.0, nonfinite_grad=0, grad_clip_threshold=None, rejected=False
)


def _group(uid: str, rewards: list[float], *, policy_step: int = 4, **fields) -> tuple[RolloutGroup, RowFacts]:
    count = len(rewards)
    batch = {
        "prompt_token_ids": [[1]] * count,
        "response_ids": [[2, 3]] * count,
        "loss_masks": [[1, 1]] * count,
        "rewards": [[0.0, reward] for reward in rewards],
        "stop_reasons": ["stop"] * count,
        "rollout_ids": [f"{uid}{index}" for index in range(count)],
        **fields,
    }
    return RolloutGroup(batch, uid, policy_step, {"family": "math"}), RowFacts.from_batch(batch)


def _scored(
    group: str,
    trainer: list[float],
    *,
    behavior: list[float] | None = None,
    advantage: float = 1.0,
    truncated: list[bool] | None = None,
    decided: bool = True,
) -> ScoredRollout:
    count = len(trainer)
    kept = np.zeros(count, bool)
    decisions = TokenDecisions(np.asarray(truncated if truncated is not None else kept), kept, kept, kept)
    return ScoredRollout(
        group=group,
        token_ids=np.arange(count),
        loss_mask=np.ones(count),
        behavior_logprobs=np.asarray(behavior if behavior is not None else [-1.0] * count),
        advantages=np.full(count, advantage),
        trainer_logprobs=np.asarray(trainer, np.float32),
        nonfinite_loss=None,
        decisions=decisions if decided else None,
        turn_spans=(),
    )


def test_consumed_fates_name_each_rollouts_failure_and_its_groups_verdicts():
    timeout = ErrorIdentity(exception_type=AGENT_TIMEOUT_ERROR, operation="model")
    mixed = _group(
        "a",
        [1.0, 5.0, 0.0],
        loss_masks=[[1, 1], [0, 0], [1, 1]],
        exclude_from_baseline=[False, True, False],
        exception_types=[None, AGENT_TIMEOUT_ERROR, None],
        error_identities=[None, timeout, None],
        reward_shaping_loop_family_hits=[False, False, True],
    )
    # The excluded rollout's verdict does not count toward its group's.
    passed = _group("b", [1.0, 1.0, 0.0], exclude_from_baseline=[False, False, True])
    failed = _group("c", [0.0, 0.0])
    groups, facts = zip(mixed, passed, failed, strict=True)
    consumed = consumed_fates(groups, facts, run=RUN, consume_step=6)
    rows = {row.rollout_id: row for row in consumed.rows}

    assert (rows["a0"].fate, rows["a0"].fate_reason, rows["a0"].lag) == (Fate.TRAINED, None, 2)
    assert (rows["a1"].fate, rows["a1"].fate_reason, rows["a1"].timeout_kind) == (
        Fate.DROPPED,
        FateReason.TIMEOUT,
        TimeoutKind.MODEL_TURN,
    )
    assert (rows["a1"].loss_tokens, rows["a1"].masked_tokens) == (0, 2)
    assert (rows["a0"].group_reward_min, rows["a0"].group_reward_max) == (0.0, 1.0)
    assert rows["a2"].loop_hits == ["loop_family"] and rows["a0"].loop_hits == []
    assert (
        consumed.no_signal_reasons
        == (FateReason.ALL_EQUAL,) * 3 + (FateReason.ALL_PASS,) * 3 + (FateReason.ALL_FAIL,) * 2
    )


def test_step_records_take_signal_from_finalized_advantages():
    groups, facts = zip(
        _group("a", [1.0, 0.0]),
        # Rewards that differ below FP32 resolution give the FP32 estimator zero advantages.
        _group("b", [1.0, 1.0 + 1e-9]),
        # Loop credit gives one rollout of an equal-reward group a nonzero advantage.
        _group("c", [0.0, 0.0]),
        strict=True,
    )
    consumed = consumed_fates(groups, facts, run=RUN, consume_step=6)
    advantages = {"a": (1.0, -1.0), "b": (0.0, 0.0), "c": (0.0, -0.1)}
    rollouts = [_scored(group, [-1.0, -1.0], advantage=value) for group in "abc" for value in advantages[group]]
    rows, _, health = step_records(consumed, [], rollouts, run=RUN, bounds=BOUNDS, totals=TOTALS)

    fates = {row.rollout_id: (row.fate, row.fate_reason) for row in rows}
    assert fates == {
        "a0": (Fate.TRAINED, None),
        "a1": (Fate.TRAINED, None),
        "b0": (Fate.NO_SIGNAL, FateReason.ALL_PASS),
        "b1": (Fate.NO_SIGNAL, FateReason.ALL_PASS),
        "c0": (Fate.TRAINED, None),
        "c1": (Fate.TRAINED, None),
    }
    assert (health.trained_rollouts, health.trained_loss_tokens) == (4, 8)


def test_step_records_count_the_learners_truncations_and_trace_them():
    group, facts = _group("a", [1.0, 0.0, 1.0])
    consumed = consumed_fates([group], [facts], run=RUN, consume_step=6)
    rollouts = [
        # The second token scores 1.5 nats above the sampler, and the update truncated its weight.
        _scored("a", [-1.0, 0.5], truncated=[False, True]),
        # Scoring 2 nats below the sampler leaves the one-sided cap untouched.
        _scored("a", [-1.0, -3.0], advantage=-1.0),
        _scored("a", [-1.0, -1.0]),
    ]
    rows, traces, health = step_records(consumed, [], rollouts, run=RUN, bounds=BOUNDS, totals=TOTALS)

    assert rows[0].log_ratio_abs_max == pytest.approx(1.5) and rows[0].log_ratio_mean == pytest.approx(0.75)
    assert rows[1].log_ratio_abs_max == pytest.approx(2.0)
    assert [row.tis_truncated_tokens for row in rows] == [1, 0, 0]
    assert rows[0].nonfinite_tokens == 0
    assert health.tis_truncated_fraction == pytest.approx(1 / 6)
    flags = {trace.rollout_id: trace.flags for trace in traces}
    assert TraceFlag.OUTSIDE_CAP in flags["a0"]
    assert TraceFlag.OUTSIDE_CAP not in flags.get("a1", [])


def test_trace_flags_cap_nonfinite_and_truncated_rollouts():
    count, length = 2 * TRACE_CAP + 6, 2 * TRACE_CAP + 6
    group, facts = _group(
        "a",
        [float(index % 2) for index in range(count)],
        response_ids=[[2] * length] * count,
        loss_masks=[[1] * length] * count,
    )
    consumed = consumed_fates([group], [facts], run=RUN, consume_step=6)
    half = count // 2
    rollouts = []
    for index in range(count):
        trainer = [-1.0] * length
        truncated = [False] * length
        if index < half:
            # Rollout i first turns nonfinite at token half - 1 - i.
            trainer[half - 1 - index] = math.nan
        else:
            # Rollout i truncates i - half + 1 tokens.
            truncated[: index - half + 1] = [True] * (index - half + 1)
        rollouts.append(_scored("a", trainer, truncated=truncated))
    _, traces, _ = step_records(consumed, [], rollouts, run=RUN, bounds=BOUNDS, totals=TOTALS)

    flags = {trace.rollout_id: trace.flags for trace in traces}
    nonfinite = {uid for uid, values in flags.items() if TraceFlag.NONFINITE in values}
    outside = {uid for uid, values in flags.items() if TraceFlag.OUTSIDE_CAP in values}
    # The rollouts that turn nonfinite earliest, and those with the most truncated tokens.
    assert nonfinite == {f"a{index}" for index in range(half - TRACE_CAP, half)}
    assert outside == {f"a{index}" for index in range(count - TRACE_CAP, count)}
    traced = {trace.rollout_id: trace for trace in traces}
    assert traced[f"a{half - 1}"].nonfinite_field[0] == "trainer_logprob"
    assert traced[f"a{half - 1}"].trainer_logprob[1] == -1.0


def test_rejected_update_drops_trained_rollouts_and_records_health_without_fates():
    group, facts = _group("a", [1.0, 0.0])
    consumed = consumed_fates([group], [facts], run=RUN, consume_step=6)
    rollouts = [_scored("a", [-1.0, math.nan], decided=False), _scored("a", [-1.0, -1.0], decided=False)]
    rejected = TOTALS._replace(loss=math.nan, grad_norm=math.nan, nonfinite_grad=3, rejected=True)
    rows, _, health = step_records(consumed, [], rollouts, run=RUN, bounds=BOUNDS, totals=rejected)

    assert {(row.fate, row.fate_reason) for row in rows} == {(Fate.DROPPED, FateReason.NONFINITE)}
    assert rows[0].first_nonfinite_token == 1 and rows[1].tis_truncated_tokens is None
    assert (health.trained_rollouts, health.tis_truncated_fraction) == (0, None)
    assert (health.nonfinite.trainer_logprob, health.nonfinite.grad) == (1, 3)

    # Without archived rollout IDs a step has no consumed fates, and still records its health.
    rows, traces, unkeyed = step_records(None, [], rollouts, run=RUN, bounds=BOUNDS, totals=rejected)
    assert (rows, traces, unkeyed) == ([], [], health)


def test_dynamic_sampling_discards_are_named():
    summary = TrajectorySummary(
        uid="a",
        row_index=0,
        rollout_id="a0",
        task_id=None,
        source=None,
        exception_type=None,
        failure_category=None,
        failure_operation=None,
        grade_reason=None,
        grade_reason_truncated=False,
        grade_status=None,
        verifier_status=None,
        stop_reason="stop",
        has_loss_tokens=True,
        baseline_eligible=True,
        is_last_step=True,
        response_tokens=2,
    )
    discarded = GroupDisposition(
        uid="a",
        disposition="insufficient_reward_spread",
        tokens=2,
        dwell_seconds=None,
        source=None,
        family=None,
        batch_id=3,
        policy_step=3,
        trajectory_count=1,
        primary_rejection=None,
        masked_reasons=(),
        trajectories=(summary,),
    )
    (row,) = rejected_fates([discarded], run=RUN)
    assert (row.fate, row.fate_reason) == (Fate.DROPPED, FateReason.DYNAMIC_SAMPLING)


def test_writer_never_holds_up_a_step_and_survives_a_failed_write(tmp_path):
    def records(step):
        return step_records(None, [], [_scored("a", [-1.0])], run=RUN, bounds=BOUNDS, totals=TOTALS._replace(step=step))

    def failing():
        raise ValueError("unwritable")

    release = threading.Event()

    def hanging():
        # Bounded, so that a writer that blocks the step fails the test instead of hanging it.
        release.wait(timeout=10)
        return records(1)

    warnings = []
    sink = logger.add(lambda message: warnings.append(message.record["message"]), level="WARNING")
    try:
        with DataStore.open(run_records_root(str(tmp_path))) as store:
            writer = DiagnosticsWriter(RecordsTarget(store, "run", "attempt", None))
            assert writer.submit(1, hanging)
            # The next step's records are skipped at once while the previous write hangs.
            assert not writer.submit(2, lambda: records(2))
            assert not writer.wait(0.05)
            release.set()
            assert writer.wait(10)
            assert writer.submit(3, failing) and writer.wait(10)
            assert writer.submit(4, lambda: records(4)) and writer.wait(10)
    finally:
        logger.remove(sink)

    assert [row.step for row in read_update_health(str(tmp_path), attempt_id="attempt")] == [1, 4]
    assert any("skipped step 2" in message for message in warnings)
    assert any("failed at step 3" in message for message in warnings)


def test_no_variance_groups_ignore_excluded_rewards_and_count_any_spread_as_signal():
    rewards = [1.0, 1.0, 0.0, 0.5, 0.5 + 1e-6, 2.0]
    batch = TrainingInputBatch(
        {
            "rewards": torch.tensor(rewards)[:, None],
            "advantages": torch.zeros((6, 1)),
            "response_mask": torch.ones((6, 1)),
        }
    )
    batch.metadata = {
        "uids": ["a", "a", "a", "b", "b", "c"],
        "exclude_from_baseline": np.array([False, False, True, False, False, False]),
        "avg_response_length": 1.0,
    }
    metrics = advantage_metrics(batch, step_wise=False)
    # Only group a has no variance: b has a nonzero spread and c a single reward.
    assert metrics["reward/no_variance_groups"] == 1
    assert metrics["reward/zero_std_group_fraction"] == pytest.approx(1 / 3)
