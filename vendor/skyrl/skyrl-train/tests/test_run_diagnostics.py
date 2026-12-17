import math

import numpy as np
import pytest
import torch
from finestore.rl.run_diagnostics import Fate, FateReason, TimeoutKind, TraceFlag
from rigging.task_errors import AGENT_TIMEOUT_ERROR, ErrorIdentity
from skyrl_train.batch_metrics import advantage_metrics
from skyrl_train.rollouts.buffer import RolloutGroup, RowFacts
from skyrl_train.run_diagnostics import (
    OUTSIDE_CAP_TRACES,
    TOP_RATIO_TRACES,
    GradNormWindow,
    RatioBounds,
    ScoredRollout,
    consumed_fates,
    step_records,
    trace_flags,
)
from skyrl_train.training_batch import TrainingInputBatch
from skyrl_train.utils.tracking import RecordsTarget

RUN = RecordsTarget("unused", "run", "attempt", "execution")
BOUNDS = RatioBounds(tis_cap=2.0, clip_low=0.8, clip_high=1.2, mask_band_low=None, mask_band_high=None)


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


def test_consumed_fates_name_each_rollouts_failure_and_its_groups_signal():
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
    passed = _group("b", [1.0, 1.0])
    failed = _group("c", [0.0, 0.0])
    # Equal baseline-eligible rewards carry no signal whatever the excluded rollout scored.
    equal = _group("d", [1.0, 1.0, 0.0], exclude_from_baseline=[False, False, True])
    groups, facts = zip(mixed, passed, failed, equal, strict=True)
    rows = {row.rollout_id: row for row in consumed_fates(groups, facts, run=RUN, consume_step=6)}

    assert (rows["a0"].fate, rows["a0"].fate_reason, rows["a0"].lag) == (Fate.TRAINED, None, 2)
    assert (rows["a1"].fate, rows["a1"].fate_reason, rows["a1"].timeout_kind) == (
        Fate.DROPPED,
        FateReason.TIMEOUT,
        TimeoutKind.MODEL_TURN,
    )
    assert (rows["a1"].loss_tokens, rows["a1"].masked_tokens) == (0, 2)
    assert (rows["a0"].group_reward_min, rows["a0"].group_reward_max) == (0.0, 1.0)
    assert rows["a2"].loop_hits == ["loop_family"] and rows["a0"].loop_hits == []
    assert {rows[uid].fate_reason for uid in ("b0", "b1")} == {FateReason.ALL_PASS}
    assert {rows[uid].fate_reason for uid in ("c0", "c1")} == {FateReason.ALL_FAIL}
    assert {rows[uid].fate for uid in ("b0", "c1", "d2")} == {Fate.NO_SIGNAL}


def _scored(trainer: list[float], *, behavior: list[float] | None = None, advantage: float = 1.0) -> ScoredRollout:
    count = len(trainer)
    return ScoredRollout(
        token_ids=np.arange(count),
        loss_mask=np.ones(count),
        behavior_logprobs=np.asarray(behavior if behavior is not None else [-1.0] * count),
        advantages=np.full(count, advantage),
        trainer_logprobs=np.asarray(trainer, np.float32),
    )


def _step(fates, rollouts):
    return step_records(
        fates,
        rollouts,
        bounds=BOUNDS,
        window=GradNormWindow(),
        loss=0.5,
        grad_norm=1.0,
        entropy=2.0,
        nonfinite_grad=0,
        rejected=False,
    )


def test_step_records_summarize_unclipped_ratios_and_truncation():
    group, facts = _group("a", [1.0, 0.0])
    fates = consumed_fates([group], [facts], run=RUN, consume_step=6)
    # Row a0 scores its second token 1.5 nats above the sampler: beyond the cap of 2 but kept unclipped.
    rollouts = [_scored([-1.0, 0.5]), _scored([-1.0, -1.0])]
    rows, traces, health = _step(fates, rollouts)

    assert rows[0].log_ratio_abs_max == pytest.approx(1.5) and rows[0].log_ratio_mean == pytest.approx(0.75)
    assert (rows[0].tis_truncated_tokens, rows[1].tis_truncated_tokens) == (1, 0)
    assert rows[0].nonfinite_tokens == 0
    assert health.tis_truncated_fraction == pytest.approx(1 / 4)
    assert (health.trained_rollouts, health.trained_loss_tokens) == (2, 4)
    flags = {trace.rollout_id: trace.flags for trace in traces}
    assert TraceFlag.OUTSIDE_CAP in flags["a0"] and TraceFlag.OUTSIDE_CAP not in flags["a1"]


def test_trace_flags_bound_ratio_traces_but_keep_every_nonfinite_rollout():
    count = 60
    group, facts = _group("a", [float(index % 2) for index in range(count)])
    fates = consumed_fates([group], [facts], run=RUN, consume_step=6)
    # Every rollout exceeds the cap, by a distinct amount; the last one also has a nonfinite score.
    rollouts = [_scored([index / 10]) for index in range(count - 1)] + [_scored([math.nan])]
    rows, _, _ = _step(fates, rollouts)
    flags = trace_flags(rows)

    outside = [uid for uid, values in flags.items() if TraceFlag.OUTSIDE_CAP in values]
    top = [uid for uid, values in flags.items() if TraceFlag.TOP_RATIO in values]
    assert len(outside) == OUTSIDE_CAP_TRACES and len(top) == TOP_RATIO_TRACES
    largest = {f"a{index}" for index in range(count - 1 - OUTSIDE_CAP_TRACES, count - 1)}
    assert set(outside) == largest
    assert flags[f"a{count - 1}"][0] is TraceFlag.NONFINITE
    assert len(flags) <= OUTSIDE_CAP_TRACES + 1 + sum(TraceFlag.SAMPLE in values for values in flags.values())


def test_grad_norm_z_scores_spikes_against_the_trailing_window():
    window = GradNormWindow()
    warmup = [window.observe(value) for value in (1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 1.1)]
    assert {stats.z for stats in warmup} == {None}

    spike = window.observe(11.0)
    assert (spike.median, spike.mad) == (pytest.approx(1.0), pytest.approx(0.1))
    assert spike.z == pytest.approx(10.0 / (1.4826 * 0.1))
    # The spike enters the window without moving its median or flagging the next normal step.
    after = window.observe(1.0)
    assert after.median == pytest.approx(1.0) and after.z is not None and abs(after.z) < 1
    size = len(window.history)
    assert window.observe(math.nan).z is None and len(window.history) == size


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
