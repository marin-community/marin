# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

from finestore.rl.run_diagnostics import (
    Fate,
    FateReason,
    NonfiniteCounts,
    NonfiniteField,
    RolloutFateRow,
    TimeoutKind,
    TokenTraceRow,
    TraceFlag,
    UpdateHealthRow,
    iter_token_traces,
    read_rollout_fates,
    read_update_health,
    register_diagnostic_tables,
    write_run_diagnostics,
)
from finestore.rl.run_records import run_records_root
from finestore.store import DataStore


def _fate(rollout_id: str, **fields) -> RolloutFateRow:
    values = dict(
        attempt_id="attempt",
        run_id="run",
        execution_uid=None,
        rollout_id=rollout_id,
        prompt_uid="prompt",
        task_id="task",
        source="fixture",
        family="math",
        lease_policy_step=3,
        consume_step=5,
        lag=2,
        response_policy_step_min=3,
        response_policy_step_max=4,
        fate=Fate.TRAINED,
        fate_reason=None,
        stop_reason="stop",
        timeout_kind=None,
        failure_category=None,
        failure_exception_type=None,
        failure_operation=None,
        reward_raw=1.0,
        reward_shaped=0.5,
        group_size=2,
        group_reward_min=0.0,
        group_reward_max=0.5,
        group_reward_std=0.25,
        response_tokens=3,
        loss_tokens=2,
        masked_tokens=1,
        turns=1,
        loop_hits=[],
    )
    return RolloutFateRow(**(values | fields))


def test_diagnostics_round_trip_and_supersede_by_key(tmp_path):
    export = str(tmp_path)
    nonfinite = _fate(
        "r0",
        fate=Fate.DROPPED,
        fate_reason=FateReason.NONFINITE,
        loop_hits=["loop_family"],
        nonfinite_tokens=1,
        first_nonfinite_token=2,
        first_nonfinite_field=NonfiniteField.TRAINER_LOGPROB,
    )
    rejected = _fate(
        "r1",
        consume_step=None,
        lag=None,
        fate=Fate.DROPPED,
        fate_reason=FateReason.TIMEOUT,
        timeout_kind=TimeoutKind.TOTAL_TURN,
        loss_tokens=None,
        masked_tokens=None,
        turns=None,
    )
    trace = TokenTraceRow(
        attempt_id="attempt",
        rollout_id="r0",
        consume_step=5,
        flags=[TraceFlag.NONFINITE, TraceFlag.SAMPLE],
        token_ids=[4, 5, 6],
        turn_index=[0, 0, 1],
        behavior_logprob=[-1.0, 0.0, -2.0],
        trainer_logprob=[-1.0, None, math.nan],
        advantage=[0.0, 0.0, 0.0],
        loss_mask=[1.0, 0.0, 1.0],
        nonfinite_field=[None, None, NonfiniteField.TRAINER_LOGPROB],
    )
    health = UpdateHealthRow(
        attempt_id="attempt",
        step=5,
        loss=math.nan,
        raw_grad_norm=0.7,
        skipped=False,
        skip_reason=None,
        grad_clip_threshold=None,
        grad_clipped=False,
        tis_truncated_fraction=0.5,
        clip_low_fraction=0.0,
        clip_high_fraction=0.0,
        entropy=2.3,
        nonfinite=NonfiniteCounts(trainer_logprob=1, loss=1, grad=7),
        trained_rollouts=0,
        trained_loss_tokens=0,
    )
    assert read_rollout_fates(export, attempt_id="attempt") == []
    assert list(iter_token_traces(export, attempt_id="attempt")) == []
    assert read_update_health(export, attempt_id="attempt") == []

    with DataStore.open(run_records_root(export)) as store:
        register_diagnostic_tables(store)
        write_run_diagnostics(store, fates=[nonfinite], traces=[trace], health=health)
        # A rewrite of the same attempt and rollout or step replaces the earlier row.
        write_run_diagnostics(
            store, fates=[rejected, nonfinite.model_copy(update={"family": "code"})], traces=[], health=health
        )

    fates = {row.rollout_id: row for row in read_rollout_fates(export, attempt_id="attempt")}
    assert fates["r0"] == nonfinite.model_copy(update={"family": "code"})
    assert fates["r1"] == rejected
    assert read_rollout_fates(export, attempt_id="attempt", consume_step=5) == [fates["r0"]]
    assert read_rollout_fates(export, attempt_id="other") == []

    (stored,) = iter_token_traces(export, attempt_id="attempt", consume_step=5)
    assert stored.trainer_logprob[:2] == [-1.0, None] and math.isnan(stored.trainer_logprob[2])
    assert stored.model_dump(exclude={"trainer_logprob"}) == trace.model_dump(exclude={"trainer_logprob"})

    (stored_health,) = read_update_health(export, attempt_id="attempt")
    assert math.isnan(stored_health.loss)
    assert stored_health.model_dump(exclude={"loss"}) == health.model_dump(exclude={"loss"})
