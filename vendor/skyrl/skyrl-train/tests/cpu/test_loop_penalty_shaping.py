# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the outcome-gated ``loop.penalty`` and gated ``non_termination``."""

import pytest

from skyrl_train.rollouts.task_projections import action_identities
from skyrl_train.trajectory_runners.trajectory_reward_shaping import shape_trajectory_rewards
from skyrl_train.trajectory_runners.types import TrajectoryBatch

PERIODIC_RUN_TOKENS = [31, 32, 33, 34] * 4 + [35, 36, 37, 38]


def make_batch(rows, *, action_identities=None, stop_reasons=None) -> TrajectoryBatch:
    """One TrajectoryBatch whose rows share single-turn responses."""
    count = len(rows)
    if action_identities is None:
        # Distinct turns: the action rules stay silent so token-rule tests isolate their trigger.
        action_identities = [["turn one", "turn two", "turn three", "turn four"]] * count
    batch = {
        "prompt_token_ids": [[1] for _ in range(count)],
        "response_ids": [[10, 11, 12] for _ in range(count)],
        "rewards": [float(value) for value in rows],
        "loss_masks": [[1, 1, 1] for _ in range(count)],
        "verification_results": [None] * count,
        "evidence_messages": [None] * count,
        "stop_reasons": stop_reasons or ["stop"] * count,
        "error_treatments": [None] * count,
        "exception_types": [None] * count,
        "server_errors": [None] * count,
        "rollout_metrics": {},
        "reward_shaping_components": None,
        "reward_shaping_loop_spans": None,
        "loop_advantages": None,
        "reward_shaping_versions": None,
        "unshaped_rewards": None,
        "action_identities": action_identities,
    }
    return batch


LOOP_IDENTITIES = [["same command batch"] * 3]
CYCLE_IDENTITIES = [["read config", "restart service", "read config", "restart service"]]


def base_config(**overrides):
    config = {
        "enabled": True,
        "loop": {
            "max_period_tokens": 16,
            "tail_tokens": 64,
            "minimum_occurrences": 4,
            "penalty": 1.0,
        },
        "non_termination": {"penalty": 1.0},
    }
    config["loop"].update(overrides.get("loop", {}))
    config["non_termination"].update(overrides.get("non_termination", {}))
    return config


def test_loop_penalty_charges_failed_near_duplicate_row():
    batch = make_batch([0], action_identities=LOOP_IDENTITIES)
    shape_trajectory_rewards(batch, base_config())
    components = batch["reward_shaping_components"][0]
    assert components["loop"] == -1.0
    assert batch["rewards"][0] == -1.0
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_penalty_incidence"] == 1.0
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0


def test_wait_only_polls_never_fire_the_family():
    # A failed trajectory that started a long job and waited on it: every wait-only
    # turn — empty keystrokes, Enter-only, a typed sleep — canonicalizes to the
    # same wait-only form, so the projection must drop those turns before the
    # chain rule sees them.
    messages = [
        {"role": "assistant", "content": '{"commands": [{"keystrokes": "make -j8\\n"}]}'},
        {"role": "user", "content": "still building"},
        {"role": "assistant", "content": '{"commands": [{"keystrokes": ""}]}'},
        {"role": "user", "content": "still building"},
        {"role": "assistant", "content": '{"commands": [{"keystrokes": "sleep 30\\n"}]}'},
        {"role": "user", "content": "still building"},
        {"role": "assistant", "content": '{"commands": [{"keystrokes": "\\n"}]}'},
    ]
    identities = action_identities(messages)
    assert identities == ["terminus\x1emake -j8"], "wait-only turns must be omitted"
    batch = make_batch([0], action_identities=[identities])
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == 0.0
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_family_incidence"] == 0.0


def test_loop_penalty_never_charges_a_passing_row():
    batch = make_batch([1.0], action_identities=LOOP_IDENTITIES)
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == 0.0
    assert batch["rewards"][0] == 1.0


def test_ngram_degeneration_fires_without_action_help():
    batch = make_batch([0])
    batch["response_ids"] = [[1, 2, 3, 4, 5, 6, 7, 8] * 12]
    batch["loss_masks"] = [[1] * 96]
    shape_trajectory_rewards(batch, base_config(loop={"periodic_max_period_tokens": 4}))
    assert batch["reward_shaping_components"][0]["loop"] == -1.0


def test_cycle_fires_on_abab_identities():
    batch = make_batch([0], action_identities=CYCLE_IDENTITIES)
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == -1.0


def test_missing_action_identities_raise_when_penalty_configured():
    batch = make_batch([0])
    del batch["action_identities"]
    with pytest.raises(ValueError, match="action_identities"):
        shape_trajectory_rewards(batch, base_config())


def test_absent_action_identities_are_fine_when_penalty_is_zero():
    config = base_config()
    config["loop"]["penalty"] = 0.0
    batch = make_batch([0])
    del batch["action_identities"]
    shape_trajectory_rewards(batch, config)
    assert batch["reward_shaping_components"][0]["loop"] == 0.0


def test_non_termination_charges_a_failed_timeout():
    batch = make_batch([0], stop_reasons=["total_turn_timeout"])
    batch["response_ids"] = [list(range(96))]
    batch["loss_masks"] = [[1] * 96]
    shape_trajectory_rewards(batch, base_config())
    components = batch["reward_shaping_components"][0]
    assert components["non_termination"] == -1.0
    assert components["loop"] == 0.0
    assert batch["reward_shaping_loop_family_hits"] == [False]
    assert batch["rewards"][0] == -1.0


def test_non_termination_gate_spares_a_passing_timeout():
    batch = make_batch([1.0], stop_reasons=["total_turn_timeout"])
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["non_termination"] == 0.0
    assert batch["rewards"][0] == 1.0


def test_timeout_and_loop_cap_at_one_negative_point():
    batch = make_batch([0], action_identities=LOOP_IDENTITIES, stop_reasons=["total_turn_timeout"])
    shape_trajectory_rewards(batch, base_config())
    components = batch["reward_shaping_components"][0]
    assert components["non_termination"] == -1.0
    assert components["loop"] == 0.0
    assert batch["rewards"][0] == -1.0


def test_baseline_excluded_row_skips_loop_and_timeout():
    batch = make_batch([0], action_identities=LOOP_IDENTITIES, stop_reasons=["total_turn_timeout"])
    batch["exclude_from_baseline"] = [True]
    shape_trajectory_rewards(batch, base_config())
    components = batch["reward_shaping_components"][0]
    assert components["loop"] == 0.0
    assert components["non_termination"] == 0.0
    assert batch["reward_shaping_loop_family_hits"] == [False]
    assert batch["rewards"][0] == 0.0


def test_metrics_carry_loop_and_pass_fp_keys():
    batch = make_batch([0, 1.0], action_identities=[LOOP_IDENTITIES[0], LOOP_IDENTITIES[0]], stop_reasons=["stop", "stop"])
    shape_trajectory_rewards(batch, base_config())
    metrics = batch["rollout_metrics"]
    assert metrics["generate/reward_shaping/loop_penalty_mean"] == -0.5
    assert metrics["generate/reward_shaping/loop_penalty_incidence"] == 0.5
    assert metrics["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0
    assert metrics["generate/reward_shaping/non_termination_pass_fp"] == 0.0


def test_disabled_shaping_leaves_rewards_untouched():
    batch = make_batch([0], action_identities=LOOP_IDENTITIES, stop_reasons=["total_turn_timeout"])
    shape_trajectory_rewards(batch, {"enabled": False})
    assert batch["rewards"][0] == 0.0
    assert batch.get("unshaped_rewards") is None


def test_periodic_run_fail_is_penalized():
    batch = make_batch([0])
    batch["response_ids"] = [PERIODIC_RUN_TOKENS]
    batch["loss_masks"] = [[1] * len(PERIODIC_RUN_TOKENS)]
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == -1.0
    assert batch["rewards"][0] == -1.0
    metrics = batch["rollout_metrics"]
    assert metrics["generate/reward_shaping/loop_penalty_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0
    assert metrics["generate/reward_shaping/loop_family_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_family_incidence_failed"] == 1.0


def test_periodic_run_pass_is_not_charged():
    batch = make_batch([1.0])
    batch["response_ids"] = [PERIODIC_RUN_TOKENS]
    batch["loss_masks"] = [[1] * len(PERIODIC_RUN_TOKENS)]
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == 0.0
    assert batch["rewards"][0] == 1.0
    metrics = batch["rollout_metrics"]
    assert metrics["generate/reward_shaping/loop_family_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_penalty_incidence"] == 0.0
    assert metrics["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0


def test_periodic_run_in_replayed_history_is_not_detected():
    history = PERIODIC_RUN_TOKENS
    live = [101, 102, 103, 104, 105, 106, 107, 108]
    batch = make_batch([0])
    batch["response_ids"] = [history + live]
    batch["loss_masks"] = [[0] * len(history) + [1] * len(live)]
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == 0.0
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_family_incidence"] == 0.0


def test_family_periodic_window_is_independent_of_token_credit_window():
    # The family's periodic-run rule reads its own periodic_* fields, so a
    # narrow token-credit tail must not shrink what the family can see.
    batch = make_batch([0])
    batch["response_ids"] = [PERIODIC_RUN_TOKENS]
    batch["loss_masks"] = [[1] * len(PERIODIC_RUN_TOKENS)]
    narrow = base_config(loop={"tail_tokens": 8, "max_period_tokens": 2})
    shape_trajectory_rewards(batch, narrow)
    assert batch["reward_shaping_components"][0]["loop"] == -1.0
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_family_incidence"] == 1.0


def test_loop_family_diagnostic_logs_separately_from_penalized_rate():
    batch = make_batch([0, 1.0], stop_reasons=["stop", "stop"])
    tokens = PERIODIC_RUN_TOKENS
    batch["response_ids"] = [tokens, tokens]
    batch["loss_masks"] = [[1] * len(tokens), [1] * len(tokens)]
    shape_trajectory_rewards(batch, base_config())
    metrics = batch["rollout_metrics"]
    assert metrics["generate/reward_shaping/loop_family_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_family_incidence_failed"] == 0.5
    assert metrics["generate/reward_shaping/loop_penalty_incidence"] == 0.5
    assert metrics["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0
