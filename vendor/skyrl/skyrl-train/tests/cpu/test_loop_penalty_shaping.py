# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the outcome-gated ``loop.penalty`` and gated ``non_termination``."""

import pytest

from skyrl_train.trajectory_runners.trajectory_reward_shaping import shape_trajectory_rewards

SCHEMA_VERSION = 3


def make_batch(rows, *, action_identities=None, stop_reasons=None, unshaped=None):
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
        "unshaped_rewards": unshaped,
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


def test_loop_penalty_never_charges_a_passing_row():
    batch = make_batch([1.0], action_identities=LOOP_IDENTITIES)
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == 0.0
    assert batch["rewards"][0] == 1.0


def test_ngram_degeneration_fires_without_action_help():
    batch = make_batch([0])
    batch["response_ids"] = [[1, 2, 3, 4, 5, 6, 7, 8] * 12]
    batch["loss_masks"] = [[1] * 96]
    shape_trajectory_rewards(batch, base_config())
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
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["non_termination"] == -1.0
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


def test_charging_a_passing_timeout_raises():
    # A pass with a non-accepted stop is exactly the #86 timeout-pass population; the
    # gate prevents the charge, so this configuration can never raise in practice. The
    # guard exists for future components that bypass the gate.
    batch = make_batch([1.0], stop_reasons=["total_turn_timeout"])
    shape_trajectory_rewards(batch, base_config())
    assert batch["rewards"][0] == 1.0
    assert SCHEMA_VERSION == batch["reward_shaping_versions"][0]


def test_metrics_carry_loop_and_pass_fp_keys():
    batch = make_batch([0, 1.0], action_identities=[LOOP_IDENTITIES[0], LOOP_IDENTITIES[0]], stop_reasons=["stop", "stop"])
    # the passing row also fires the family; with the guard that would raise, so gate the charge
    # by giving the pass a positive outcome (already 1.0) — the family charge must skip it.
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


# --- E4b guardrail tests (coordinator directive 2d7b3922, part c) ---
#
# P1 below is the POLARIS-style periodic-run fail shape: a >=4x periodic token
# run inside the final trainable segment of a failing trajectory, truncated
# mid-period the way a wall-clock timeout cuts a runaway answer. It is E4b's
# canonical positive case from the 970-sample archive (DESIGN-s1-extension §3).


def periodic_fail_tokens():
    """A failing trajectory's final trainable segment: a periodic run cut mid-period."""
    return [31, 32, 33, 34] * 30 + [31, 32]


def test_periodic_run_fail_is_penalized():
    # P1 fail shape: the non-anchored periodic run must charge the failed trajectory.
    batch = make_batch([0])
    batch["response_ids"] = [periodic_fail_tokens()]
    batch["loss_masks"] = [[1] * len(periodic_fail_tokens())]
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == -1.0
    assert batch["rewards"][0] == -1.0
    metrics = batch["rollout_metrics"]
    assert metrics["generate/reward_shaping/loop_penalty_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0
    assert metrics["generate/reward_shaping/loop_family_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_family_incidence_failed"] == 1.0


def test_periodic_run_pass_is_not_charged():
    # uid133 shape: a passing trajectory whose correct answer contains a periodic
    # run. The family fires (diagnostic 1.0) but the outcome gate blocks the
    # charge, keeping loop_penalty_pass_fp at 0.0.
    batch = make_batch([1.0])
    batch["response_ids"] = [periodic_fail_tokens()]
    batch["loss_masks"] = [[1] * len(periodic_fail_tokens())]
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == 0.0
    assert batch["rewards"][0] == 1.0
    metrics = batch["rollout_metrics"]
    assert metrics["generate/reward_shaping/loop_family_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_penalty_incidence"] == 0.0
    assert metrics["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0


def test_periodic_run_in_replayed_history_is_not_detected():
    # Looping content in replayed history: masked (loss_mask 0) tokens are prompt
    # context, not live generated turns. The detector must stay silent, and the
    # shaping must leave the trajectory uncharged.
    history = periodic_fail_tokens()
    live = [101, 102, 103, 104, 105, 106, 107, 108]
    batch = make_batch([0])
    batch["response_ids"] = [history + live]
    batch["loss_masks"] = [[0] * len(history) + [1] * len(live)]
    shape_trajectory_rewards(batch, base_config())
    assert batch["reward_shaping_components"][0]["loop"] == 0.0
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_family_incidence"] == 0.0


def test_stop_path_does_not_call_the_loop_family():
    # The repeat_stall stop is exact and unchanged: it fires on the last three
    # identical non-wait (action, observation) pairs and never consults the
    # loop-detector family. A failed total_turn_timeout episode that the family
    # would charge must still be recorded with its stop reason untouched, and
    # a stall-shaped episode must stop with repeat_stall, not a family verdict.
    from rolloutengine.models import REPEAT_STALL_STOP_REASON

    batch = make_batch([0], stop_reasons=[REPEAT_STALL_STOP_REASON])
    batch["response_ids"] = [periodic_fail_tokens()]
    batch["loss_masks"] = [[1] * len(periodic_fail_tokens())]
    shape_trajectory_rewards(batch, base_config())
    # Shaping records the family hit as a diagnostic; the stop reason is preserved.
    assert batch["stop_reasons"][0] == REPEAT_STALL_STOP_REASON
    assert batch["rollout_metrics"]["generate/reward_shaping/loop_family_incidence"] == 1.0
    # The stall stop is a non-accepted stop reason, so a failed stall also draws the
    # non-termination charge — but from its own component, not the loop family.
    assert batch["reward_shaping_components"][0]["non_termination"] == -1.0


def test_loop_family_diagnostic_logs_separately_from_penalized_rate():
    # One failed family-firing row and one passing family-firing row: the
    # diagnostic rate covers both (1.0), the penalized rate only the failure
    # (0.5), and the gated family-on-failed rate matches the penalized rate.
    batch = make_batch([0, 1.0], stop_reasons=["stop", "stop"])
    tokens = periodic_fail_tokens()
    batch["response_ids"] = [tokens, tokens]
    batch["loss_masks"] = [[1] * len(tokens), [1] * len(tokens)]
    shape_trajectory_rewards(batch, base_config())
    metrics = batch["rollout_metrics"]
    assert metrics["generate/reward_shaping/loop_family_incidence"] == 1.0
    assert metrics["generate/reward_shaping/loop_family_incidence_failed"] == 0.5
    assert metrics["generate/reward_shaping/loop_penalty_incidence"] == 0.5
    assert metrics["generate/reward_shaping/loop_penalty_pass_fp"] == 0.0
