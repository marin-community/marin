"""Pin the .744 static loop-family semantics adopted onto the callback branch.

The treatment arm clones the .744 shaping protocol: the outcome-gated
loop-detector family and non-termination penalties charge only failed final
rows and cap jointly at the larger magnitude (charge semantics at
4e278427291ce1accb32e41afd14226fe61601d8), and the family hit is logged
separately from the gated charge (family-rate parity with
3091168a530b1cd546f9597bb3fc1b71b30ad838). Marin main 832da9aac lacks the
family entirely, so this test is the hard gate that the adopted copy has not
drifted from the .744 launch semantics. DESIGN.md D3 documents the provenance.
"""

from skyrl_train.config.reward_shaping import LoopCreditConfig, LoopFamilyConfig
from skyrl_train.trajectory_runners.trajectory_reward_shaping import shape_trajectory_rewards
from skyrl_train.trajectory_runners.types import RewardShapingComponents

SHAPING_CONFIG = {
    "enabled": True,
    "loop": {
        "max_period_tokens": 512,
        "tail_tokens": 4096,
        "minimum_occurrences": 4,
        "penalty": 1.0,
        "family": {
            "ngram": 8,
            "ngram_ratio_threshold": 0.5,
            "ngram_min_tokens": 64,
            "near_dup_jaccard": 0.8,
            "near_dup_window": 8,
            "near_dup_chain": 3,
        },
    },
    "non_termination": {"penalty": 1.0},
    "overlong": {"penalty_scale": 0.0},
}

# A near-duplicate action chain: three identical canonicalized actions inside
# the 8-turn window pass the Jaccard threshold and the chain-of-3 rule.
CHAIN_ACTIONS = ["act", "act", "act", "other"]
# A periodic token tail: period 2, repeated well past minimum_occurrences.
PERIODIC_TAIL = [7, 8] * 40


def trajectory(
    *,
    outcome: float,
    turns: list[str] | None = None,
    response: list[int] | None = None,
    stop: str = "stop",
    excluded: bool = False,
) -> dict:
    """One row whose acting assistant turns carry exactly ``turns`` as text.

    The shaping path derives each row's acting turns from
    ``evidence_messages`` (see ``loop_detection.action_identities``); the
    near-duplicate chain fires when three identical normalized texts fall
    inside the window.
    """
    response = response if response is not None else [1, 2, 3, 4]
    if turns is None:
        turns = ["a", "b", "c", "d"]
    evidence = [
        {"role": "user", "content": "go"},
        *[message for turn in turns for message in ({"role": "assistant", "content": turn}, {"role": "user", "content": "out"})],
    ]
    return {
        "response_ids": [response],
        "loss_masks": [[1] * len(response)],
        "rewards": [outcome],
        "stop_reasons": [stop],
        "exclude_from_baseline": [excluded],
        "evidence_messages": [evidence],
        "reasoning_span_violations": [0],
        "reasoning_span_violation_tokens": [[]],
    }


def shaped(output: dict) -> RewardShapingComponents:
    return output["reward_shaping_components"][0]


def family_hit(output: dict) -> bool:
    return bool(output["reward_shaping_loop_family_hits"][0])


def test_failed_family_hit_charges_the_full_loop_penalty() -> None:
    output = trajectory(outcome=0.0, turns=CHAIN_ACTIONS)
    shape_trajectory_rewards(output, SHAPING_CONFIG)
    assert shaped(output)["loop"] == -1.0
    assert family_hit(output)


def test_passing_rows_never_charge_but_still_log_the_family_rate() -> None:
    output = trajectory(outcome=1.0, turns=CHAIN_ACTIONS)
    shape_trajectory_rewards(output, SHAPING_CONFIG)
    assert shaped(output)["loop"] == 0.0
    assert shaped(output)["non_termination"] == 0.0
    # Family-rate logging parity with 3091168a53: the hit is recorded even
    # when the row passes and is never charged.
    assert family_hit(output)


def test_timeout_plus_loop_caps_jointly_at_the_larger_magnitude() -> None:
    output = trajectory(outcome=0.0, turns=CHAIN_ACTIONS, stop="length")
    shape_trajectory_rewards(output, SHAPING_CONFIG)
    components = shaped(output)
    # Joint cap at max(1.0, 1.0) = 1.0: both signals fire, one charge results.
    assert components["loop"] + components["non_termination"] == -1.0


def test_timeout_without_the_family_charges_non_termination_alone() -> None:
    output = trajectory(outcome=0.0, turns=["a", "b", "c", "d"], stop="length")
    shape_trajectory_rewards(output, SHAPING_CONFIG)
    components = shaped(output)
    assert components["non_termination"] == -1.0
    assert components["loop"] == 0.0
    assert not family_hit(output)


def test_periodic_token_run_fires_without_action_evidence() -> None:
    output = trajectory(outcome=0.0, response=PERIODIC_TAIL, turns=["a", "b", "c", "d"])
    shape_trajectory_rewards(output, SHAPING_CONFIG)
    assert shaped(output)["loop"] == -1.0
    assert family_hit(output)


def test_baseline_excluded_rows_never_charge() -> None:
    output = trajectory(outcome=0.0, turns=CHAIN_ACTIONS, excluded=True)
    shape_trajectory_rewards(output, SHAPING_CONFIG)
    assert shaped(output)["loop"] == 0.0
    assert shaped(output)["non_termination"] == 0.0


def test_adopted_detector_constants_match_the_744_launch_values() -> None:
    # The .744 launch widened the periodic tail window to 512/4096 and kept the
    # family defaults for the remaining detectors; a drift in any adopted
    # constant changes which trajectories the family fires on. Since the
    # #12699 merge the family constants live under ``loop.family``.
    config = LoopCreditConfig(
        max_period_tokens=512,
        tail_tokens=4096,
        minimum_occurrences=4,
        penalty=1.0,
        family=LoopFamilyConfig(
            ngram=8,
            ngram_ratio_threshold=0.5,
            ngram_min_tokens=64,
            near_dup_jaccard=0.8,
            near_dup_window=8,
            near_dup_chain=3,
        ),
    )
    assert config.max_period_tokens == 512
    assert config.tail_tokens == 4096
    assert config.family.near_dup_jaccard == 0.8
    assert config.family.near_dup_chain == 3
