# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cover the RLOO advantage clamp for equally graded failures."""

import numpy as np
import pytest
import torch

from skyrl_train.group_admission import GroupAdvantageInvariant
from skyrl_train.utils.advantage_estimators import compute_rloo_n_outcome_advantage

INVARIANT = GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=8, minimum_group_size=2)


def run(shaped, unshaped, *, clamp, filter_zero_reward_groups=True):
    shaped = torch.asarray(shaped, dtype=torch.float32)
    rewards = shaped.clone()[:, None]
    mask = torch.ones((len(shaped), 1), dtype=torch.float32)
    index = np.asarray(["g"] * len(shaped))
    config = {"rloo_n_filter_zero_reward_groups": filter_zero_reward_groups}
    kwargs = {"unshaped_outcomes": list(unshaped)} if clamp else {}
    advantages, _ = compute_rloo_n_outcome_advantage(
        token_level_rewards=rewards,
        response_mask=mask,
        index=index,
        group_advantage_invariant=INVARIANT,
        config=config,
        **kwargs,
    )
    return advantages.sum(-1).tolist()


ALL_FAIL_SHAPED = [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_clamp_gives_clean_fails_zero_and_loops_negative():
    advantages = run(ALL_FAIL_SHAPED, [0.0] * 8, clamp=True)
    assert advantages[0] < 0 and advantages[1] < 0, "looping rows must keep negative advantage"
    assert advantages[2:] == [0.0] * 6, "clean wrong answers must get exactly zero advantage"


def test_unclamped_all_fail_group_reinforces_clean_fails():
    advantages = run(ALL_FAIL_SHAPED, [0.0] * 8, clamp=False)
    assert any(value > 0 for value in advantages[2:])


@pytest.mark.parametrize(
    ("shaped", "unshaped"),
    [
        # Mixed outcomes: the clamp only touches all-fail groups.
        ([-1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.25, 0.0], [0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.25, 0.0]),
        # All-fail with naturally varied shaped rewards: nothing to clamp.
        ([0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ],
    ids=["mixed-outcomes", "naturally-varied-all-fail"],
)
def test_clamp_leaves_groups_with_natural_variance_untouched(shaped, unshaped):
    without = run(shaped, unshaped, clamp=False)
    with_clamp = run(shaped, unshaped, clamp=True)
    assert without == with_clamp


def test_clamp_is_inert_when_the_group_stays_filtered():
    shaped = [0.0] * 8
    advantages = run(shaped, [0.0] * 8, clamp=True)
    assert advantages == [0.0] * 8


def test_clamp_requires_one_outcome_per_row():
    shaped = torch.asarray(ALL_FAIL_SHAPED, dtype=torch.float32)[:, None]
    with pytest.raises(ValueError, match="unshaped_outcomes"):
        compute_rloo_n_outcome_advantage(
            token_level_rewards=shaped,
            response_mask=torch.ones((8, 1)),
            index=np.asarray(["g"] * 8),
            group_advantage_invariant=INVARIANT,
            config={"rloo_n_filter_zero_reward_groups": True},
            unshaped_outcomes=[0.0] * 7,
        )


def test_clamp_does_not_touch_excluded_rows():
    shaped = torch.asarray(ALL_FAIL_SHAPED, dtype=torch.float32)
    index = np.asarray(["g"] * 8)
    excludes = np.asarray([False, True, False, False, False, False, False, False])
    advantages, _ = compute_rloo_n_outcome_advantage(
        token_level_rewards=shaped.clone()[:, None],
        response_mask=torch.ones((8, 1)),
        index=index,
        exclude_from_baseline=excludes,
        group_advantage_invariant=GroupAdvantageInvariant.minimum_baseline_eligible(
            physical_group_size=8, minimum_group_size=2
        ),
        config={"rloo_n_filter_zero_reward_groups": True},
        unshaped_outcomes=[0.0] * 8,
    )
    values = advantages.sum(-1).tolist()
    assert values[1] == 0.0, "excluded rows keep zero advantage"
