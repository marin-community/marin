# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from levanter.data.mixture import MixtureDataset

from experiments.grug.moe_hero_ep.harrier_long_context_mix import _COOLDOWN_WEIGHTS
from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import LadderSftPlan, replay_sequence_counts

SFT = "sft/pooled"


@pytest.mark.parametrize("steps", [84, 244, 653, 1941])
def test_mixture_block_draws_the_planned_replay_share(steps):
    """The mixture's own per-block allocation keeps the planned replay share and its split over components."""
    plan = LadderSftPlan(start_step=0, steps=steps, batch_size=16, replay_fraction=0.1106, muon_lr=1e-4, adam_lr=1e-4)
    replay = replay_sequence_counts(plan, _COOLDOWN_WEIGHTS)
    counts = {SFT: plan.run_sequences - sum(replay.values()), **replay}
    weights = {name: count / plan.run_sequences for name, count in counts.items()}

    mixture = MixtureDataset.__new__(MixtureDataset)
    mixture.dataset_index = list(counts)
    drawn = dict(
        zip(counts, mixture._compute_expected_counts_per_block(weights, plan.run_sequences).tolist(), strict=True)
    )

    assert drawn == counts
    replay_sequences = plan.run_sequences - drawn[SFT]
    assert replay_sequences == round(0.1106 * plan.run_sequences)
    total = sum(_COOLDOWN_WEIGHTS.values())
    targets = np.array([replay_sequences * _COOLDOWN_WEIGHTS[name] / total for name in _COOLDOWN_WEIGHTS])
    got = np.array([replay.get(name, 0) for name in _COOLDOWN_WEIGHTS])
    assert np.abs(got - targets).max() < 1
