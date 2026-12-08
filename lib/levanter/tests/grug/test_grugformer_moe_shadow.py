# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Shadow experts in the ragged expert-parallel backend: which assignments survive, and their function."""


import jax
import jax.numpy as jnp
import numpy as np

from levanter.grug._moe.ep_ragged_all_to_all import _shadow_routing


def test_shadow_routing_takes_the_tail_of_each_shadowed_group_and_inverts_it():
    num_experts, topk, rows = 6, 2, 5
    all_group_sizes = np.array(
        [
            [4, 0, 1, 3, 0, 2],
            [1, 2, 0, 1, 0, 6],
            [2, 1, 0, 2, 1, 4],
        ],
        dtype=np.int32,
    )  # totals [7, 3, 1, 6, 1, 12]: experts 5, 0, 3 are the three most loaded
    rng = np.random.default_rng(0)
    routing = jax.jit(lambda sizes, order, shard: _shadow_routing(sizes, order, shard, count=3, rows=rows, topk=topk))

    for shard, shard_sizes in enumerate(all_group_sizes):
        selected = rng.permutation(np.repeat(np.arange(num_experts), shard_sizes)).astype(np.int32)
        sorted_indices = np.argsort(selected, kind="stable").astype(np.int32)
        shadow, shadowed_by_expert = routing(
            jnp.asarray(all_group_sizes), jnp.asarray(sorted_indices), jnp.int32(shard)
        )
        np.testing.assert_array_equal(shadow.experts, [5, 0, 3])

        expected = []
        left = rows
        for e in (5, 0, 3):
            group = sorted_indices[selected[sorted_indices] == e]
            taken = min(len(group), left)
            left -= taken
            assert np.asarray(shadowed_by_expert)[shard, e] == taken
            expected.extend(group[len(group) - taken :])
        active = len(expected)
        # Inactive slots hold distinct out-of-range assignments.
        np.testing.assert_array_equal(shadow.assignments, [*expected, *(len(selected) + np.arange(active, rows))])
        want_positions = np.full(len(selected), rows)
        want_positions[expected] = np.arange(active)
        np.testing.assert_array_equal(np.asarray(shadow.positions).reshape(-1), want_positions)
