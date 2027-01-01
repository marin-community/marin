# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the residual sources exposed by the two Belay M layouts."""

from dataclasses import replace

import pytest

from experiments.grug.fast_track.model import GrugModelConfig, attn_res_block_starts


@pytest.mark.parametrize(
    "depth, original, balanced",
    [
        (6, (1,) * 6, (1,) * 6),
        (8, (1,) * 8, (1,) * 8),
        (12, (1,) * 7 + (5,), (1, 2) * 4),
        (16, (2,) * 8, (2,) * 8),
        (20, (2,) * 7 + (6,), (2, 3) * 4),
    ],
)
def test_attn_res_block_lengths(depth, original, balanced):
    cfg = GrugModelConfig(num_layers=depth, attn_res=True, attn_res_num_blocks=8)

    def lengths(model):
        starts = attn_res_block_starts(model)
        return tuple(end - start for start, end in zip(starts, (*starts[1:], depth), strict=True))

    assert lengths(cfg) == original
    assert lengths(replace(cfg, attn_res_balanced_blocks=True)) == balanced


def test_explicit_block_starts_override_balancing():
    cfg = GrugModelConfig(
        num_layers=12,
        attn_res=True,
        attn_res_num_blocks=3,
        attn_res_balanced_blocks=True,
        attn_res_block_starts=(0, 3, 9),
    )
    assert attn_res_block_starts(cfg) == (0, 3, 9)
