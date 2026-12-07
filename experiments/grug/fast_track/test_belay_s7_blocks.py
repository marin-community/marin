# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The S7 ladder's Block AttnRes: two layers per block at every rung (the 2026-12-06 ladder update)."""

import pytest

from experiments.grug.fast_track import belay_s7, launch
from experiments.grug.fast_track.model import attn_res_block_starts


def _model(rung: str):
    args = belay_s7.recipe_args(belay_s7.Ladder.S7N, rung)
    sets = [b for a, b in zip(args, args[1:]) if a == "--model-set"]
    size = belay_s7.RUNGS[rung][0]
    if size not in launch.LADDER_SIZES:
        pytest.skip(f"{size} is not a launcher size on this branch")
    base = launch._h100_ladder_model(launch._h100_ladder_rung(size))
    return launch._apply_settings(base, launch._parse_settings(tuple(sets)))


@pytest.mark.parametrize("rung", list(belay_s7.RUNGS))
def test_two_layers_per_block(rung):
    cfg = _model(rung)
    starts = attn_res_block_starts(cfg)
    assert cfg.num_layers == belay_s7.rung_num_layers(rung)
    assert starts == tuple(range(0, cfg.num_layers, 2))
    assert len(starts) == cfg.attn_res_num_blocks == cfg.num_layers // 2


def test_layer_counts():
    want = {"d512": 6, "d768": 8, "d1024": 12, "d1280": 16, "d1536": 20}
    for rung in belay_s7.RUNGS:
        assert belay_s7.rung_num_layers(rung) == want[rung]
