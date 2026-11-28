# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator (2026-11-27): a d1280 arm of 16 GPUs on the h100 pool is two 8xH100 nodes in one gang job. Its layout must
match the GB200 gang's (node l16): experts over each node's GPUs, nodes as data-parallel replicas, model, batch, steps,
schedule and data unchanged. One H100 node keeps the recipe's own layout."""

from fray.types import GpuConfig

from experiments.belay_loop import speedrun_arm as sa
from experiments.grug.fast_track import belay_s7


def built(grad_accum=1):
    steps = belay_s7.RUNGS["d1280"][1]
    label, extra = sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, steps, r0_mult=2.8284271247461903)
    config, _ = sa.build_config("nonsi-tld", 2, steps, "x", f"{sa.store()}/check-h100-gang/{label}", "d1280", extra, grad_accum=grad_accum)
    return config


def test_one_h100_node_keeps_the_recipe_layout():
    config = built()
    assert sa.fit_hardware(config, "H100", 1) is config


def test_two_h100_nodes_are_replicas_with_experts_within_each_node():
    config = built()
    gang = sa.fit_hardware(config, "H100", 2)
    t = gang.trainer
    assert (t.expert_axis_size, t.replica_axis_size) == (8, 2)
    assert gang.resources.device == GpuConfig(variant="H100", count=8) and gang.resources.replicas == 2
    assert t.trainer.train_batch_size == config.trainer.trainer.train_batch_size
    assert t.trainer.num_train_steps == config.trainer.trainer.num_train_steps
    assert t.grad_accum_microbatches == config.trainer.grad_accum_microbatches
    assert gang.optimizer == config.optimizer and gang.model == config.model
    if gang.eval is not None:
        assert gang.eval.eval_batch_size % 16 == 0


def test_the_h100_gang_matches_the_gb200_gang_but_for_the_device():
    config = built()
    h, g = sa.fit_hardware(config, "H100", 2), sa.fit_hardware(config, "GB200", 4)
    assert h.trainer.replica_axis_size * 8 == g.trainer.replica_axis_size * 4 == 16
    assert h.optimizer == g.optimizer and h.model == g.model
    assert h.trainer.trainer.train_batch_size == g.trainer.trainer.train_batch_size
