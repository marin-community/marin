# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Follow the hero's copy heads through training.

For each checkpoint this saves what every head attends to (``head_patterns``), then rescores real text and random
tokens that only copying predicts, with the attention of some layers removed. Where a layer has copy heads, it is also
scored without only those. Layer 0's gates are saved for the whole vocabulary.
"""

import dataclasses
import functools
import io
import logging
import operator
from dataclasses import dataclass

import click
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.edited_transformer import LayerEdits, edited_model
from experiments.grug.moe_hero_ep.exported_weights import INDEX_FILENAME, load_exported_params
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, probe_batch
from experiments.grug.moe_hero_ep.launch_head_gates import first_layer_gates
from experiments.grug.moe_hero_ep.launch_head_probe import GROUPS, HeadProbeConfig, head_patterns, head_rows
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_spike_origin import SpikeCheckpoint
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_AXES = ("replica_dcn", "data", "expert")
COPY_HEAD_ABOVE = 0.3
"""A copy head puts this share of its attention on the token to copy."""


@dataclass(frozen=True)
class HeadHistoryConfig:
    base: NeuronAblationConfig
    checkpoints: tuple[SpikeCheckpoint, ...]
    layers: tuple[int, ...]
    """Layers whose attention is removed, one at a time."""
    num_rows: int
    output_path: str


def trace_checkpoint(config: HeadHistoryConfig, checkpoint: SpikeCheckpoint, rows, mesh) -> dict[str, np.ndarray]:
    model_config = dataclasses.replace(config.base.model, qk_mult=checkpoint.qk_mult)
    base = dataclasses.replace(config.base, model=model_config)
    num_layers, hidden_dim, num_heads = model_config.num_layers, model_config.hidden_dim, model_config.num_heads
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, P(_BATCH_AXES, *([None] * (x.ndim - 1))))
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    @jax.jit
    def row_losses(model, ids, segment_ids, loss_weight):
        mask = AttentionMask.causal().with_segment_ids(segment_ids)
        model = to_dropless(base.trainer.mp.cast_to_compute(model))
        losses = model.next_token_loss(ids, None, mask=mask, reduction="none")
        return jax.sharding.reshard(jnp.sum(losses * loss_weight, axis=1) / jnp.sum(loss_weight, axis=1), P())

    load = load_exported_params if (StoragePath(checkpoint.path) / INDEX_FILENAME).exists() else load_checkpoint_params
    params = load(model_config, checkpoint.path, mesh=mesh, mp=base.trainer.mp)
    # This run does not use the output along a spike, so any direction serves.
    direction = np.zeros(hidden_dim, np.float32)
    patterns_config = HeadProbeConfig(
        base=base, spike_layer=0, means_path="", pattern_rows=0, ablation_rows=0, output_path=""
    )
    patterns = head_patterns(patterns_config, params, rows, direction, on_mesh)
    del patterns["mean_output"], patterns["along_spike"]
    copies = patterns["induction"][:, 1:].max(axis=1) > COPY_HEAD_ABOVE  # [layer, head], on either kind of copy
    arrays = tuple(on_mesh(x) for x in (rows.tokens, rows.segment_ids, rows.loss_weight))

    def score(layer: int | None, heads: np.ndarray) -> np.ndarray:
        edits = LayerEdits.none(num_layers, hidden_dim, num_heads)
        if layer is not None:
            edits.head_scale[layer, heads] = 0.0
        everywhere = jax.sharding.NamedSharding(mesh, P())
        edits = jax.tree.map(lambda x: jax.make_array_from_callback(x.shape, everywhere, lambda i: x[i]), edits)
        return np.asarray(row_losses(edited_model(params, edits, model_config.num_experts_per_token), *arrays))

    gates = first_layer_gates(params, base.trainer.mp, mesh)
    typical = np.median(gates)
    logger.info(
        "HISTORY %s layer 0 median gate %.2e, open entries %d", checkpoint.name, typical, (gates > 0.5).any(1).sum()
    )
    patterns["layer0_gates"] = gates.astype(np.float16)
    out = patterns | {"groups": rows.groups, "loss/own": score(None, np.zeros(num_heads, bool))}
    for layer in config.layers:
        out[f"loss/layer {layer} removed"] = score(layer, np.ones(num_heads, bool))
        if copies[layer].any():
            out[f"loss/layer {layer} copy heads removed"] = score(layer, copies[layer])
    logger.info("HISTORY %s copy heads %s", checkpoint.name, {i: int(n) for i, n in enumerate(copies.sum(1)) if n})
    for name in (name for name in out if name.startswith("loss/")):
        by_group = [round(float(out[name][rows.groups == g].mean()), 4) for g in range(len(GROUPS))]
        logger.info("HISTORY %s %s %s", checkpoint.name, name, by_group)
    return out


def _run_local(config: HeadHistoryConfig) -> None:
    base = config.base
    if base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(base.tensorstore_cache_bytes)
    base.trainer.initialize()
    real = probe_batch(base.data, config.num_rows, PROBE_SEQ_LEN)
    rows = head_rows(real, config.num_rows, PROBE_SEQ_LEN, seed=0)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with set_mesh(mesh):
        for checkpoint in config.checkpoints:
            arrays = trace_checkpoint(config, checkpoint, rows, mesh)
            if jax.process_index() == 0:
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **arrays)
                with fsspec.open(prefix_join(config.output_path, f"{checkpoint.name}.npz"), "wb") as f:
                    f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_head_history(config: HeadHistoryConfig) -> None:
    base = config.base
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=base.processes_per_task,
        moe_implementation=base.model.moe_implementation,
        remat_mode=base.model.remat_mode,
    )
    assert base.trainer.id is not None
    dispatch_grug_training_run(
        run_id=base.trainer.id,
        config=config,
        local_entrypoint=_run_local,
        resources=base.resources,
        processes_per_task=base.processes_per_task,
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact name.")
@click.option(
    "--checkpoint",
    "checkpoints",
    type=(str, str, float),
    multiple=True,
    required=True,
    help="Name, directory and attention scale of a training checkpoint or export. Repeatable.",
)
@build_options
def main(run_id: str, checkpoints: tuple[tuple[str, str, float], ...]) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoints[0][1], arms=())

    def build_config(ctx: StepContext) -> HeadHistoryConfig:
        return HeadHistoryConfig(
            base=step.build_config(ctx),
            checkpoints=tuple(SpikeCheckpoint(*checkpoint) for checkpoint in checkpoints),
            layers=(35, 39, 43, 47),
            num_rows=128,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_head_history, build_config=build_config)


if __name__ == "__main__":
    main()
