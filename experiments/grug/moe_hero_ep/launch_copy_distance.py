# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how attention to an earlier copy fades with distance and with context length.

Each row ends with a block of random tokens that also appears earlier. The copy sits ``distance`` tokens back in a
context of ``length`` tokens, so the two vary apart from each other. The rest of the row is filler: random tokens, or
validation text with its document boundaries removed. For every layer and head the job records the attention each
copied token puts on the token that followed it the first time, and it records the loss on the copied tokens.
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
from jax.experimental import multihost_utils
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, align_kv_heads
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.copy_rows import RANDOM_TOKENS
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import probe_batch
from experiments.grug.moe_hero_ep.launch_head_probe import recorded_attention
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MAX_RETRIES,
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, block_outputs, scan_layers_open
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_AXES = ("replica_dcn", "data", "expert")
FILLERS = ("random", "text")
FIRST_SPECIAL_TOKEN = 128_000


@dataclass(frozen=True)
class CopyDistanceConfig:
    base: NeuronAblationConfig
    lengths: tuple[int, ...]
    distances: tuple[int, ...]
    """A distance is used at every length it fits in, beside the longest one that length allows."""
    block: int
    rows_per_cell: int
    output_path: str


def filler_text(config: CopyDistanceConfig, num_rows: int) -> np.ndarray:
    """Validation text of the longest length without special tokens, one stream per row."""
    length = max(config.lengths)
    probe = probe_batch(config.base.data, num_rows + num_rows // 4, length)
    stream = probe.tokens.reshape(-1)
    stream = stream[stream < FIRST_SPECIAL_TOKEN]
    return stream[: num_rows * length].reshape(num_rows, length)


def cell_rows(rng: np.random.Generator, filler: np.ndarray, length: int, distance: int, block: int) -> np.ndarray:
    """One row per row of ``filler``, each ending in a fresh block that also starts ``distance`` tokens earlier."""
    rows = np.concatenate([np.full((len(filler), 1), BOS_ID), filler[:, : length - 1]], axis=1).astype(np.int32)
    for row in rows:
        copied = rng.choice(np.arange(*RANDOM_TOKENS), size=block, replace=False)
        row[length - block :] = copied
        row[length - block - distance : length - distance] = copied
    return rows


def measure(config: CopyDistanceConfig) -> None:
    """Write ``cells/<length>-<distance>-<filler>.npz`` for every cell that is not there yet."""
    base, block = config.base, config.block
    num_heads, head_dim = base.model.num_heads, base.model.inferred_head_dim
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    is_main = jax.process_index() == 0
    text = filler_text(config, config.rows_per_cell)

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, P(_BATCH_AXES, *([None] * (x.ndim - 1))))
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    @jax.jit
    def run(params, ids, distances):
        seq_len = ids.shape[1]
        # The first copied tokens have little to match on.
        queries = jnp.arange(seq_len - block + 8, seq_len - 1)

        def layer(x, layer_block, mask, is_global):
            calls: list[tuple[jax.Array, ...]] = []
            with recorded_attention(calls):
                attn_out, mlp_out = block_outputs(layer_block, x, mask, is_global)
            ((q, k, _, _),) = calls
            per_row = P(_BATCH_AXES, None, None, None)
            q, k = (jax.sharding.reshard(t, per_row).astype(jnp.float32) for t in (q, k))
            q, k = q[:, queries], align_kv_heads(k, num_q_heads=num_heads)
            scores = jnp.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(head_dim)
            position = jnp.arange(seq_len)
            allowed = (position <= queries[:, None]) & (position >= mask.fa4_bounds[0][:, queries, None])
            weights = jax.nn.softmax(jnp.where(allowed[:, None], scores, -jnp.inf), axis=-1)
            is_target = position == (queries[:, None] - distances[:, None, None] + 1)
            on_copy = jnp.einsum("bhqk,bqk->bh", weights, is_target.astype(jnp.float32)) / len(queries)
            return x + attn_out + mlp_out, jax.sharding.reshard(on_copy, P())

        return scan_layers_open(to_dropless(cast(params)), ids, None, layer)[2]

    @jax.jit
    def copy_losses(params, ids):
        losses = to_dropless(cast(params)).next_token_loss(ids, None, mask=AttentionMask.causal(), reduction="none")
        return jax.sharding.reshard(jnp.mean(losses[:, ids.shape[1] - block + 8 : -1], axis=1), P())

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        for length in config.lengths:
            farthest = length - block - 1
            for distance in (*(d for d in config.distances if d < farthest), farthest):
                for kind, name in enumerate(FILLERS):
                    path = prefix_join(config.output_path, f"cells/{length}-{distance}-{name}.npz")
                    if bool(multihost_utils.broadcast_one_to_all(np.int32(is_main and StoragePath(path).exists()))):
                        continue
                    # Seeded by the cell, so a restarted job draws the same rows.
                    rng = np.random.default_rng((length, distance, kind))
                    filler = text if name == "text" else rng.integers(*RANDOM_TOKENS, size=text.shape)
                    rows = cell_rows(rng, filler, length, distance, block)
                    ids = on_mesh(rows)
                    attention = np.asarray(run(params, ids, on_mesh(np.full(len(rows), distance)))).mean(axis=1)
                    losses = np.asarray(copy_losses(params, ids))
                    if not is_main:
                        continue
                    buffer = io.BytesIO()
                    np.savez_compressed(buffer, attention=attention, losses=losses)
                    with fsspec.open(path, "wb") as f:
                        f.write(buffer.getvalue())
                    best = np.sort(attention, axis=None)[-10:].mean()
                    logger.info(
                        "COPY length %d distance %d %s loss %.3f top-10 %.3f",
                        length,
                        distance,
                        name,
                        losses.mean(),
                        best,
                    )


def _run_local(config: CopyDistanceConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    measure(config)
    levanter.tracker.current_tracker().finish()


def run_copy_distance(config: CopyDistanceConfig) -> None:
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
        max_retries_failure=MAX_RETRIES,
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact name.")
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@build_options
def main(run_id: str, checkpoint: str) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> CopyDistanceConfig:
        return CopyDistanceConfig(
            base=step.build_config(ctx),
            lengths=(1024, 2048, 4096, 8192, 16384, 32768, 65536),
            distances=(256, 512, 1024, 1900, 3800, 7600, 15200, 30400, 60800),
            block=128,
            rows_per_cell=64,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_copy_distance, build_config=build_config)


if __name__ == "__main__":
    main()
