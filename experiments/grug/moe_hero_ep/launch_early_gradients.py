# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute per-layer gradient norms for exported hero checkpoints, from the hero's 4K-context phase.

The hero logged per-layer gradients only from step 58,000. This runs the training loss and its backward pass with the
training mesh and transport, and no optimizer. The hero's data store no longer exists, so the text is held-out text;
step 60,000, which the hero did log, shows what that changes.

One rack holds a fraction of the hero's batch, so a single gradient carries more sampling noise than the hero's did.
Each measurement therefore uses two independent batches with gradients ``a`` and ``b``. ``<a, b>`` estimates the squared
norm of the noise-free gradient and ``(|a|^2 + |b|^2) / 2`` adds one rack's noise, so the norm at any batch size follows.
"""

import asyncio
import dataclasses
import io
import logging
import math
from dataclasses import dataclass

import click
import fsspec
import jax
import jax.numpy as jnp
import jmp
import levanter.tracker
import numpy as np
from haliax import Axis
from haliax.partitioning import set_mesh
from jax.experimental import multihost_utils
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from levanter.utils.jax_utils import leaf_key_paths
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.exported_weights import load_exported_params
from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_MIXED_PRECISION,
    HeroThroughputResult,
    hero_expert_axis_size,
    hero_rack_batch_size,
)
from experiments.grug.moe_hero_ep.launch_branch_ablation import probe_batch
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MAX_RETRIES,
    NeuronAblationConfig,
    build_neuron_ablation,
)
from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _loss_and_grads

logger = logging.getLogger(__name__)

HERO_4K_SEQ_LEN = 4096
HERO_4K_QK_MULT = 1.3
MAX_BATCH_PAIRS = 4
HERO_Z_LOSS_WEIGHT = 1e-4
NEURON_LAYERS = (0, 1, 2, 3, 30)
"""Layers whose neurons are saved one by one."""
_EXPERT_BANK = "mlp.expert_mlp."


@dataclass(frozen=True)
class EarlyGradientConfig:
    base: NeuronAblationConfig
    exports: tuple[tuple[str, str], ...]
    """(name, export directory) of each checkpoint."""
    output_path: str


def held_out_batches(data: LmDataConfig, mesh: Mesh, max_pairs: int) -> list[GrugLmExample]:
    """Disjoint batches of one rack's tokens, an even number of them, with rows dealt at random."""
    sets = data.tagged_eval_sets(Axis("position", HERO_4K_SEQ_LEN))
    available = sum(asyncio.run(dataset.async_len()) for dataset, _ in sets)
    batch_size = hero_rack_batch_size(HERO_4K_SEQ_LEN)
    pairs = min(max_pairs, available // (2 * batch_size))
    if pairs == 0:
        raise ValueError(f"{available} held-out windows do not fill two batches of {batch_size}")
    logger.info("Using %d pairs of batches from %d held-out windows", pairs, available)
    probe = probe_batch(data, 2 * pairs * batch_size, HERO_4K_SEQ_LEN)
    order = np.random.default_rng(0).permutation(len(probe.tokens))
    sharding = jax.sharding.NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))

    def on_mesh(x: np.ndarray, rows: np.ndarray) -> jax.Array:
        return jax.make_array_from_callback((len(rows), *x.shape[1:]), sharding, lambda index: x[rows][index])

    batches = []
    for rows in order.reshape(-1, batch_size):
        segment_ids = on_mesh(probe.segment_ids, rows)
        batches.append(
            GrugLmExample(
                tokens=on_mesh(probe.tokens, rows),
                loss_weight=on_mesh(probe.loss_weight, rows),
                attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
            )
        )
    return batches


def _kept_axes(path: str) -> int:
    """Leading axes to keep: layer and expert for the expert banks, layer for other blocks, none elsewhere."""
    if _EXPERT_BANK in path:
        return 2
    return int(path.startswith("stacked_blocks."))


def _pair_products(a: jax.Array, b: jax.Array, kept: int) -> dict[str, jax.Array]:
    axes = tuple(range(kept, a.ndim))

    def dot(x, y):
        product = x.astype(jnp.float32) * y.astype(jnp.float32)
        return jax.sharding.reshard(jnp.sum(product, axis=axes), P())

    return {"aa": dot(a, a), "bb": dot(b, b), "ab": dot(a, b)}


def _neuron_norms(x: jax.Array, neuron_axis: int) -> jax.Array:
    picked = x[jnp.asarray(NEURON_LAYERS)].astype(jnp.float32)
    return jax.sharding.reshard(jnp.sqrt(jnp.sum(jnp.square(picked), axis=5 - neuron_axis)), P())


def _neuron_axis(path: str) -> int:
    """gate and up are [layer, expert, latent, neuron]; down is [layer, expert, neuron, latent]."""
    return 2 if path.endswith("w_down") else 3


def measure(params: Transformer, batches: list[GrugLmExample], mp: jmp.Policy, z_loss: float) -> dict[str, np.ndarray]:
    paths = jax.tree.leaves(leaf_key_paths(params))
    gradients = jax.jit(lambda p, batch: _loss_and_grads(p, batch, mp, z_loss))
    products = jax.jit(_pair_products, static_argnums=2)
    neuron_norms = jax.jit(_neuron_norms, static_argnums=1)
    mean = jax.jit(lambda a, b: (a + b) / 2)
    out: dict[str, np.ndarray] = {}
    losses = []
    pairs = len(batches) // 2
    for pair in range(pairs):
        (loss, _), first = gradients(params, batches[2 * pair])
        losses.append(float(loss))
        # The second backward pass needs the memory.
        first = [jax.device_put(x, x.sharding.with_memory_kind("pinned_host")) for x in jax.tree.leaves(first)]
        (loss, _), second = gradients(params, batches[2 * pair + 1])
        losses.append(float(loss))
        for path, a, b in zip(paths, first, jax.tree.leaves(second), strict=True):
            a = jax.device_put(a, b.sharding)
            for name, value in products(a, b, _kept_axes(path)).items():
                key = f"{name}/{path}"
                out[key] = out.get(key, 0.0) + np.asarray(value, dtype=np.float64) / pairs
            if pair == 0 and _EXPERT_BANK in path:
                out[f"neuron_gradient/{path}"] = np.asarray(neuron_norms(mean(a, b), _neuron_axis(path)))
        del first, second
        logger.info("pair %d losses %s", pair, losses[-2:])
    for path, leaf in zip(paths, jax.tree.leaves(params), strict=True):
        if _EXPERT_BANK in path:
            out[f"neuron_weight/{path}"] = np.asarray(neuron_norms(leaf, _neuron_axis(path)))
    out["losses"] = np.asarray(losses)
    return out


def _run_local(config: EarlyGradientConfig) -> None:
    base = config.base
    if base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(base.tensorstore_cache_bytes)
    base.trainer.initialize()
    mesh = compact_grug_mesh(expert_axis_size=hero_expert_axis_size(context_axis_size=1), replica_axis_size=1)
    # The dataset builds examples on one local device, so it must run outside the mesh context.
    batches = held_out_batches(base.data, mesh, MAX_BATCH_PAIRS)
    # The exports are bf16, so bf16 parameters lose nothing. The fp32 gradients would not fit beside the backward pass.
    mp = jmp.get_policy(HERO_MIXED_PRECISION)
    with set_mesh(mesh):
        for name, export in config.exports:
            path = prefix_join(config.output_path, f"{name}.npz")
            # Process 0 decides, so every rank skips the same checkpoints.
            done = jax.process_index() == 0 and StoragePath(path).exists()
            if bool(multihost_utils.broadcast_one_to_all(np.int32(done))):
                continue
            params = load_exported_params(base.model, export, mesh=mesh, mp=mp)
            out = measure(params, batches, mp, HERO_Z_LOSS_WEIGHT)
            del params
            squares = sum(float(np.sum(value)) for key, value in out.items() if key.startswith("ab/"))
            logger.info("GRADIENTS %s loss %.4f norm %.4g", name, out["losses"].mean(), math.sqrt(max(squares, 0.0)))
            if jax.process_index() == 0:
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **out)
                with fsspec.open(path, "wb") as f:
                    f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_early_gradients(config: EarlyGradientConfig) -> None:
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
@click.option("--export", "exports", required=True, multiple=True, type=(str, str), help="Name and export directory.")
@build_options
def main(run_id: str, exports: tuple[tuple[str, str], ...]) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=exports[0][1], arms=())

    def build_config(ctx: StepContext) -> EarlyGradientConfig:
        base = step.build_config(ctx)
        model = dataclasses.replace(base.model, max_seq_len=HERO_4K_SEQ_LEN, qk_mult=HERO_4K_QK_MULT)
        return EarlyGradientConfig(
            base=dataclasses.replace(base, model=model), exports=exports, output_path=ctx.output_path
        )

    return dataclasses.replace(step, run=run_early_gradients, build_config=build_config)


if __name__ == "__main__":
    main()
