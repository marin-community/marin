# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute per-layer gradient norms for exported hero checkpoints, from the hero's 4K-context phase.

The hero logged per-layer gradients only from step 58,000. This runs the training loss and its backward pass on
training data, with the training mesh and transport, and no optimizer.

One rack holds a fraction of the hero's batch, so a single gradient carries more sampling noise than the hero's did.
Each measurement therefore uses two independent batches with gradients ``a`` and ``b``. ``<a, b>`` estimates the squared
norm of the noise-free gradient and ``(|a|^2 + |b|^2) / 2`` adds one rack's noise, so the norm at any batch size follows.
"""

import dataclasses
import io
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass

import click
import fsspec
import jax
import jax.numpy as jnp
import jmp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.experimental import multihost_utils
from jax.sharding import PartitionSpec as P
from levanter.data.text.examples import GrugLmExample
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from levanter.utils.jax_utils import leaf_key_paths
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.exported_weights import load_exported_params
from experiments.grug.moe_hero_ep.hero_recipe import HERO_SCHEDULE_STEPS, HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_diagnostics import build_diagnostic_run
from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.train import (
    GrugRunConfig,
    _apply_hero_ep_runtime_defaults,
    _loss_and_grads,
    build_train_dataset,
    build_train_loader,
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
HERO_4K_SEQ_LEN = 4096
HERO_4K_QK_MULT = 1.3
BATCH_PAIRS = 4
NEURON_LAYERS = (0, 1, 2, 3, 30)
"""Layers whose neurons are saved one by one."""
_EXPERT_BANK = "mlp.expert_mlp."


@dataclass(frozen=True)
class EarlyGradientConfig:
    run: GrugRunConfig
    exports: tuple[tuple[str, str], ...]
    """(name, export directory) of each checkpoint."""
    output_path: str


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


def measure(
    params: Transformer, batches: Iterator[GrugLmExample], mp: jmp.Policy, z_loss: float | None, pairs: int
) -> dict[str, np.ndarray]:
    paths = jax.tree.leaves(leaf_key_paths(params))
    gradients = jax.jit(lambda p, batch: _loss_and_grads(p, batch, mp, z_loss))
    products = jax.jit(_pair_products, static_argnums=2)
    neuron_norms = jax.jit(_neuron_norms, static_argnums=1)
    mean = jax.jit(lambda a, b: (a + b) / 2)
    out: dict[str, np.ndarray] = {}
    losses = []
    for pair in range(pairs):
        (loss, _), first = gradients(params, next(batches))
        losses.append(float(loss))
        # The second backward pass needs the memory.
        first = [jax.device_put(x, x.sharding.with_memory_kind("pinned_host")) for x in jax.tree.leaves(first)]
        (loss, _), second = gradients(params, next(batches))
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
    run = config.run
    trainer = run.trainer.trainer
    if run.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(run.tensorstore_cache_bytes)
    trainer.initialize()
    mesh = compact_grug_mesh(
        expert_axis_size=run.trainer.expert_axis_size,
        replica_axis_size=run.trainer.replica_axis_size,
        context_axis_size=run.trainer.context_axis_size,
    )
    z_loss = run.trainer.z_loss_weight if run.trainer.z_loss_weight > 0 else None
    with set_mesh(mesh):
        dataset = build_train_dataset(
            run.data,
            max_seq_len=run.model.max_seq_len,
            batch_schedule=trainer.batch_schedule,
            key=jax.random.PRNGKey(trainer.seed),
        )
        loader = build_train_loader(dataset, batch_schedule=trainer.batch_schedule, mesh=mesh)
        for name, export in config.exports:
            path = prefix_join(config.output_path, f"{name}.npz")
            # Process 0 decides, so every rank skips the same checkpoints.
            done = jax.process_index() == 0 and StoragePath(path).exists()
            if bool(multihost_utils.broadcast_one_to_all(np.int32(done))):
                continue
            params = load_exported_params(run.model, export, mesh=mesh, mp=trainer.mp)
            # Every checkpoint sees the same batches.
            out = measure(params, iter(loader.iter_from_step(0)), trainer.mp, z_loss, BATCH_PAIRS)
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
    run = config.run
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=run.processes_per_task,
        moe_implementation=run.model.moe_implementation,
        remat_mode=run.model.remat_mode,
    )
    assert run.trainer.trainer.id is not None
    dispatch_grug_training_run(
        run_id=run.trainer.trainer.id,
        config=config,
        local_entrypoint=_run_local,
        resources=run.resources,
        processes_per_task=run.processes_per_task,
        max_retries_failure=MAX_RETRIES,
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact name.")
@click.option("--export", "exports", required=True, multiple=True, type=(str, str), help="Name and export directory.")
@build_options
def main(run_id: str, exports: tuple[tuple[str, str], ...]) -> ArtifactStep[HeroThroughputResult]:
    step = build_diagnostic_run(
        run_id=run_id,
        dp_racks=1,
        num_steps=1,
        schedule_steps=HERO_SCHEDULE_STEPS,
        max_seq_len=HERO_4K_SEQ_LEN,
        context_axis_size=1,
        qk_mult=HERO_4K_QK_MULT,
        qk_mult_long_scale=1.0,
        disable_log_scaling=True,
        watch_interval=0,
    )

    def build_config(ctx: StepContext) -> EarlyGradientConfig:
        return EarlyGradientConfig(run=step.build_config(ctx), exports=exports, output_path=ctx.output_path)

    return dataclasses.replace(step, run=run_early_gradients, build_config=build_config)


if __name__ == "__main__":
    main()
