# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Trace where the hero's late residual spike comes from.

For each checkpoint, the spike is the mean direction layer 46's MLP writes. The job splits its size per token between
the routed and shared experts and then between the shared experts' neurons, with the short convolution left out and
reported apart. For the neurons that write most of it, the two inputs (gate and up) are split between every earlier
layer's attention and MLP outputs, holding the norm in front of the MLP fixed. It also reads off how uncertain the
prediction would be if the model stopped just before that MLP, and how much of the spike the last attention cancels.
"""

import dataclasses
import functools
import io
import logging
import operator
from dataclasses import dataclass

import click
import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.exported_weights import INDEX_FILENAME, load_exported_params
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, probe_batch
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, block_outputs, scan_layers_open
from experiments.grug.moe_hero_ep.launch_spike_probe import _along, document_mask, stream_around_mlp
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)
TRACED_NEURONS = 8
FULL_SIZE_QUANTILE = 0.95
WITH_ABOVE = 5 / 6
WITHOUT_BELOW = 1 / 15
"""Token classes, as fractions of the size at FULL_SIZE_QUANTILE."""


@dataclass(frozen=True)
class SpikeCheckpoint:
    name: str
    path: str
    qk_mult: float
    """Attention scale the checkpoint trained with."""


@dataclass(frozen=True)
class SpikeOriginConfig:
    base: NeuronAblationConfig
    checkpoints: tuple[SpikeCheckpoint, ...]
    spike_layer: int
    num_rows: int
    output_path: str


def trace_checkpoint(config: SpikeOriginConfig, checkpoint: SpikeCheckpoint, probe, mesh) -> dict[str, np.ndarray]:
    base, spike = config.base, config.spike_layer
    model_config = dataclasses.replace(base.model, qk_mult=checkpoint.qk_mult)
    mp = base.trainer.mp
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    ordinary = (probe.tokens != BOS_ID).astype(np.float32)

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, P(_BATCH_SPEC[0], *([None] * (x.ndim - 1))))
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def replicated(tree):
        return jax.tree.map(lambda x: jax.sharding.reshard(x, P()), tree)

    def dropless(params):
        return to_dropless(mp.cast_to_compute(params))

    def block_at(model, layer: int):
        return jax.tree.map(lambda leaf: leaf[layer], model.stacked_blocks.stacked)

    def activations(block, mlp_in):
        """Each shared neuron's output scale, both shared experts side by side."""
        return jnp.concatenate(
            [
                jax.nn.silu(jnp.einsum("bsd,dm->bsm", mlp_in, expert.w_gate))
                * jnp.einsum("bsd,dm->bsm", mlp_in, expert.w_up)
                for expert in block.shared
            ],
            axis=-1,
        ).astype(jnp.float32)

    def shared_weights(block, name: str, axis: int):
        weights = [jax.sharding.reshard(getattr(expert, name), P(None, None)) for expert in block.shared]
        return jnp.concatenate(weights, axis=axis).astype(jnp.float32)

    @jax.jit
    def measure(params, ids, segment_ids, ordinary):
        """The stream before the spike, its direction, and per-token sizes."""
        model = dropless(params)
        before, mlp_out = stream_around_mlp(model, spike, ids, segment_ids)
        mean = jnp.einsum("bsd,bs->d", mlp_out.astype(jnp.float32), ordinary, out_sharding=P()) / jnp.sum(ordinary)
        u = mean / jnp.linalg.norm(mean)
        block, last = block_at(model, spike), block_at(model, spike + 1)
        mlp_in = block.mlp_gated_norm(block.rms_mlp(before))
        valid = jnp.ones(ids.shape, dtype=bool, out_sharding=_BATCH_SPEC)
        per_neuron = activations(block, mlp_in)
        half = per_neuron.shape[-1] // len(block.shared)
        reads = shared_weights(block, "w_down", 0) @ u
        stream = before + mlp_out
        is_global = (spike + 2) % model_config.global_every == 0
        cancelled = block_outputs(
            last, stream, document_mask(model_config.sliding_window, segment_ids, is_global), jnp.asarray(is_global)
        )[0]
        logits = jnp.einsum(
            "bsd,dv->bsv",
            model.final_gated_norm(model.final_norm(before)),
            model.output_proj,
            out_sharding=P(*_BATCH_SPEC, None),
        )
        logp = jax.nn.log_softmax(logits.astype(jnp.float32))
        tokens = {
            "size": _along(mlp_out, u)[..., 0],
            "from_routed": _along(block.mlp(mlp_in, valid)[0], u)[..., 0],
            "from_shared0": jnp.einsum("bsm,m->bs", per_neuron[..., :half], reads[:half]),
            "from_shared1": jnp.einsum("bsm,m->bs", per_neuron[..., half:], reads[half:]),
            "mlp_norm": jnp.linalg.norm(mlp_out.astype(jnp.float32), axis=-1),
            "stream_norm": jnp.linalg.norm(before.astype(jnp.float32), axis=-1),
            "next_attention": _along(cancelled, u)[..., 0],
            "early_entropy": -jnp.sum(jnp.exp(logp) * logp, axis=-1),
        }
        weights = {
            "direction": u,
            "write_along": reads,
            "write_norm": jnp.linalg.norm(shared_weights(block, "w_down", 0), axis=-1),
            "read_norm_gate": jnp.linalg.norm(shared_weights(block, "w_gate", 1), axis=0),
            "read_norm_up": jnp.linalg.norm(shared_weights(block, "w_up", 1), axis=0),
        }
        return before, replicated(tokens), replicated(weights)

    @jax.jit
    def neuron_means(params, before, classes):
        block = block_at(dropless(params), spike)
        per_neuron = activations(block, block.mlp_gated_norm(block.rms_mlp(before)))
        total = jnp.einsum("bsm,bcs->cm", per_neuron, classes, out_sharding=P())
        return total / jnp.sum(classes, axis=(0, 2))[:, None]

    @jax.jit
    def trace_inputs(params, before, ids, segment_ids, classes, neurons):
        """Mean contribution of every earlier output to the traced neurons' gate and up inputs, per class."""
        model = dropless(params)
        block = block_at(model, spike)
        normed = block.rms_mlp(before)
        norm = block.mlp_gated_norm
        hidden = jax.nn.silu(jnp.einsum("bsd,dr->bsr", normed, norm.w_down))
        gate = jax.nn.sigmoid(jnp.einsum("bsr,rd->bsd", hidden, norm.w_up)).astype(jnp.float32)
        power = jnp.mean(jnp.square(before.astype(jnp.float32)), axis=-1, keepdims=True)
        scale = gate * block.rms_mlp.weight * jax.lax.rsqrt(power + block.rms_mlp.eps)
        read = jnp.stack([shared_weights(block, name, 1)[:, neurons] for name in ("w_gate", "w_up")])

        def inputs(x):
            return jnp.einsum("bsd,bsd,idk->bsik", x.astype(jnp.float32), scale, read)

        def per_class(x):
            total = jnp.einsum("bsik,bcs->cik", inputs(x), classes, out_sharding=P())
            return total / jnp.sum(classes, axis=(0, 2))[:, None, None]

        def layer(carry, block, mask, is_global):
            attn_out, mlp_out = block_outputs(block, carry, mask, is_global)
            return carry + attn_out + mlp_out, jnp.stack([per_class(attn_out), per_class(mlp_out)])

        below = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked, model, jax.tree.map(lambda x: x[:spike], model.stacked_blocks.stacked)
        )
        start, end, by_layer = scan_layers_open(below, ids, segment_ids, layer)
        return replicated(
            {
                "traced_by_layer": by_layer,
                "traced_embedding": per_class(start),
                "traced_own_attention": per_class(before - end),
                "traced_total": per_class(before),
                "traced_inputs": inputs(before),
            }
        )

    load = load_exported_params if (StoragePath(checkpoint.path) / INDEX_FILENAME).exists() else load_checkpoint_params
    params = load(model_config, checkpoint.path, mesh=mesh, mp=mp)
    ids, segment_ids = on_mesh(probe.tokens), on_mesh(probe.segment_ids)
    before, tokens, weights = measure(params, ids, segment_ids, on_mesh(ordinary))
    out = {name: np.asarray(value) for name, value in (tokens | weights).items()}
    full = np.quantile(out["size"][ordinary > 0], FULL_SIZE_QUANTILE)
    has = np.stack([ordinary > 0, out["size"] < WITHOUT_BELOW * full, out["size"] > WITH_ABOVE * full], axis=1)
    classes = (has * ordinary[:, None]).astype(np.float32)
    if not classes.sum((0, 2)).all():
        raise ValueError(f"{checkpoint.name} has an empty token class: {classes.sum((0, 2))}")
    means = np.asarray(neuron_means(params, before, on_mesh(classes)))
    contribution = means * out["write_along"]
    neurons = np.argsort(-(contribution[2] - contribution[1]))[:TRACED_NEURONS]
    traced = trace_inputs(params, before, ids, segment_ids, on_mesh(classes), jnp.asarray(neurons))
    out |= {name: np.asarray(value) for name, value in traced.items()}
    out |= {"neuron_contribution": contribution, "traced_neurons": neurons, "classes": classes.sum((0, 2))}
    ranked = np.sort(contribution[2] - contribution[1])[::-1]
    logger.info(
        "ORIGIN %s full size %.1f stream %.1f neurons for half and 90%%: %s top %s",
        checkpoint.name,
        full,
        np.median(out["stream_norm"][ordinary > 0]),
        [int(np.searchsorted(np.cumsum(ranked), share * ranked.sum())) + 1 for share in (0.5, 0.9)],
        np.round(ranked[:5], 1).tolist(),
    )
    return out


def _run_local(config: SpikeOriginConfig) -> None:
    base = config.base
    if base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(base.tensorstore_cache_bytes)
    base.trainer.initialize()
    probe = probe_batch(base.data, config.num_rows, PROBE_SEQ_LEN)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    shared = {"tokens": probe.tokens, "segment_ids": probe.segment_ids, "sets": np.asarray(probe.sets)}
    with set_mesh(mesh):
        for checkpoint in config.checkpoints:
            arrays = shared | trace_checkpoint(config, checkpoint, probe, mesh)
            if jax.process_index() == 0:
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **arrays)
                with fsspec.open(prefix_join(config.output_path, f"{checkpoint.name}.npz"), "wb") as f:
                    f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_spike_origin(config: SpikeOriginConfig) -> None:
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

    def build_config(ctx: StepContext) -> SpikeOriginConfig:
        return SpikeOriginConfig(
            base=step.build_config(ctx),
            checkpoints=tuple(SpikeCheckpoint(*checkpoint) for checkpoint in checkpoints),
            spike_layer=46,
            num_rows=128,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_spike_origin, build_config=build_config)


if __name__ == "__main__":
    main()
