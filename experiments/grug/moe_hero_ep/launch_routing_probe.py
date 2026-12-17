# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How a hero checkpoint chooses experts: router logits against the load-balancing bias.

A token goes to the experts with the largest ``logit + bias``. The bias is the same for every token and is recomputed
each step to balance the load. Per layer, over the ordinary tokens of held-out text, the job saves:

- the spread over experts of the bias, of each expert's mean logit, and of what is left, which depends on the token;
- how many of the chosen experts each part would choose by itself, and how many survive the next step's bias;
- the gap between the last expert chosen and the first one left out;
- the size of the routed experts' input and output beside the stream and the shared experts' output;
- the chosen experts of some tokens, to see whether equal tokens go to equal experts.
"""

import dataclasses
import functools
import io
import logging
import operator
from collections.abc import Iterator
from dataclasses import dataclass
from unittest import mock

import click
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.experimental import multihost_utils
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from levanter.utils.activation import ActivationFunctionEnum
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep import model as hero_model
from experiments.grug.moe_hero_ep.exported_weights import INDEX_FILENAME, load_exported_params
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, probe_batch
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MAX_RETRIES,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, scan_layers_open
from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_AXES = ("replica_dcn", "data", "expert")
EOT_ID = 128_001
SAVED_ROWS = 64
"""Rows whose chosen experts are saved token by token."""


@dataclass(frozen=True)
class RoutingProbeConfig:
    base: NeuronAblationConfig
    num_rows: int
    checkpoints: tuple[tuple[str, str], ...]
    """(name, directory) of each training checkpoint or export."""
    next_bias_path: str | None
    """An npz of ``<step>|pending_qb_betas``: minus the bias that training would use on the next step. An export's
    bias already is that one, so None compares each checkpoint with itself."""
    output_path: str


def _checkpoint_step(checkpoint: str) -> str:
    return checkpoint.rstrip("/").rsplit("-", 1)[-1]


def _load_params(config: RoutingProbeConfig, checkpoint: str, mesh: Mesh) -> Transformer:
    base = config.base
    is_export = (StoragePath(checkpoint) / INDEX_FILENAME).exists()
    load = load_exported_params if is_export else load_checkpoint_params
    return load(base.model, checkpoint, mesh=mesh, mp=base.trainer.mp)


def _next_bias(config: RoutingProbeConfig, checkpoint: str, params: Transformer) -> np.ndarray:
    if config.next_bias_path is None:
        return np.asarray(jax.sharding.reshard(params.stacked_blocks.stacked.mlp.router_bias, P()), dtype=np.float32)
    with fsspec.open(config.next_bias_path, "rb") as f:
        return -np.load(io.BytesIO(f.read()))[f"{_checkpoint_step(checkpoint)}|pending_qb_betas"]


def run_probe(config: RoutingProbeConfig) -> Iterator[tuple[str, dict[str, np.ndarray]]]:
    """Each checkpoint's name and reads, skipping those already saved."""
    base = config.base
    k = base.model.num_experts_per_token
    probe = probe_batch(base.data, config.num_rows, PROBE_SEQ_LEN)
    ordinary = ((probe.tokens != BOS_ID) & (probe.tokens != EOT_ID)).astype(np.float32)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, P(_BATCH_AXES, *([None] * (x.ndim - 1))))
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    @jax.jit
    def run(params, ids, segment_ids, weight, mean_logits, next_bias):
        """``mean_logits`` [layer, expert] comes from an earlier call; only the choice from the token alone reads it."""
        flat = weight.reshape(-1)
        total = jnp.sum(flat)

        def average(x):
            return jnp.sum(x * flat) / total

        def shared_choices(a, b):
            """Mean share of the experts in ``a`` that are also in ``b``, both [token, k]."""
            return average(jnp.mean(jnp.any(a[:, :, None] == b[:, None, :], axis=-1), axis=-1))

        def layer(x, block, mask, is_global, mean_logits, next_bias):
            segments = None if mask.segment_ids is None else mask.segment_ids[0]
            attn_out = block.attn(
                block.attn_gated_norm(block.rms_attn(x)), mask, disable_rope=is_global, is_global=is_global
            )
            attn_out = block.sconv_attn(attn_out, segments) if block.sconv_attn is not None else attn_out
            x = x + attn_out
            mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
            seen = []
            top_k = hero_model._router_top_k

            def recorded(logits, count):
                seen.append(logits)
                return top_k(logits, count)

            valid = jnp.ones(x.shape[:2], dtype=bool, out_sharding=P(_BATCH_AXES, None))
            with mock.patch.object(hero_model, "_router_top_k", recorded):
                routed = block.mlp(mlp_in, valid)[0]
            (biased,) = seen
            bias = block.mlp.router_bias.astype(jnp.float32)
            logits = biased - bias
            centred = logits - jnp.mean(logits, axis=-1, keepdims=True)
            expert_mean = jnp.einsum("te,t->e", centred, flat, out_sharding=P()) / total
            expert_square = jnp.einsum("te,t->e", jnp.square(centred), flat, out_sharding=P()) / total
            ranked = top_k(biased, k + 1)
            chosen = ranked[:, :k]
            edge = jnp.take_along_axis(biased, ranked[:, k - 1 :], axis=-1)
            weights = jax.nn.sigmoid(jnp.take_along_axis(logits, chosen, axis=-1))
            load = jnp.einsum(
                "tke,t->e", jax.nn.one_hot(chosen, logits.shape[-1], dtype=jnp.float32), flat, out_sharding=P()
            )
            reads = {
                "bias": bias,
                "expert_mean_logit": expert_mean,
                "expert_logit_variance": expert_square - jnp.square(expert_mean),
                "load": load / (total * k),
                "same_without_bias": shared_choices(chosen, top_k(logits, k)),
                "same_from_bias_alone": shared_choices(chosen, top_k(jnp.broadcast_to(bias, logits.shape), k)),
                "same_from_token_alone": shared_choices(chosen, top_k(logits - mean_logits, k)),
                "same_with_next_bias": shared_choices(
                    chosen, top_k(logits + next_bias.astype(block.mlp.router_bias.dtype), k)
                ),
                "edge_gap": average(edge[:, 0] - edge[:, 1]),
                "combine_weight_spread": average(jnp.std(weights, axis=-1) / (jnp.mean(weights, axis=-1) + 1e-9)),
                "chosen": chosen.reshape(*ids.shape, k)[:SAVED_ROWS].astype(jnp.int16),
            }
            shared = jnp.zeros_like(routed)
            for expert in block.shared or ():
                shared = shared + expert(mlp_in, activation=ActivationFunctionEnum.silu)
            sizes = {"stream": x, "mlp_input": mlp_in, "routed_output": routed, "shared_output": shared}
            if block.mlp.w_latent_down is not None:
                sizes["latent_before_norm"] = jnp.einsum("bsd,dl->bsl", mlp_in, block.mlp.w_latent_down)
            for name, value in sizes.items():
                reads[f"norm_{name}"] = average(jnp.linalg.norm(value.astype(jnp.float32), axis=-1).reshape(-1))
            mlp_out = routed + shared
            mlp_out = block.sconv_mlp(mlp_out, segments) if block.sconv_mlp is not None else mlp_out
            return x + mlp_out, {name: jax.sharding.reshard(v, P()) for name, v in reads.items()}

        model = to_dropless(base.trainer.mp.cast_to_compute(params))
        return scan_layers_open(model, ids, segment_ids, layer, mean_logits, next_bias)[2]

    with set_mesh(mesh):
        arrays = tuple(on_mesh(x) for x in (probe.tokens, probe.segment_ids, ordinary))
        for name, checkpoint in config.checkpoints:
            # Process 0 decides, so every rank skips the same checkpoints.
            done = jax.process_index() == 0 and StoragePath(_result_path(config, name)).exists()
            if bool(multihost_utils.broadcast_one_to_all(np.int32(done))):
                continue
            params = _load_params(config, checkpoint, mesh)
            next_bias = _next_bias(config, checkpoint, params)
            first = run(params, *arrays, jnp.zeros(next_bias.shape), jnp.asarray(next_bias))
            mean_logits = jnp.asarray(np.asarray(first["expert_mean_logit"]))
            out = {name: np.asarray(v) for name, v in run(params, *arrays, mean_logits, jnp.asarray(next_bias)).items()}
            del params, first
            logger.info(
                "ROUTING %s same without bias %s",
                name,
                " ".join(f"{x:.3f}" for x in out["same_without_bias"]),
            )
            yield name, out | {"tokens": probe.tokens[:SAVED_ROWS], "ordinary": ordinary[:SAVED_ROWS]}


def _result_path(config: RoutingProbeConfig, name: str) -> str:
    return prefix_join(config.output_path, f"{name}.npz")


def _run_local(config: RoutingProbeConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    for name, arrays in run_probe(config):
        if jax.process_index() == 0:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            with fsspec.open(_result_path(config, name), "wb") as f:
                f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_routing_probe(config: RoutingProbeConfig) -> None:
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
@click.option("--next-bias", default=None, help="npz of <step>|pending_qb_betas; leave out for exports.")
@click.option(
    "--checkpoint", "checkpoints", required=True, multiple=True, type=(str, str), help="Name and checkpoint directory."
)
@click.option("--qk-mult", required=True, type=float, help="Attention scale the checkpoints trained with.")
@build_options
def main(
    run_id: str, next_bias: str | None, checkpoints: tuple[tuple[str, str], ...], qk_mult: float
) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoints[0][1], arms=())

    def build_config(ctx: StepContext) -> RoutingProbeConfig:
        base = step.build_config(ctx)
        return RoutingProbeConfig(
            base=dataclasses.replace(base, model=dataclasses.replace(base.model, qk_mult=qk_mult)),
            num_rows=256,
            checkpoints=checkpoints,
            next_bias_path=next_bias,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_routing_probe, build_config=build_config)


if __name__ == "__main__":
    main()
