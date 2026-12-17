# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a hero checkpoint's gated norms and short convolutions.

Every attention and MLP reads the stream through an RMS norm and a gate, ``sigmoid(up(silu(down(x))))`` per dimension.
Short convolutions over the last four tokens follow the attention output, the MLP output and the keys.

The job saves what each gate does (its mean and spread per dimension, and how much of the input it passes), the
convolution kernels, and how far each convolution moves its input. It then rescores fixed text with parts removed:

- ``static``: a gate is replaced by its per-dimension mean over ordinary tokens, so it no longer depends on the token.
- ``flat``: a gate is replaced by one number, its overall mean.
- ``own token``: a convolution keeps only its current-token tap.
"""

import contextlib
import dataclasses
import functools
import io
import json
import logging
import operator
from collections.abc import Callable
from dataclasses import dataclass
from unittest import mock

import click
import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.experimental import multihost_utils
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep import model as hero_model
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN
from experiments.grug.moe_hero_ep.launch_head_probe import HeadRows, head_rows, probe_batch
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MAX_RETRIES,
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, block_outputs, scan_layers_open
from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_AXES = ("replica_dcn", "data", "expert")
EOT_ID = 128_001
GATES = {"attn": ("attn_gated_norm", "rms_attn"), "mlp": ("mlp_gated_norm", "rms_mlp")}
CONVS: dict[str, Callable] = {
    "attn": lambda block: block.sconv_attn.weight,
    "mlp": lambda block: block.sconv_mlp.weight,
    "keys": lambda block: block.attn.sconv_k.weight,
}
EARLY_LAYERS = 17
GATE_LEVELS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
"""Quantiles of the per-dimension mean gate and of the share of the input's norm that passes."""


@dataclass(frozen=True)
class GateProbeConfig:
    base: NeuronAblationConfig
    num_rows: int
    output_path: str


def _gate(gated_norm, x: jax.Array) -> jax.Array:
    x = x.astype(jnp.float32)
    hidden = jax.nn.silu(jnp.einsum("bsd,dr->bsr", x, gated_norm.w_down.astype(jnp.float32)))
    return jax.nn.sigmoid(jnp.einsum("bsr,rd->bsd", hidden, gated_norm.w_up.astype(jnp.float32)))


@contextlib.contextmanager
def recorded_convs(calls: list[tuple[jax.Array, jax.Array]]):
    """Append each short convolution's (input, output) to ``calls``."""
    kernel = hero_model.short_conv

    def short_conv(weight, x, segment_ids, **kwargs):
        out = kernel(weight, x, segment_ids, **kwargs)
        calls.append((x, out))
        return out

    with mock.patch.object(hero_model, "short_conv", short_conv):
        yield


def gate_and_conv_statistics(config: GateProbeConfig, params: Transformer, rows: HeadRows, on_mesh) -> dict:
    """Per layer, over the ordinary tokens of real rows."""
    base = config.base
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    real = (rows.groups == 0)[:, None] & (rows.tokens != BOS_ID) & (rows.tokens != EOT_ID)

    @jax.jit
    def run(params, ids, segment_ids, weight):
        total = jnp.sum(weight)

        def per_dimension(x):
            return jnp.einsum("bsd,bs->d", x, weight, out_sharding=P()) / total

        def gate_stats(gated_norm, normed):
            gate = _gate(gated_norm, normed)
            passed = jnp.linalg.norm(gate * normed.astype(jnp.float32), axis=-1) / (
                jnp.linalg.norm(normed.astype(jnp.float32), axis=-1) + 1e-9
            )
            return {
                "mean": per_dimension(gate),
                "mean_square": per_dimension(jnp.square(gate)),
                "closed": jnp.sum(jnp.mean(gate < 0.01, axis=-1) * weight) / total,
                "open": jnp.sum(jnp.mean(gate > 0.99, axis=-1) * weight) / total,
                "passed": jax.sharding.reshard(passed, P()),
            }

        def layer(x, block, mask, is_global):
            calls: list[tuple[jax.Array, jax.Array]] = []
            with recorded_convs(calls):
                attn_out, mlp_out = block_outputs(block, x, mask, is_global)
            (keys_in, keys_out), (attn_in, _), (mlp_in, _) = calls
            stats = {f"gate_attn_{k}": v for k, v in gate_stats(block.attn_gated_norm, block.rms_attn(x)).items()}
            after_attn = x + attn_out
            mlp_gate = gate_stats(block.mlp_gated_norm, block.rms_mlp(after_attn))
            stats |= {f"gate_mlp_{k}": v for k, v in mlp_gate.items()}
            for name, before, after in (
                ("keys", keys_in, keys_out),
                ("attn", attn_in, attn_out),
                ("mlp", mlp_in, mlp_out),
            ):
                before, after = before.astype(jnp.float32), after.astype(jnp.float32)
                size = jnp.linalg.norm(before, axis=-1) + 1e-9
                for key, value in (
                    ("moved", jnp.linalg.norm(after - before, axis=-1) / size),
                    ("gain", jnp.linalg.norm(after, axis=-1) / size),
                ):
                    stats[f"conv_{name}_{key}"] = jnp.sum(value * weight) / total
            return after_attn + mlp_out, stats

        model = to_dropless(base.trainer.mp.cast_to_compute(params))
        start, end, stats = scan_layers_open(model, ids, segment_ids, layer)
        del start
        stats |= {f"gate_final_{k}": v for k, v in gate_stats(model.final_gated_norm, model.final_norm(end)).items()}
        return {name: jax.sharding.reshard(value, P()) for name, value in stats.items()}

    arrays = (rows.tokens, rows.segment_ids, real.astype(np.float32))
    out = {name: np.asarray(x) for name, x in run(params, *(on_mesh(x) for x in arrays)).items()}
    for name in [name for name in out if name.endswith("_passed")]:
        per_layer = out[name].reshape(-1, *rows.tokens.shape)[:, real]
        out[name] = np.quantile(per_layer, GATE_LEVELS, axis=1).T
    return out


def with_fixed_gates(params: Transformer, means: dict[str, np.ndarray], layers: np.ndarray) -> Transformer:
    """Replace the gates of some layers: ``means`` gives each site's [layer, D] values, ``layers`` is a boolean [layer].

    A gate with a zero ``w_down`` is one half everywhere, so the RMS norm's weight can carry the fixed gate.
    """
    stacked = params.stacked_blocks.stacked
    for site, values in means.items():
        gate_name, norm_name = GATES[site]
        gate, norm = getattr(stacked, gate_name), getattr(stacked, norm_name)
        keep = jnp.asarray(~layers, gate.w_down.dtype)[:, None, None]
        factor = np.where(layers[:, None], 2 * values, 1.0).astype(np.float32)
        gate = dataclasses.replace(gate, w_down=gate.w_down * keep)
        norm = dataclasses.replace(norm, weight=norm.weight * jnp.asarray(factor))
        stacked = dataclasses.replace(stacked, **{gate_name: gate, norm_name: norm})
    return eqx.tree_at(lambda m: m.stacked_blocks.stacked, params, stacked)


def with_own_token_convs(params: Transformer, sites: tuple[str, ...], layers: np.ndarray) -> Transformer:
    for site in sites:

        def where(model, site=site):
            return CONVS[site](model.stacked_blocks.stacked)

        weight = where(params)
        keep = np.ones(weight.shape[:2], np.float32)
        keep[layers, 1:] = 0.0
        params = eqx.tree_at(where, params, weight * jnp.asarray(keep)[:, :, None])
    return params


def build_edits(num_layers: int, means: dict[str, np.ndarray]) -> dict[str, Callable[[Transformer], Transformer]]:
    """Every edit by name: whole-network ones first, then one layer at a time."""
    every, early = np.ones(num_layers, bool), np.arange(num_layers) < EARLY_LAYERS
    spans = {"all": every, "early": early, "late": ~early}
    spans |= {f"layer{i}": np.arange(num_layers) == i for i in range(num_layers)}
    flat = {site: np.full_like(values, values.mean()) for site, values in means.items()}
    edits: dict[str, Callable[[Transformer], Transformer]] = {"baseline": lambda params: params}
    for span, layers in spans.items():
        for site in GATES:
            for kind, values in (("static", means), ("flat", flat)):
                if kind == "flat" and span.startswith("layer"):
                    continue
                edits[f"gate-{site}-{kind}-{span}"] = functools.partial(
                    with_fixed_gates, means={site: values[site]}, layers=layers
                )
        for site in CONVS:
            edits[f"conv-{site}-{span}"] = functools.partial(with_own_token_convs, sites=(site,), layers=layers)
        if not span.startswith("layer"):
            edits[f"conv-every-{span}"] = functools.partial(with_own_token_convs, sites=tuple(CONVS), layers=layers)
            edits[f"gate-both-static-{span}"] = functools.partial(with_fixed_gates, means=means, layers=layers)
    return edits


def run_probe(config: GateProbeConfig) -> None:
    base = config.base
    real = probe_batch(base.data, base.eval_tokens_per_batch // PROBE_SEQ_LEN, PROBE_SEQ_LEN)
    rows = head_rows(real, config.num_rows, PROBE_SEQ_LEN, seed=0)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    is_main = jax.process_index() == 0

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, P(_BATCH_AXES, *([None] * (x.ndim - 1))))
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    @jax.jit
    def row_losses(model, ids, segment_ids, loss_weight):
        mask = AttentionMask.causal().with_segment_ids(segment_ids)
        model = to_dropless(base.trainer.mp.cast_to_compute(model))
        losses = model.next_token_loss(ids, None, mask=mask, reduction="none")
        return jax.sharding.reshard(jnp.sum(losses * loss_weight, axis=1) / jnp.sum(loss_weight, axis=1), P())

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        stats = gate_and_conv_statistics(config, params, rows, on_mesh)
        stacked = params.stacked_blocks.stacked
        weights = {f"kernel_{site}": where(stacked) for site, where in CONVS.items()}
        weights |= {f"norm_weight_{site}": getattr(stacked, norm).weight for site, (_, norm) in GATES.items()}
        weights["norm_weight_final"] = params.final_norm.weight
        stats |= {name: np.asarray(jax.jit(lambda x: jax.sharding.reshard(x, P()))(x)) for name, x in weights.items()}
        if is_main:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, levels=np.asarray(GATE_LEVELS), **stats)
            with fsspec.open(prefix_join(config.output_path, "gates.npz"), "wb") as f:
                f.write(buffer.getvalue())
        means = {site: stats[f"gate_{site}_mean"] for site in GATES}
        arrays = tuple(on_mesh(x) for x in (rows.tokens, rows.segment_ids, rows.loss_weight))
        for name, edit in build_edits(base.model.num_layers, means).items():
            path = StoragePath(prefix_join(config.output_path, f"edits/{name}.json"))
            if bool(multihost_utils.broadcast_one_to_all(np.int32(is_main and path.exists()))):
                continue
            losses = np.asarray(row_losses(edit(params), *arrays))
            if is_main:
                path.write_text(json.dumps({"losses": losses.tolist(), "groups": rows.groups.tolist()}))
                logger.info("GATES %s real %.4f", name, losses[rows.groups == 0].mean())


def _run_local(config: GateProbeConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    run_probe(config)
    levanter.tracker.current_tracker().finish()


def run_gate_probe(config: GateProbeConfig) -> None:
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

    def build_config(ctx: StepContext) -> GateProbeConfig:
        return GateProbeConfig(base=step.build_config(ctx), num_rows=256, output_path=ctx.output_path)

    return dataclasses.replace(step, run=run_gate_probe, build_config=build_config)


if __name__ == "__main__":
    main()
