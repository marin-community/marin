# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Trace the windows on which the hero's late residual spike fails to cancel.

These forwards do NOT mask attention across documents, unlike training and the evals: the collapse was found that way.

On most tokens layer 46's MLP writes a large, nearly constant vector and layer 47's attention writes its negative. This
job scores the branch ablation's probe windows token by token and records both writes along that vector, then scores
them again with the two writers frozen at their means and with a start-of-text token put first. It also compares the
three on every 65K window, in chunks.

To find what triggers a collapse it then plants special tokens at the start of every probe window (``plantings``).
"""

import asyncio
import dataclasses
import functools
import io
import logging
from dataclasses import dataclass

import click
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax import Axis
from haliax.partitioning import set_mesh
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.edited_transformer import LayerEdits, edited_layer, edited_model
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, BranchMeans, probe_batch, without
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, scan_layers_open
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)


EOT_ID = 128001
END_OF_TURN_ID = 128009
NUM_FIRST_POSITIONS = 8
SCORED_FROM = 64
"""Planted windows are scored after this position, past the planted tokens."""
UNCANCELLED = 600.0
"""A token counts as uncancelled when the two writes leave more than this along the spike's direction."""


def plantings() -> dict[str, dict[int, int]]:
    """Tokens to write over a window's first positions, by name."""
    plans: dict[str, dict[int, int]] = {"nothing": {}, "bos@0": {0: BOS_ID}, "bos@0,1": {0: BOS_ID, 1: BOS_ID}}
    for i in range(7):
        plans[f"eot,bos@{i}"] = {i: EOT_ID, i + 1: BOS_ID}
        plans[f"eot@{i}"] = {i: EOT_ID}
        plans[f"end-of-turn@{i}"] = {i: END_OF_TURN_ID}
        if i > 0:
            plans[f"bos@0 eot,bos@{i}"] = {0: BOS_ID, i: EOT_ID, i + 1: BOS_ID}
            plans[f"bos@0 eot@{i}"] = {0: BOS_ID, i: EOT_ID}
            plans[f"bos@{i}"] = {i: BOS_ID}
    return plans


@dataclass(frozen=True)
class CollapseProbeConfig:
    base: NeuronAblationConfig
    means_path: str
    spike_layer: int
    probe_rows: int
    output_path: str


def behind_bos(tokens: np.ndarray) -> np.ndarray:
    """``tokens`` moved one place right behind a start-of-text token; the loss at column i is for token i."""
    return np.concatenate([np.full((len(tokens), 1), BOS_ID, tokens.dtype), tokens[:, :-1]], axis=1)


def trace(config: CollapseProbeConfig) -> dict[str, np.ndarray]:
    base, spike = config.base, config.spike_layer
    num_layers, hidden_dim, num_heads = base.model.num_layers, base.model.hidden_dim, base.model.num_heads
    with fsspec.open(config.means_path, "rb") as f:
        saved = np.load(io.BytesIO(f.read()))
        means = BranchMeans(**{field.name: saved[field.name] for field in dataclasses.fields(BranchMeans)})
    probe = probe_batch(base.data, config.probe_rows, PROBE_SEQ_LEN)
    tokens, row_sets = probe.tokens, probe.sets
    long_rows = base.eval_tokens_per_batch // base.seq_len
    long_sets_available = base.data.tagged_eval_sets(Axis("position", base.seq_len))
    available = sum(asyncio.run(dataset.async_len()) for dataset, _ in long_sets_available)
    long_probe = probe_batch(base.data, available, base.seq_len)
    long_tokens, long_sets = long_probe.tokens, long_probe.sets
    padding = -available % long_rows
    direction = means.mlp[spike, 0] / np.linalg.norm(means.mlp[spike, 0])

    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute

    def on_mesh(x):
        return jax.make_array_from_callback(x.shape, sharding, lambda index: x[index])

    def replicated(x):
        return jax.sharding.reshard(x, P())

    @jax.jit
    def losses(model, ids):
        model = to_dropless(cast(model))
        return replicated(model.next_token_loss(ids, None, mask=AttentionMask.causal(), reduction="none"))

    @jax.jit
    def spike_reads(params, ids):
        is_bos = ids == BOS_ID
        nothing = jax.tree.map(lambda x: jnp.asarray(x[0]), LayerEdits.none(1, hidden_dim, num_heads))

        def along(x):
            return jnp.einsum("bsd,d->bs", x.astype(jnp.float32), jnp.asarray(direction))

        def norm(x):
            return jnp.linalg.norm(x.astype(jnp.float32), axis=-1)

        def layer(x, block, mask, is_global):
            after, _, out = edited_layer(block, nothing, is_bos, x, mask, is_global, is_global)
            reads = {"attn_along": along(out["attn"]), "mlp_along": along(out["mlp"]), "stream_norm": norm(after)}
            return after, {**reads, "attn_norm": norm(out["attn"]), "mlp_norm": norm(out["mlp"])}

        reads = scan_layers_open(to_dropless(cast(params)), ids, None, layer)[2]
        per_token = {
            "mlp_along": reads["mlp_along"][spike],
            "mlp_norm": reads["mlp_norm"][spike],
            "attn_along": reads["attn_along"][spike + 1],
            "attn_norm": reads["attn_norm"][spike + 1],
            "norm_before": reads["stream_norm"][spike - 1],
            "norm_after": reads["stream_norm"][spike + 1],
            "first_norms": jnp.moveaxis(reads["stream_norm"][:, :, :NUM_FIRST_POSITIONS], 0, 1),
        }
        per_layer = {f"row_mean_{name}": jnp.mean(x, axis=2) for name, x in reads.items()}
        return {name: replicated(x) for name, x in (per_token | per_layer).items()}

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        edits = LayerEdits.none(num_layers, hidden_dim, num_heads)
        without(("routed", (spike,)), ("shared", (spike,)), ("attn", (spike + 1,)), mean=True)(edits, means)
        replicas = jax.sharding.NamedSharding(mesh, P())
        edits = jax.tree.map(lambda x: jax.make_array_from_callback(x.shape, replicas, lambda index: x[index]), edits)
        frozen = edited_model(params, edits, base.model.num_experts_per_token)

        ids = on_mesh(tokens)
        out = {"tokens": tokens, "sets": np.asarray(row_sets)}
        out |= {name: np.asarray(x) for name, x in spike_reads(params, ids).items()}
        out["loss"] = np.asarray(losses(params, ids))
        out["loss_frozen"] = np.asarray(losses(frozen, ids))
        out["loss_with_bos"] = np.asarray(losses(params, on_mesh(behind_bos(tokens))))

        plans = plantings()
        planted: dict[str, list[np.ndarray]] = {"loss": [], "uncancelled": [], "first_norms": []}
        for name, plan in plans.items():
            changed = tokens.copy()
            for position, token in plan.items():
                changed[:, position] = token
            batch = on_mesh(changed)
            reads = {key: np.asarray(x) for key, x in spike_reads(params, batch).items()}
            planted["loss"].append(np.asarray(losses(params, batch))[:, SCORED_FROM:-1].mean(axis=1))
            left = np.abs(reads["mlp_along"] + reads["attn_along"])[:, SCORED_FROM:]
            planted["uncancelled"].append((left > UNCANCELLED).mean(axis=1, dtype=np.float32))
            planted["first_norms"].append(np.median(reads["first_norms"], axis=0))
            logger.info("PLANTED %s median loss %.3f", name, np.median(planted["loss"][-1]))
        out["planted_names"] = np.asarray(list(plans))
        out |= {f"planted_{name}": np.stack(parts) for name, parts in planted.items()}

        chunks: dict[str, list[np.ndarray]] = {"long_loss": [], "long_loss_frozen": [], "long_loss_with_bos": []}
        padded = np.concatenate([long_tokens, long_tokens[:padding]])
        for start in range(0, len(padded), long_rows):
            rows = padded[start : start + long_rows]
            for name, model, batch in (
                ("long_loss", params, rows),
                ("long_loss_frozen", frozen, rows),
                ("long_loss_with_bos", params, behind_bos(rows)),
            ):
                token_losses = np.array(losses(model, on_mesh(batch)))
                token_losses[:, -1] = np.nan  # no target
                chunks[name].append(np.nanmean(token_losses.reshape(long_rows, -1, PROBE_SEQ_LEN), axis=2))
        out |= {name: np.concatenate(parts)[:available] for name, parts in chunks.items()}
        out["long_sets"] = np.asarray(long_sets)
        out["long_first_tokens"] = long_tokens[:, :NUM_FIRST_POSITIONS]
    return {name: x.astype(np.float16) if x.dtype == np.float32 else x for name, x in out.items()}


def _run_local(config: CollapseProbeConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    arrays = trace(config)
    if jax.process_index() == 0:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        path = prefix_join(config.output_path, "collapse.npz")
        with fsspec.open(path, "wb") as f:
            f.write(buffer.getvalue())
        logger.info("COLLAPSE %s %d bytes", path, buffer.tell())
    levanter.tracker.current_tracker().finish()


def run_collapse_probe(config: CollapseProbeConfig) -> None:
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
@click.option("--means", required=True, help="means.npz written by launch_branch_ablation.")
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@click.option("--spike-layer", default=46, show_default=True, help="Layer whose MLP output the next attention cancels.")
@build_options
def main(run_id: str, means: str, checkpoint: str, spike_layer: int) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> CollapseProbeConfig:
        base = step.build_config(ctx)
        return CollapseProbeConfig(
            base=base,
            means_path=means,
            spike_layer=spike_layer,
            probe_rows=base.eval_tokens_per_batch // PROBE_SEQ_LEN,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_collapse_probe, build_config=build_config)


if __name__ == "__main__":
    main()
