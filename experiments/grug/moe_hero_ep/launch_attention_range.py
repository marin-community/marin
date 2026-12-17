# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how far back the hero's late global heads reach, and how far back they need to.

On 65K windows of validation text the job measures two things for each chosen global layer:

- Where every head's attention and its written output come from, by distance to the key. Output is counted along the
  head's total output for that token, so the parts add up to the output's size and cancelling parts subtract.
- The loss when the layer, alone or with others, may only attend a fixed number of tokens back. A document's first
  tokens always stay readable, because heads park there and layer 47 needs them to cancel layer 46's vector.

It also saves attention maps, averaged into coarse blocks for whole windows and exact for the first tokens of a row.
"""

import dataclasses
import functools
import io
import logging
import operator
from dataclasses import dataclass
from enum import StrEnum
from unittest import mock

import click
import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import align_kv_heads
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep import model as hero_model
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
from experiments.grug.moe_hero_ep.launch_spike_probe import document_mask
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_AXES = ("replica_dcn", "data", "expert")
_BATCH_SPEC = P(_BATCH_AXES, None)
_PER_ROW = P(_BATCH_AXES, None, None, None)
DOCUMENT_START = 4
"""Keys this early in their document are counted apart from the distances, and no cutoff hides them."""
DEPTH_EDGES = (1024, 8192, 32768)
"""Queries are grouped by how far into their document they are, since that bounds how far back they can look."""


class Cutoff(StrEnum):
    """What happens to keys beyond the cutoff."""

    HIDE = "hide"
    """They leave the softmax, so the nearer keys take over their attention."""
    DROP = "drop"
    """They keep their attention but pass nothing on, so the nearer keys contribute exactly what they did."""


@dataclass(frozen=True)
class AttentionRangeConfig:
    base: NeuronAblationConfig
    seq_len: int
    layers: tuple[int, ...]
    cut_together: tuple[tuple[int, ...], ...]
    """Sets of layers that get the same cutoff at once."""
    windows: tuple[int, ...]
    cutoff: Cutoff
    num_rows: int
    candidate_rows: int
    """Half of the rows are taken evenly from these, and half are those with the most tokens deep in a document."""
    query_stride: int
    query_chunk: int
    map_rows: int
    map_blocks: int
    start_tokens: int
    output_path: str


def from_document_start(segment_ids):
    position = jnp.arange(segment_ids.shape[1])
    is_first = segment_ids != jnp.pad(segment_ids, ((0, 0), (1, 0)), constant_values=-1)[:, :-1]
    return position - jax.lax.cummax(jnp.where(is_first, position, 0), axis=1)


def pick_rows(segment_ids: np.ndarray, num_rows: int) -> np.ndarray:
    """Half evenly spaced, half with the most tokens in the last depth group. The evenly spaced ones come first."""
    changed = np.diff(segment_ids, axis=1, prepend=-1) != 0
    position = np.arange(segment_ids.shape[1])
    depth = position - np.maximum.accumulate(np.where(changed, position, 0), axis=1)
    even = np.linspace(0, len(segment_ids) - 1, num_rows // 2).round().astype(int)
    by_depth = np.argsort(-(depth >= DEPTH_EDGES[-1]).sum(1), kind="stable")
    deep = by_depth[~np.isin(by_depth, even)][: num_rows - len(even)]
    return np.concatenate([even, deep])


def chunk_attention(q, k, queries, lower, readable=None):
    """Attention of the queries at ``queries``, [B, H, Q, K], optionally over the ``readable`` keys only."""
    position = jnp.arange(k.shape[1])
    allowed = (position <= queries[:, None]) & (position >= lower[:, queries, None])
    if readable is not None:
        allowed = allowed & readable
    # Padding may attend to nothing at all, which would make its softmax NaN. It attends to itself instead.
    allowed = allowed | (position == queries[:, None])
    scores = jnp.einsum("bqhd,bkhd->bhqk", q[:, queries], k) / np.sqrt(q.shape[-1])
    return jax.nn.softmax(jnp.where(allowed[:, None], scores, -jnp.inf), axis=-1)


def cut_attention(window: int, cutoff: Cutoff, from_start, query_chunk: int):
    """A stand-in for the model's attention backend that gets nothing from more than ``window`` tokens back."""

    def attention(q, k, v, mask, **_):
        dtype = v.dtype
        q, k, v = (jax.sharding.reshard(t, _PER_ROW).astype(jnp.float32) for t in (q, k, v))
        k, v = (align_kv_heads(t, num_q_heads=q.shape[2]) for t in (k, v))

        def one(queries):
            near = queries[:, None] - jnp.arange(k.shape[1]) < window
            readable = near | (from_start[:, None, :] < DOCUMENT_START)
            hidden = readable if cutoff == Cutoff.HIDE else None
            weights = chunk_attention(q, k, queries, mask.fa4_bounds[0], hidden) * readable[:, None]
            return jnp.einsum("bhqk,bkhd->bqhd", weights, v)

        found = jax.lax.map(one, jnp.arange(q.shape[1]).reshape(-1, query_chunk))
        return jnp.moveaxis(found, 0, 1).reshape(q.shape).astype(dtype)

    return attention


def measure(config: AttentionRangeConfig) -> dict[str, np.ndarray]:
    base, seq_len = config.base, config.seq_len
    num_heads, head_dim = base.model.num_heads, base.model.inferred_head_dim
    num_layers = base.model.num_layers
    probe = probe_batch(base.data, config.candidate_rows, seq_len)
    picked = pick_rows(probe.segment_ids, config.num_rows)
    tokens, segments = probe.tokens[picked], probe.segment_ids[picked]
    weight = (probe.loss_weight[picked] * (tokens != BOS_ID)).astype(np.float32)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    num_bins = int(np.ceil(np.log2(seq_len))) + 1
    schedule = np.asarray(hero_model._long_layer_schedule(num_layers, base.model.global_every))
    # Sources: self, then distances [1, 2), [2, 4), [4, 8) and so on, then the document's first token and the next few.
    first_token, next_tokens = num_bins, num_bins + 1
    num_sources = num_bins + 2

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def replicated(tree):
        return jax.tree.map(lambda x: jax.sharding.reshard(x, P()), tree)

    def block_of(model, at):
        return jax.tree.map(lambda leaf: leaf[at], model.stacked_blocks.stacked)

    def mask_of(segment_ids, at):
        is_global = bool(schedule[at])
        return document_mask(base.model.sliding_window, segment_ids, is_global), jnp.array(is_global)

    @functools.partial(jax.jit, static_argnames="count")
    def first_layers(params, ids, segment_ids, count: int):
        model = to_dropless(cast(params))
        blocks = jax.tree.map(lambda leaf: leaf[:count], model.stacked_blocks.stacked)
        below = eqx.tree_at(lambda m: m.stacked_blocks.stacked, model, blocks)

        def layer(x, block, mask, is_global):
            attn_out, mlp_out = block_outputs(block, x, mask, is_global)
            return x + attn_out + mlp_out, None

        return scan_layers_open(below, ids, segment_ids, layer)[1]

    @functools.partial(jax.jit, static_argnames=("at", "window"))
    def run_layer(params, x, segment_ids, at: int, window: int | None):
        block = block_of(to_dropless(cast(params)), at)
        if window is None:
            attn_out, mlp_out = block_outputs(block, x, *mask_of(segment_ids, at))
        else:
            edited = cut_attention(window, config.cutoff, from_document_start(segment_ids), config.query_chunk)
            with mock.patch.object(hero_model, "attention", edited):
                attn_out, mlp_out = block_outputs(block, x, *mask_of(segment_ids, at))
        return x + attn_out + mlp_out

    @jax.jit
    def token_losses(params, x, ids):
        model = cast(params)
        losses = hero_model.fused_linear_softmax_cross_entropy_loss(
            model.final_gated_norm(model.final_norm(x)),
            model.output_proj,
            jnp.pad(ids[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32),
            weight=None,
            reduction="none",
            logsumexp_weight=None,
            dtype=jnp.float32,
            implementation="xla_fast_bwd",
            block_sizes=hero_model._CE_BLOCK_SIZES,
        )
        return jax.sharding.reshard(losses, P())

    def head_reads(params, x, segment_ids, at):
        block = block_of(to_dropless(cast(params)), at)
        normed = block.attn_gated_norm(block.rms_attn(x))
        mask, is_global = mask_of(segment_ids, at)
        calls: list[tuple[jax.Array, ...]] = []
        with recorded_attention(calls):
            block.attn(normed, mask, disable_rope=is_global, is_global=is_global)
        ((q, k, v, _),) = calls
        q, k, v = (jax.sharding.reshard(t, _PER_ROW).astype(jnp.float32) for t in (q, k, v))
        k, v = (align_kv_heads(t, num_q_heads=num_heads) for t in (k, v))
        gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dh->bsh", normed, block.attn.attn_gate).astype(jnp.float32))
        w_o = jax.sharding.reshard(block.attn.w_o, P(None, None)).astype(jnp.float32)
        w_o = w_o.reshape(num_heads, head_dim, -1)
        return q, k, v, gate, jnp.einsum("hdm,hem->hde", w_o, w_o), mask.fa4_bounds[0]

    @functools.partial(jax.jit, static_argnames="at")
    def where_from(params, x, ids, segment_ids, weights, at: int):
        """Per depth group, head and source: attention and output, over all keys and over copy targets."""
        q, k, v, gate, gram, lower = head_reads(params, x, segment_ids, at)
        from_start = from_document_start(segment_ids)
        previous = jnp.pad(ids, ((0, 0), (1, 0)), constant_values=-1)[:, :-1]
        position = jnp.arange(seq_len)
        depth = jnp.sum(from_start[..., None] >= jnp.asarray(DEPTH_EDGES), axis=-1)
        group = jax.nn.one_hot(depth, len(DEPTH_EDGES) + 1, dtype=jnp.float32) * weights[..., None]

        def one(queries):
            attention = chunk_attention(q, k, queries, lower)
            distance = jnp.maximum(queries[:, None] - position, 0)
            by_distance = jnp.where(distance == 0, 0, jnp.floor(jnp.log2(jnp.maximum(distance, 1) + 0.5)) + 1)
            source = jnp.where(from_start[:, None] < DOCUMENT_START, next_tokens, by_distance.astype(jnp.int32))
            source = jnp.where(from_start[:, None] == 0, first_token, source)
            source = jnp.where(distance == 0, 0, source)
            # The key that followed an earlier use of the query's token.
            is_target = (previous[:, None, :] == ids[:, queries, None]) & (distance > 0)
            own, g = v[:, queries], gate[:, queries]
            own_square = jnp.sum(own * own, axis=-1, keepdims=True) + 1e-6

            def written(selected):
                found = jnp.einsum("bhqk,bkhd->bqhd", selected, v)
                return g[..., None] * (found - jnp.sum(found * own, axis=-1, keepdims=True) / own_square * own)

            total = written(attention)
            along = jnp.einsum("bqhd,hde->bqhe", total, gram)
            size = jnp.sqrt(jnp.maximum(jnp.sum(along * total, axis=-1), 1e-12))
            w = group[:, queries]

            def from_source(at_source):
                def sums(chosen):
                    selected = attention * chosen[:, None]
                    part = jnp.sum(written(selected) * along, axis=-1) / size
                    both = jnp.stack([jnp.moveaxis(jnp.sum(selected, axis=-1), 1, 2), part])
                    return jnp.einsum("nbqh,bqc->nch", both, w, out_sharding=P())

                here = source == at_source
                return jnp.stack([sums(here), sums(here & is_target)], axis=1)

            return {
                "sources": jax.lax.map(from_source, jnp.arange(num_sources)),  # [source, 2, all or target, C, H]
                "size": jnp.einsum("bqh,bqc->ch", size, w, out_sharding=P()),
                "tokens": jnp.einsum("bqc->c", w, out_sharding=P()),
            }

        queries = jnp.arange(config.query_stride - 1, seq_len, config.query_stride)
        stats = jax.lax.map(one, queries.reshape(-1, config.query_chunk))
        return jax.tree.map(lambda t: jnp.sum(t, axis=0), stats)

    @functools.partial(jax.jit, static_argnames="at")
    def maps(params, x, segment_ids, at: int):
        q, k, _, _, _, lower = head_reads(params, x, segment_ids, at)
        keys_per_block = seq_len // config.map_blocks

        def one(queries):
            attention = chunk_attention(q, k, queries, lower)
            pooled = attention.reshape(*attention.shape[:3], config.map_blocks, keys_per_block).sum(-1)
            return jnp.mean(pooled, axis=2)

        step = min(config.query_stride, keys_per_block)
        queries = jnp.arange(step - 1, seq_len, step).reshape(config.map_blocks, -1)
        coarse = jnp.moveaxis(jax.lax.map(one, queries), 0, 2)
        start = chunk_attention(q, k, jnp.arange(config.start_tokens), lower)
        chosen = jnp.arange(config.num_rows - config.map_rows, config.num_rows)
        return {
            "map": replicated(coarse)[chosen],
            "start_map": replicated(start[..., : config.start_tokens])[chosen],
        }

    out = {
        "tokens": tokens,
        "segment_ids": segments,
        "weight": weight,
        "sets": np.asarray(probe.sets)[picked],
        "layers": np.asarray(config.layers),
        "windows": np.asarray(config.windows),
        "depth_edges": np.asarray(DEPTH_EDGES),
    }

    def save():
        if jax.process_index() != 0:
            return
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **out)
        with fsspec.open(prefix_join(config.output_path, "range.npz"), "wb") as f:
            f.write(buffer.getvalue())

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        ids, segment_ids, weights = on_mesh(tokens), on_mesh(segments), on_mesh(weight)
        first = min(config.layers)
        start = first_layers(params, ids, segment_ids, first)

        def losses_with(cut: tuple[int, ...], window: int | None) -> np.ndarray:
            x = start
            for at in range(first, num_layers):
                x = run_layer(params, x, segment_ids, at, window if at in cut else None)
            return np.asarray(token_losses(params, x, ids))

        x = start
        for at in range(first, num_layers):
            if at in config.layers:
                stats = jax.tree.map(np.asarray, where_from(params, x, ids, segment_ids, weights, at))
                stats |= jax.tree.map(np.asarray, maps(params, x, segment_ids, at))
                out |= {f"{name}/{at}": value for name, value in stats.items()}
                logger.info("RANGE layer %d measured", at)
                save()
            x = run_layer(params, x, segment_ids, at, None)
        out["loss/full"] = np.asarray(token_losses(params, x, ids))
        del x
        for cut in config.cut_together:
            for window in config.windows:
                losses = losses_with(cut, window)
                out[f"loss/{'+'.join(map(str, cut))}/{window}"] = losses
                change = np.average(losses - out["loss/full"], weights=weight)
                logger.info("RANGE layers %s cut to %d loss change %+.4f", cut, window, change)
            save()
    return out


def _run_local(config: AttentionRangeConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    measure(config)
    levanter.tracker.current_tracker().finish()


def run_attention_range(config: AttentionRangeConfig) -> None:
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
@click.option(
    "--cutoff",
    type=click.Choice([str(c) for c in Cutoff]),
    required=True,
    help="What happens to keys beyond the cutoff.",
)
@build_options
def main(run_id: str, checkpoint: str, cutoff: str) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> AttentionRangeConfig:
        return AttentionRangeConfig(
            base=step.build_config(ctx),
            seq_len=65536,
            layers=(39, 43, 47),
            cut_together=((47,), (43,), (39,), (39, 43)),
            # The first leaves only the document's first tokens. The last one hides nothing:
            # it checks the stand-in attention against the model's own.
            windows=(1, 16, 64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536),
            cutoff=Cutoff(cutoff),
            num_rows=64,
            candidate_rows=256,
            query_stride=16,
            query_chunk=128,
            map_rows=8,
            map_blocks=128,
            start_tokens=96,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_attention_range, build_config=build_config)


if __name__ == "__main__":
    main()
