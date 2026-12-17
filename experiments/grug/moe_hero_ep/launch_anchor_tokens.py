# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask what the hero's last attention learns from the first tokens of a document.

Most of that layer's output comes from a document's first four tokens. This job tests whether those tokens tell it
anything about the document, or only serve as fixed reference points (anchors):

- Score the model with the anchors' keys and values replaced by their averages over other documents.
- Score it with chosen heads able to read nothing but those averages, which turns attention into a small lookup table.
- Record how each head splits its attention over the anchors, beside the size of the vector layer 46 writes.
- Follow how alike the stream at each early position is between documents, layer by layer.
"""

import dataclasses
import functools
import io
import logging
import operator
from dataclasses import dataclass
from unittest import mock

import click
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
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, probe_batch
from experiments.grug.moe_hero_ep.launch_head_probe import recorded_attention
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MAX_RETRIES,
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, block_outputs, scan_layers_open
from experiments.grug.moe_hero_ep.launch_spike_probe import _along, document_mask, stream_around_mlp
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_AXES = ("replica_dcn", "data", "expert")
_BATCH_SPEC = P(_BATCH_AXES, None)
_PER_ROW = P(_BATCH_AXES, None, None, None)
ANCHORS = 4
EARLY_POSITIONS = 8
"""Positions whose stream is compared between documents."""


@dataclass(frozen=True)
class Variant:
    """Edits to the last attention, for the heads in ``heads`` only."""

    heads: tuple[int, ...] = ()
    fixed_keys: bool = False
    """The anchors' keys become their averages over other documents."""
    fixed_values: bool = False
    readable: tuple[int, ...] | None = None
    """The only document positions these heads may read. None leaves every token readable."""


def build_variants(num_heads: int, canceller: int) -> dict[str, Variant]:
    everyone = tuple(range(num_heads))
    groups = {
        "canceller": (canceller,),
        "others": tuple(h for h in everyone if h != canceller),
        "all": everyone,
    }
    anchors = tuple(range(ANCHORS))
    variants = {"intact": Variant()}
    for name, heads in groups.items():
        variants |= {
            f"{name}: fixed keys": Variant(heads, fixed_keys=True),
            f"{name}: fixed values": Variant(heads, fixed_values=True),
            f"{name}: fixed": Variant(heads, fixed_keys=True, fixed_values=True),
            f"{name}: anchors only": Variant(heads, readable=anchors),
            f"{name}: anchors only, fixed": Variant(heads, True, True, anchors),
            f"{name}: first only, fixed": Variant(heads, True, True, (0,)),
            f"{name}: first and third only, fixed": Variant(heads, True, True, (0, 2)),
        }
    return variants


@dataclass(frozen=True)
class AnchorTokensConfig:
    base: NeuronAblationConfig
    spike_layer: int
    canceller: int
    means_path: str
    batch_rows: int
    """Rows in each of two batches: averages come from the first, scores from the second."""
    output_path: str


def from_document_start(segment_ids):
    position = jnp.arange(segment_ids.shape[1])
    is_first = segment_ids != jnp.pad(segment_ids, ((0, 0), (1, 0)), constant_values=-1)[:, :-1]
    return position - jax.lax.cummax(jnp.where(is_first, position, 0), axis=1)


def starts_with_marker(ids, from_start):
    """Whether each token's document begins with the start marker, rather than partway through at the window's edge."""
    position = jnp.arange(ids.shape[1])
    return jnp.take_along_axis(ids, position - from_start, axis=1) == BOS_ID


def run_probe(config: AnchorTokensConfig) -> dict[str, np.ndarray]:
    base, spike = config.base, config.spike_layer
    num_heads, head_dim = base.model.num_heads, base.model.inferred_head_dim
    if spike + 2 != base.model.num_layers:
        raise ValueError("The cancelling layer must be the last one")
    with fsspec.open(config.means_path, "rb") as f:
        mean = np.load(io.BytesIO(f.read()))["mlp"][spike, 0]
    unit = np.asarray(mean / np.linalg.norm(mean), np.float32)
    probe = probe_batch(base.data, 2 * config.batch_rows, PROBE_SEQ_LEN)
    # Interleaved, so both batches cover every validation set.
    batches = [np.arange(start, 2 * config.batch_rows, 2) for start in (0, 1)]
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    variants = build_variants(num_heads, config.canceller)

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def replicated(tree):
        return jax.tree.map(lambda x: jax.sharding.reshard(x, P()), tree)

    def last_block(params):
        return jax.tree.map(lambda leaf: leaf[spike + 1], to_dropless(cast(params)).stacked_blocks.stacked)

    @jax.jit
    def stream(params, ids, segment_ids):
        before, mlp_out = stream_around_mlp(to_dropless(cast(params)), spike, ids, segment_ids)
        return before + mlp_out, _along(mlp_out, jnp.asarray(unit))[..., 0]

    @jax.jit
    def likeness(params, ids, segment_ids):
        """Per layer, after its attention and after its MLP, and per early position: how alike documents are."""
        from_start = from_document_start(segment_ids)
        chosen = jax.nn.one_hot(from_start, EARLY_POSITIONS, dtype=jnp.float32)
        chosen = chosen * starts_with_marker(ids, from_start)[..., None]
        count = jnp.sum(chosen, axis=(0, 1))

        def read(x):
            x = x.astype(jnp.float32)
            norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
            # The length of the mean unit vector: 1 when every document has the same direction there.
            resultant = jnp.einsum("bsd,bsp->pd", x / norm, chosen, out_sharding=P()) / count[:, None]
            size = jnp.einsum("bs,bsp->p", norm[..., 0], chosen, out_sharding=P()) / count
            return {"alike": jnp.linalg.norm(resultant, axis=-1), "norm": size}

        def layer(x, block, mask, is_global):
            attn_out, mlp_out = block_outputs(block, x, mask, is_global)
            after = x + attn_out
            return after + mlp_out, {"after_attention": read(after), "after_mlp": read(after + mlp_out)}

        return replicated(scan_layers_open(to_dropless(cast(params)), ids, segment_ids, layer)[2] | {"count": count})

    def head_reads(block, x, segment_ids):
        normed = block.attn_gated_norm(block.rms_attn(x))
        mask = document_mask(base.model.sliding_window, segment_ids, True)
        calls: list[tuple[jax.Array, ...]] = []
        with recorded_attention(calls):
            block.attn(normed, mask, disable_rope=jnp.array(True), is_global=jnp.array(True))
        ((q, k, v, _),) = calls
        q, k, v = (jax.sharding.reshard(t, _PER_ROW).astype(jnp.float32) for t in (q, k, v))
        gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dh->bsh", normed, block.attn.attn_gate).astype(jnp.float32))
        return q, *(align_kv_heads(t, num_q_heads=num_heads) for t in (k, v)), gate, mask.fa4_bounds[0]

    def attend(q, k, lower, readable=None):
        position = jnp.arange(k.shape[1])
        allowed = ((position <= position[:, None]) & (position >= lower[:, :, None]))[:, None]
        if readable is not None:
            allowed = allowed & readable
        # A token with nothing to read attends to itself, which exclusive self attention turns into no output.
        allowed = allowed | (position == position[:, None])
        scores = jnp.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(head_dim)
        return jax.nn.softmax(jnp.where(allowed, scores, -jnp.inf), axis=-1)

    @jax.jit
    def describe(params, x, ids, segment_ids):
        """The anchors' average keys and values, how alike they are, and where each head looks."""
        block = last_block(params)
        q, k, v, gate, lower = head_reads(block, x, segment_ids)
        from_start = from_document_start(segment_ids)
        anchor = jax.nn.one_hot(from_start, ANCHORS, dtype=jnp.float32)
        chosen = anchor * starts_with_marker(ids, from_start)[..., None]
        count = jnp.sum(chosen, axis=(0, 1))

        def averaged(t):
            return jnp.einsum("bshd,bsa->ahd", t, chosen, out_sharding=P()) / count[:, None, None]

        def unit_length(t):
            return t / (jnp.linalg.norm(t, axis=-1, keepdims=True) + 1e-6)

        # Every key the model makes has the same length, so the average key gets it too.
        key = unit_length(averaged(unit_length(k))) * np.sqrt(head_dim)
        w_o = jax.sharding.reshard(block.attn.w_o, P(None, None)).astype(jnp.float32).reshape(num_heads, head_dim, -1)
        toward = jnp.einsum("hdm,m->hd", w_o, jnp.asarray(unit))
        along = jnp.einsum("bshd,hd->bsh", v, toward)
        along_mean = jnp.einsum("bsh,bsa->ah", along, chosen, out_sharding=P()) / count[:, None]
        along_square = jnp.einsum("bsh,bsa->ah", jnp.square(along), chosen, out_sharding=P()) / count[:, None]
        return replicated(
            {
                "key": key,
                "value": averaged(v),
                "key_alike": jnp.linalg.norm(averaged(unit_length(k)), axis=-1),
                "value_alike": jnp.linalg.norm(averaged(unit_length(v)), axis=-1),
                "value_along_spike": along_mean,
                "value_along_spike_spread": jnp.sqrt(jnp.maximum(along_square - jnp.square(along_mean), 0.0)),
                "to_anchors": jnp.einsum("bhqk,bka->bqha", attend(q, k, lower), anchor).astype(jnp.float16),
                "gate": gate.astype(jnp.float16),
                "documents": count,
            }
        )

    @jax.jit
    def score(params, x, ids, segment_ids, anchors, switches):
        block = last_block(params)
        from_start = from_document_start(segment_ids)
        slot = jax.nn.one_hot(from_start, ANCHORS, dtype=jnp.float32)  # zero past the anchors
        is_anchor = (from_start < ANCHORS)[..., None, None]
        heads = switches["heads"]
        # Document positions past the anchors share the last entry of ``readable``.
        place = jax.nn.one_hot(jnp.minimum(from_start, ANCHORS), ANCHORS + 1, dtype=jnp.float32)
        allowed = jnp.einsum("bsp,p->bs", place, switches["readable"]) > 0
        readable = allowed[:, None, None, :] | ~heads[None, :, None, None]

        def edited(q, k, v, mask, **_):
            dtype = v.dtype
            q, k, v = (jax.sharding.reshard(t, _PER_ROW).astype(jnp.float32) for t in (q, k, v))
            k, v = (align_kv_heads(t, num_q_heads=num_heads) for t in (k, v))
            k = jnp.where(
                is_anchor & (heads & switches["keys"])[:, None], jnp.einsum("bsa,ahd->bshd", slot, anchors["key"]), k
            )
            v = jnp.where(
                is_anchor & (heads & switches["values"])[:, None], jnp.einsum("bsa,ahd->bshd", slot, anchors["value"]), v
            )
            weights = attend(q, k, mask.fa4_bounds[0], readable)
            return jnp.einsum("bhqk,bkhd->bqhd", weights, v).astype(dtype)

        mask = document_mask(base.model.sliding_window, segment_ids, True)
        with mock.patch.object(hero_model, "attention", edited):
            attn_out, mlp_out = block_outputs(block, x, mask, jnp.array(True))
        model = cast(params)
        losses = hero_model.fused_linear_softmax_cross_entropy_loss(
            model.final_gated_norm(model.final_norm(x + attn_out + mlp_out)),
            model.output_proj,
            jnp.pad(ids[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32),
            weight=None,
            reduction="none",
            logsumexp_weight=None,
            dtype=jnp.float32,
            implementation="xla_fast_bwd",
            block_sizes=hero_model._CE_BLOCK_SIZES,
        )
        return replicated(losses)

    def switches_of(variant: Variant) -> dict[str, np.ndarray]:
        positions = np.arange(ANCHORS + 1)
        readable = np.ones(len(positions), bool) if variant.readable is None else np.isin(positions, variant.readable)
        return {
            "heads": np.isin(np.arange(num_heads), variant.heads),
            "keys": np.asarray(variant.fixed_keys),
            "values": np.asarray(variant.fixed_values),
            "readable": readable.astype(np.float32),
        }

    out: dict[str, np.ndarray] = {}
    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        fit, held_out = [
            (on_mesh(probe.tokens[rows].astype(np.int32)), on_mesh(probe.segment_ids[rows].astype(np.int32)))
            for rows in batches
        ]
        similar = jax.tree.map(np.asarray, likeness(params, *fit))
        out["likeness/count"] = similar.pop("count")
        out |= {f"likeness/{place}/{name}": v for place, reads in similar.items() for name, v in reads.items()}
        x, size = stream(params, *fit)
        described = describe(params, x, *fit)
        anchors = {"key": described["key"], "value": described["value"]}
        out |= {name: np.asarray(value) for name, value in described.items()}
        out |= {"fit/tokens": probe.tokens[batches[0]], "fit/segment_ids": probe.segment_ids[batches[0]]}
        out["fit/spike_size"] = np.asarray(jax.jit(replicated)(size))
        x, size = stream(params, *held_out)
        out |= {"tokens": probe.tokens[batches[1]], "segment_ids": probe.segment_ids[batches[1]]}
        weight = probe.loss_weight[batches[1]] * (out["tokens"] != BOS_ID)
        out |= {"weight": weight, "spike_size": np.asarray(jax.jit(replicated)(size))}
        for name, variant in variants.items():
            out[f"loss/{name}"] = np.asarray(score(params, x, *held_out, anchors, switches_of(variant)))
            change = np.average(out[f"loss/{name}"] - out["loss/intact"], weights=weight)
            logger.info("ANCHOR %s loss change %+.4f", name, change)
    return out


def _run_local(config: AnchorTokensConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    out = run_probe(config)
    if jax.process_index() == 0:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **out)
        with fsspec.open(prefix_join(config.output_path, "anchors.npz"), "wb") as f:
            f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_anchor_tokens(config: AnchorTokensConfig) -> None:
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
@click.option("--means", required=True, help="means.npz of a branch ablation run, for the spike's direction.")
@build_options
def main(run_id: str, checkpoint: str, means: str) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> AnchorTokensConfig:
        return AnchorTokensConfig(
            base=step.build_config(ctx),
            spike_layer=46,
            canceller=40,
            means_path=means,
            batch_rows=128,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_anchor_tokens, build_config=build_config)


if __name__ == "__main__":
    main()
