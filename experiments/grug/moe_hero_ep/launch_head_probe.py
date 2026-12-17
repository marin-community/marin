# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check every attention head of a hero checkpoint: what it attends to, how much it writes, and what it is worth.

Three kinds of rows are scored together:

- ``real``: validation windows, masked by document as in training.
- ``repeat``: a block of random distinct tokens repeated to fill the row. Only copying can predict the repeats.
- ``far``: a block of random tokens, random filler, and the block again, further back than local layers can see.

The patterns come from the queries and keys the model hands to its attention backend. The kernel returns no weights, so
they are recomputed here, and the output they imply is compared with the kernel's. Then each head in turn is replaced by
its mean output and every row is rescored.
"""

import contextlib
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
from jax.experimental import multihost_utils
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, align_kv_heads
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep import model as hero_model
from experiments.grug.moe_hero_ep.edited_transformer import LayerEdits, edited_layer, edited_model
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, ProbeBatch, probe_batch
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MAX_RETRIES,
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, scan_layers_open
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)
GROUPS = ("real", "repeat", "far")
REPEAT_BLOCK = 512
FAR_BLOCK = 256
RANDOM_TOKENS = (1_000, 100_000)
"""Synthetic rows draw distinct token ids from this range, which holds no special tokens."""


@dataclass(frozen=True)
class HeadProbeConfig:
    base: NeuronAblationConfig
    spike_layer: int
    means_path: str
    """means.npz from the branch ablation, for the direction of ``spike_layer``'s mean MLP output."""
    pattern_rows: int
    ablation_rows: int
    output_path: str


@dataclass(frozen=True)
class HeadRows:
    tokens: np.ndarray
    segment_ids: np.ndarray
    loss_weight: np.ndarray
    """Scores only copied tokens on synthetic rows."""
    query_weight: np.ndarray
    """Positions whose attention counts: ordinary tokens of real rows, copied tokens of synthetic ones."""
    groups: np.ndarray
    """Index into GROUPS per row."""


def head_rows(real: ProbeBatch, num_rows: int, seq_len: int, seed: int) -> HeadRows:
    """Half real rows spread over the validation sets, then a quarter of each synthetic kind."""
    rng = np.random.default_rng(seed)
    quarter = num_rows // 4
    picked = np.linspace(0, len(real.tokens) - 1, num_rows - 2 * quarter).round().astype(int)
    tokens, copied = [], []
    for kind in ("repeat", "far"):
        for _ in range(quarter):
            fresh = rng.choice(np.arange(*RANDOM_TOKENS), size=seq_len, replace=False)
            if kind == "repeat":
                body = np.tile(fresh[:REPEAT_BLOCK], seq_len // REPEAT_BLOCK + 1)[: seq_len - 1]
                first_copied = 1 + REPEAT_BLOCK
            else:
                first_copied = seq_len - FAR_BLOCK
                body = np.concatenate([fresh[: first_copied - 1], fresh[:FAR_BLOCK]])
            tokens.append(np.concatenate([[BOS_ID], body]))
            # A copy's first token cannot be predicted, and its second only from one token of context.
            copied.append(np.arange(seq_len) >= first_copied + 2)
    synthetic, copied = np.stack(tokens).astype(np.int32), np.stack(copied)
    predicts_copied = np.concatenate([copied[:, 1:], np.zeros((len(copied), 1), bool)], axis=1)
    ordinary = real.tokens[picked] != BOS_ID
    return HeadRows(
        tokens=np.concatenate([real.tokens[picked], synthetic]),
        segment_ids=np.concatenate([real.segment_ids[picked], np.zeros_like(synthetic)]),
        loss_weight=np.concatenate([real.loss_weight[picked], predicts_copied]).astype(np.float32),
        query_weight=np.concatenate([ordinary, copied]).astype(np.float32),
        groups=np.repeat([0, 1, 2], [len(picked), quarter, quarter]),
    )


@contextlib.contextmanager
def recorded_attention(calls: list[tuple[jax.Array, ...]]):
    """Append each backend call's (q, k, v, output) to ``calls``."""
    backend = hero_model.attention

    def attention(q, k, v, mask, **kwargs):
        out = backend(q, k, v, mask, **kwargs)
        calls.append((q, k, v, out))
        return out

    with mock.patch.object(hero_model, "attention", attention):
        yield


def key_categories(ids: jax.Array, segment_ids: jax.Array) -> dict[str, jax.Array]:
    """Boolean [B, query, key] sets of keys. Those outside a query's document or future get no attention anyway."""
    seq_len = ids.shape[1]
    position = jnp.arange(seq_len)
    back = position[:, None] - position[None, :]
    same_document = segment_ids[:, :, None] == segment_ids[:, None, :]
    is_start = segment_ids != jnp.pad(segment_ids, ((0, 0), (1, 0)), constant_values=-1)[:, :-1]
    document_start = jax.lax.cummax(jnp.where(is_start, position, 0), axis=1)
    from_start = (position - document_start)[:, None, :]
    previous = jnp.pad(ids, ((0, 0), (1, 0)), constant_values=-1)[:, :-1]
    return {
        "self": same_document & (back == 0),
        "previous": same_document & (back == 1),
        "near": same_document & (back >= 2) & (back <= 8),
        "beyond_1024": same_document & (back > 1024),
        "first": same_document & (from_start == 0),
        "second_to_fourth": same_document & (from_start >= 1) & (from_start <= 3),
        # The key that followed an earlier copy of the query's token, and that copy itself.
        "induction": (previous[:, None, :] == ids[:, :, None]) & (back >= 0),
        "duplicate": (ids[:, None, :] == ids[:, :, None]) & (back > 0),
    }


def head_patterns(config: HeadProbeConfig, params, rows: HeadRows, direction: np.ndarray, on_mesh) -> dict:
    """Per [layer, group, head] attention and output statistics, and each head's mean output on real rows."""
    base = config.base
    hidden_dim, num_heads = base.model.hidden_dim, base.model.num_heads
    head_dim = base.model.inferred_head_dim
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    group_weight = np.stack([rows.query_weight * (rows.groups == g)[:, None] for g in range(len(GROUPS))], axis=1)

    @jax.jit
    def run(params, ids, segment_ids, group_weight, loss_weight):
        is_bos = ids == BOS_ID
        is_real = jax.sharding.reshard(jnp.sum(group_weight[:, 0], axis=1) > 0, P(_BATCH_SPEC[0]))[:, None]
        classes = jnp.stack([~is_bos & is_real, is_bos & is_real]).astype(jnp.float32)
        nothing = jax.tree.map(lambda x: jnp.asarray(x[0]), LayerEdits.none(1, hidden_dim, num_heads))
        categories = key_categories(ids, segment_ids)

        def averaged(per_query):  # [B, H, Q] -> [G, H]
            total = jnp.einsum("bhq,bgq->gh", per_query.astype(jnp.float32), group_weight, out_sharding=P())
            return total / jnp.sum(group_weight, axis=(0, 2))[:, None]

        def layer(x, block, mask, is_global):
            calls: list[tuple[jax.Array, ...]] = []
            with recorded_attention(calls):
                after = edited_layer(block, nothing, is_bos, x, mask, is_global, is_global)[0]
            ((q, k, v, kernel_out),) = calls
            per_row = P(_BATCH_SPEC[0], None, None, None)
            q, k, v, kernel_out = (jax.sharding.reshard(t.astype(jnp.float32), per_row) for t in (q, k, v, kernel_out))
            k, v = (align_kv_heads(t, num_q_heads=num_heads) for t in (k, v))
            scores = jnp.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(head_dim)
            allowed = mask.materialize_mask(q.shape[1], k.shape[1])
            weights = jax.nn.softmax(jnp.where(allowed[:, None], scores, -jnp.inf), axis=-1)
            implied = jnp.einsum("bhqk,bkhd->bqhd", weights, v)
            stats = {
                name: averaged(jnp.einsum("bhqk,bqk->bhq", weights, keys.astype(jnp.float32)))
                for name, keys in categories.items()
            }
            stats["entropy"] = averaged(-jnp.sum(jax.scipy.special.xlogy(weights, weights), axis=-1))
            stats["max_weight"] = averaged(jnp.max(weights, axis=-1))
            error = jnp.linalg.norm(implied - kernel_out, axis=-1) / (jnp.linalg.norm(kernel_out, axis=-1) + 1e-9)
            stats["kernel_error"] = averaged(jnp.moveaxis(error, 2, 1))

            # What the model does after the backend: drop the part along the token's own value, then gate the head.
            along_value = jnp.sum(kernel_out * v, axis=-1, keepdims=True) / (
                jnp.sum(v * v, axis=-1, keepdims=True) + 1e-6
            )
            attn_in = block.attn_gated_norm(block.rms_attn(x)).astype(jnp.float32)
            gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dh->bsh", attn_in, block.attn.attn_gate.astype(jnp.float32)))
            written = gate[..., None] * (kernel_out - along_value * v)
            w_o = jax.sharding.reshard(block.attn.w_o, P(None, None)).astype(jnp.float32)
            w_o = w_o.reshape(num_heads, head_dim, hidden_dim)
            gram = jnp.einsum("hdm,hem->hde", w_o, w_o)
            norm = jnp.sqrt(jnp.maximum(jnp.einsum("bqhd,hde,bqhe->bhq", written, gram, written), 0.0))
            stats["gate"] = averaged(jnp.moveaxis(gate, 2, 1))
            stats["output_norm"] = averaged(norm)
            stats["along_spike"] = averaged(
                jnp.einsum("bqhd,hd->bhq", written, jnp.einsum("hdm,m->hd", w_o, jnp.asarray(direction)))
            )
            stream_norm = jnp.linalg.norm(x.astype(jnp.float32), axis=-1)[:, None, :]
            stats["relative_norm"] = averaged(norm / stream_norm)
            class_mean = jnp.einsum("bqhd,cbq->chd", written, classes, out_sharding=P())
            class_mean = class_mean / jnp.maximum(jnp.sum(classes, axis=(1, 2)), 1.0)[:, None, None]
            stats["mean_output"] = jax.sharding.reshard(jnp.einsum("chd,hdm->hcm", class_mean, w_o), P())
            return after, stats

        return scan_layers_open(to_dropless(base.trainer.mp.cast_to_compute(params)), ids, segment_ids, layer)[2]

    arrays = (rows.tokens, rows.segment_ids, group_weight.astype(np.float32), rows.loss_weight)
    return {name: np.asarray(x) for name, x in run(params, *(on_mesh(x) for x in arrays)).items()}


def run_probe(config: HeadProbeConfig) -> None:
    base = config.base
    num_layers, hidden_dim, num_heads = base.model.num_layers, base.model.hidden_dim, base.model.num_heads
    real = probe_batch(base.data, base.eval_tokens_per_batch // PROBE_SEQ_LEN, PROBE_SEQ_LEN)
    pattern_rows = head_rows(real, config.pattern_rows, PROBE_SEQ_LEN, seed=0)
    ablation_rows = head_rows(real, config.ablation_rows, PROBE_SEQ_LEN, seed=1)
    with fsspec.open(config.means_path, "rb") as f:
        spike = np.load(io.BytesIO(f.read()))["mlp"][config.spike_layer, 0]
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    is_main = jax.process_index() == 0

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, P(_BATCH_SPEC[0], *([None] * (x.ndim - 1))))
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def save(name: str, **arrays) -> None:
        if not is_main:
            return
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        with fsspec.open(prefix_join(config.output_path, name), "wb") as f:
            f.write(buffer.getvalue())

    @jax.jit
    def row_losses(model, ids, segment_ids, loss_weight):
        mask = AttentionMask.causal().with_segment_ids(segment_ids)
        model = to_dropless(base.trainer.mp.cast_to_compute(model))
        losses = model.next_token_loss(ids, None, mask=mask, reduction="none")
        return jax.sharding.reshard(jnp.sum(losses * loss_weight, axis=1) / jnp.sum(loss_weight, axis=1), P())

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        patterns = head_patterns(config, params, pattern_rows, spike / np.linalg.norm(spike), on_mesh)
        means = patterns.pop("mean_output")
        save("patterns.npz", groups=np.asarray(GROUPS), **patterns)
        logger.info("PATTERNS kernel error %s", np.quantile(patterns["kernel_error"], [0.5, 0.99, 1.0]))

        replicas = jax.sharding.NamedSharding(mesh, P())
        arrays = (ablation_rows.tokens, ablation_rows.segment_ids, ablation_rows.loss_weight)

        def score(edits: LayerEdits, arrays) -> np.ndarray:
            edits = jax.tree.map(lambda x: jax.make_array_from_callback(x.shape, replicas, lambda i: x[i]), edits)
            model = edited_model(params, edits, base.model.num_experts_per_token)
            return np.asarray(row_losses(model, *(on_mesh(x) for x in arrays)))

        nothing = LayerEdits.none(num_layers, hidden_dim, num_heads)
        # Moving rows to other devices changes only rounding, which gives the noise floor.
        shift = len(arrays[0]) // mesh.size
        noise = np.roll(score(nothing, tuple(np.roll(x, shift, axis=0) for x in arrays)), -shift, axis=0)
        save("baseline.npz", losses=score(nothing, arrays), noise=noise, groups=ablation_rows.groups)
        for layer in reversed(range(num_layers)):
            path = f"heads/layer{layer}.npz"
            exists = is_main and StoragePath(prefix_join(config.output_path, path)).exists()
            if bool(multihost_utils.broadcast_one_to_all(np.int32(exists))):
                continue
            losses = []
            for head in range(num_heads):
                edits = LayerEdits.none(num_layers, hidden_dim, num_heads)
                edits.head_scale[layer, head] = 0.0
                edits.heads_fill[layer] = means[layer, head]
                losses.append(score(edits, arrays))
            save(path, losses=np.stack(losses))
            logger.info("HEADS layer %d done", layer)


def _run_local(config: HeadProbeConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    run_probe(config)
    levanter.tracker.current_tracker().finish()


def run_head_probe(config: HeadProbeConfig) -> None:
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
@click.option("--means", required=True, help="means.npz written by launch_branch_ablation.")
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@click.option("--spike-layer", default=46, show_default=True, help="Layer whose MLP output the next attention cancels.")
@build_options
def main(run_id: str, means: str, checkpoint: str, spike_layer: int) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> HeadProbeConfig:
        return HeadProbeConfig(
            base=step.build_config(ctx),
            spike_layer=spike_layer,
            means_path=means,
            pattern_rows=64,
            ablation_rows=256,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_head_probe, build_config=build_config)


if __name__ == "__main__":
    main()
