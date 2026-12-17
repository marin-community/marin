# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask whether the hero's per-head attention gates need to look at the stream.

Each attention head's output is scaled by ``2 * sigmoid(x @ attn_gate)``, one number per head and token. Layer 0 reads
the normalized embedding, so its gates are a function of the token alone. This job saves how every layer's gates are
distributed and how much of their variance the token explains, then rescores held-out text with the gates replaced by
simpler things (``Gate``), in one layer at a time and in the first few layers together.

Gate tables come from calibration rows that are not scored. Layer 0's table is exact for the whole vocabulary.
"""

import dataclasses
import functools
import io
import logging
import operator
from dataclasses import dataclass
from enum import IntEnum

import click
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, align_kv_heads
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.copy_rows import COPY_KINDS, copy_rows, predicts
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, probe_batch
from experiments.grug.moe_hero_ep.launch_head_probe import recorded_attention
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, scan_layers_open
from experiments.grug.moe_hero_ep.model import Block, Transformer, _embedding_gather
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_AXES = ("replica_dcn", "data", "expert")
EOT_ID = 128_001
BINS = np.linspace(0.0, 2.0, 41)
PRIOR_COUNT = 4.0
"""A token's table entry is its mean gate, with this many extra counts at the head's overall mean."""


class Gate(IntEnum):
    """What stands in for a layer's gates."""

    OWN = 0
    ONE = 1
    """No gate at all."""
    PER_LAYER = 2
    """One number for the layer."""
    PER_HEAD = 3
    """Each head's mean gate."""
    PER_TOKEN = 4
    """One number per vocabulary entry, the same for every head."""
    PER_TOKEN_AND_HEAD = 5
    """One number per vocabulary entry and head."""


@dataclass(frozen=True)
class HeadGatesConfig:
    base: NeuronAblationConfig
    scored_rows: int
    calibration_batches: int
    """Each has as many rows as one scoring batch: the scored rows plus the copy rows."""
    copy_rows_per_kind: int
    first_layers: tuple[int, ...]
    """Replace the gates of the first n layers together, for each n."""
    output_path: str


def head_gates(block: Block, attn_in: jax.Array) -> jax.Array:
    return 2 * jax.nn.sigmoid(jnp.einsum("bsd,dh->bsh", attn_in, block.attn.attn_gate).astype(jnp.float32))


def first_layer_gates(params: Transformer, mp, mesh: Mesh) -> np.ndarray:
    """Layer 0's gates for every vocabulary entry, [vocab, head]. They depend on the token alone."""

    @jax.jit
    def run(params):
        model = mp.cast_to_compute(params)
        block = jax.tree.map(lambda leaf: leaf[0], model.stacked_blocks.stacked)
        vocab = model.config.vocab_size
        # One copy of the vocabulary per device, because tokens are split over devices by row.
        ids = jnp.broadcast_to(jnp.arange(vocab, dtype=jnp.int32), (mesh.devices.size, vocab))
        x = model.embed_gated_norm(model.embed_norm(_embedding_gather(model.token_embed, ids)))
        return jax.sharding.reshard(head_gates(block, block.attn_gated_norm(block.rms_attn(x))), P())[0]

    return np.asarray(run(params))


def run_probe(config: HeadGatesConfig) -> dict[str, np.ndarray]:
    base = config.base
    num_layers, num_heads, vocab = base.model.num_layers, base.model.num_heads, base.model.vocab_size
    head_dim, hidden_dim = base.model.inferred_head_dim, base.model.hidden_dim
    synthetic, copied = copy_rows(np.random.default_rng(0), config.copy_rows_per_kind, PROBE_SEQ_LEN)
    batch = config.scored_rows + len(synthetic)
    calibration_rows = config.calibration_batches * batch
    probe = probe_batch(base.data, config.scored_rows + calibration_rows, PROBE_SEQ_LEN)
    scored = np.zeros(len(probe.tokens), bool)
    scored[np.linspace(0, len(scored) - 1, config.scored_rows).round().astype(int)] = True
    tokens = np.concatenate([probe.tokens[scored], synthetic]).astype(np.int32)
    segments = np.concatenate([probe.segment_ids[scored], np.zeros_like(synthetic)]).astype(np.int32)
    loss_weight = np.concatenate([probe.loss_weight[scored], predicts(copied)]).astype(np.float32)
    kinds = np.repeat(
        np.arange(1 + len(COPY_KINDS)), [config.scored_rows, *[config.copy_rows_per_kind] * len(COPY_KINDS)]
    )
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, P(_BATCH_AXES, *([None] * (x.ndim - 1))))
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def everywhere(x):
        return jax.make_array_from_callback(x.shape, jax.sharding.NamedSharding(mesh, P()), lambda i: x[i])

    def is_ordinary(ids):
        return ((ids != BOS_ID) & (ids != EOT_ID)).astype(np.float32)

    def gated_layer(x, block, mask, is_global, choose):
        """``Block.__call__`` with ``choose(gates)`` in place of the head gates, and the true gates."""
        segment_ids = mask.segment_ids[0]
        attn_in = block.attn_gated_norm(block.rms_attn(x))
        own = head_gates(block, attn_in)
        calls: list[tuple[jax.Array, ...]] = []
        with recorded_attention(calls):
            block.attn(attn_in, mask, disable_rope=is_global, is_global=is_global)
        ((_, _, v, found),) = calls
        per_row = P(_BATCH_AXES, None, None, None)
        v, found = (jax.sharding.reshard(t.astype(jnp.float32), per_row) for t in (v, found))
        v = align_kv_heads(v, num_q_heads=num_heads)
        along_value = jnp.sum(found * v, axis=-1, keepdims=True) / (jnp.sum(v * v, axis=-1, keepdims=True) + 1e-6)
        written = choose(own)[..., None] * (found - along_value * v)
        w_o = jax.sharding.reshard(block.attn.w_o, P(None, None)).astype(jnp.float32)
        out = jnp.einsum("bshd,hdm->bsm", written, w_o.reshape(num_heads, head_dim, hidden_dim)).astype(x.dtype)
        x = x + (block.sconv_attn(out, segment_ids) if block.sconv_attn is not None else out)
        mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
        valid = jnp.ones(x.shape[:2], dtype=bool, out_sharding=P(_BATCH_AXES, None))
        out = block.mlp(mlp_in, valid)[0]
        for shared in block.shared or ():
            out = out + shared(mlp_in)
        return x + (block.sconv_mlp(out, segment_ids) if block.sconv_mlp is not None else out), own

    @jax.jit
    def calibrate(params, ids, segment_ids, ordinary):
        """Per layer: gate sums by token and head, over every token, and by head, over ordinary ones."""

        def layer(x, block, mask, is_global):
            x, gates = gated_layer(x, block, mask, is_global, lambda own: own)
            one_hot = jax.nn.one_hot(ids, vocab, dtype=jnp.float32)
            return x, {
                "by_token": jnp.einsum("bsv,bsh->vh", one_hot, gates, out_sharding=P()),
                "by_head": jnp.einsum("bs,bsh->h", ordinary, gates, out_sharding=P()),
            }

        model = to_dropless(base.trainer.mp.cast_to_compute(params))
        return scan_layers_open(model, ids, segment_ids, layer)[2]

    @jax.jit
    def describe(params, ids, segment_ids, ordinary, per_head, table):
        """Per layer and head, over ordinary tokens: histogram, moments, and how far each stand-in misses."""

        def layer(x, block, mask, is_global, per_head, table):
            x, gates = gated_layer(x, block, mask, is_global, lambda own: own)
            from_table = _embedding_gather(table, ids).astype(jnp.float32)

            def total(values):
                return jnp.einsum("bsh,bs->h", values, ordinary, out_sharding=P()) / jnp.sum(ordinary)

            inside = (gates[..., None] >= BINS[:-1]) & (gates[..., None] < np.append(BINS[1:-1], np.inf))
            misses = {
                "per_layer": gates - jnp.mean(per_head),
                "per_head": gates - per_head,
                "per_token": gates - jnp.mean(from_table, axis=-1, keepdims=True),
                "per_token_and_head": gates - from_table,
            }
            return x, {
                "histogram": jnp.einsum("bshn,bs->hn", inside.astype(jnp.float32), ordinary, out_sharding=P()),
                "mean": total(gates),
                **{f"error_{name}": total(jnp.square(miss)) for name, miss in misses.items()},
            }

        model = to_dropless(base.trainer.mp.cast_to_compute(params))
        return scan_layers_open(model, ids, segment_ids, layer, per_head, table)[2]

    @jax.jit
    def score(params, ids, segment_ids, loss_weight, per_head, table, chosen, keep_start):
        """Mean loss per row with each layer's gates set by ``chosen`` [layer]."""

        def layer(x, block, mask, is_global, per_head, table, chosen):
            from_table = _embedding_gather(table, ids).astype(jnp.float32)

            def choose(own):
                options = {
                    Gate.OWN: own,
                    Gate.ONE: jnp.ones_like(own),
                    Gate.PER_LAYER: jnp.broadcast_to(jnp.mean(per_head), own.shape),
                    Gate.PER_HEAD: jnp.broadcast_to(per_head, own.shape),
                    Gate.PER_TOKEN: jnp.broadcast_to(jnp.mean(from_table, axis=-1, keepdims=True), own.shape),
                    Gate.PER_TOKEN_AND_HEAD: from_table,
                }
                own = jax.sharding.reshard(own, P(_BATCH_AXES, None, None))
                picked = own
                for gate, values in options.items():
                    values = jax.sharding.reshard(values, P(_BATCH_AXES, None, None))
                    picked = jnp.where(chosen == int(gate), values, picked)
                return jnp.where(keep_start & (ids == BOS_ID)[..., None], own, picked)

            return gated_layer(x, block, mask, is_global, choose)[0], None

        model = to_dropless(base.trainer.mp.cast_to_compute(params))
        x = scan_layers_open(model, ids, segment_ids, layer, per_head, table, chosen)[1]
        hidden = model.final_gated_norm(model.final_norm(x))
        logits = jnp.einsum("bsd,dv->bsv", hidden, model.output_proj, out_sharding=P(_BATCH_AXES, None, None))
        labels = jax.nn.one_hot(jnp.pad(ids[:, 1:], ((0, 0), (0, 1))), vocab, dtype=jnp.float32)
        losses = -jnp.sum(jax.nn.log_softmax(logits.astype(jnp.float32)) * labels, axis=-1)
        return jax.sharding.reshard(jnp.sum(losses * loss_weight, axis=1) / jnp.sum(loss_weight, axis=1), P())

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        layer0 = first_layer_gates(params, base.trainer.mp, mesh)
        by_token = np.zeros((num_layers, vocab, num_heads), np.float32)
        by_head = np.zeros((num_layers, num_heads))
        counts = np.zeros(vocab)
        ordinary_count = 0.0
        held_in = {"tokens": probe.tokens[~scored], "segments": probe.segment_ids[~scored]}
        for start in range(0, calibration_rows, batch):
            ids = held_in["tokens"][start : start + batch].astype(np.int32)
            arrays = (ids, held_in["segments"][start : start + batch].astype(np.int32), is_ordinary(ids))
            sums = calibrate(params, *(on_mesh(x) for x in arrays))
            by_token += np.asarray(sums["by_token"])
            by_head += np.asarray(sums["by_head"])
            counts += np.bincount(ids.ravel(), minlength=vocab)
            ordinary_count += arrays[2].sum()
        per_head = (by_head / ordinary_count).astype(np.float32)
        table = (by_token + PRIOR_COUNT * per_head[:, None]) / (counts[:, None] + PRIOR_COUNT)
        seen = counts > 0
        table_gap = np.abs(by_token[0][seen] / counts[seen, None] - layer0[seen]).max()
        logger.info("HEADGATES layer 0 gates are a function of the token to within %.5f", table_gap)
        table[0] = layer0
        table = table.astype(np.float32)

        out = {"layer0_table": layer0.astype(np.float16), "per_head": per_head, "token_counts": counts, "bins": BINS}
        out |= {"tokens": tokens, "kinds": kinds, "loss_weight": loss_weight, "table_gap": np.asarray(table_gap)}
        out |= {"table_first_layers": table[:4].astype(np.float16)}
        ids, segment_ids, weight = on_mesh(tokens), on_mesh(segments), on_mesh(loss_weight)
        real = is_ordinary(tokens) * (kinds == 0)[:, None].astype(np.float32)
        per_head, table = everywhere(per_head), everywhere(table)
        stats = describe(params, ids, segment_ids, on_mesh(real), per_head, table)
        out |= {name: np.asarray(value) for name, value in stats.items()}

        def arm(name: str, layers: np.ndarray, gate: Gate, keep_start: bool = False) -> None:
            chosen = everywhere(np.where(layers, int(gate), int(Gate.OWN)).astype(np.int32))
            rows = score(params, ids, segment_ids, weight, per_head, table, chosen, jnp.asarray(keep_start))
            out[f"loss/{name}"] = np.asarray(rows)
            change = out[f"loss/{name}"] - out["loss/own"]
            logger.info(
                "HEADGATES %s %s", name, [round(float(change[kinds == k].mean()), 4) for k in range(kinds.max() + 1)]
            )

        depth = np.arange(num_layers)
        arm("own", depth < 0, Gate.OWN)
        replacements = [gate for gate in Gate if gate != Gate.OWN]
        for count in config.first_layers:
            for gate in replacements:
                arm(f"first {count}/{gate.name.lower()}", depth < count, gate)
            for gate in (Gate.ONE, Gate.PER_HEAD):
                arm(f"first {count}, start token kept/{gate.name.lower()}", depth < count, gate, keep_start=True)
        for layer in range(num_layers):
            for gate in replacements:
                arm(f"layer {layer}/{gate.name.lower()}", depth == layer, gate)

        @jax.jit
        def model_losses(params, ids, segment_ids, loss_weight):
            mask = AttentionMask.causal().with_segment_ids(segment_ids)
            model = to_dropless(base.trainer.mp.cast_to_compute(params))
            losses = model.next_token_loss(ids, None, mask=mask, reduction="none")
            return jax.sharding.reshard(jnp.sum(losses * loss_weight, axis=1) / jnp.sum(loss_weight, axis=1), P())

        out["loss/model"] = np.asarray(model_losses(params, ids, segment_ids, weight))
        logger.info("HEADGATES own minus model %.5f", (out["loss/own"] - out["loss/model"])[kinds == 0].mean())
    return out


def _run_local(config: HeadGatesConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    arrays = run_probe(config)
    if jax.process_index() == 0:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        with fsspec.open(prefix_join(config.output_path, "head_gates.npz"), "wb") as f:
            f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_head_gates(config: HeadGatesConfig) -> None:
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
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@build_options
def main(run_id: str, checkpoint: str) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> HeadGatesConfig:
        return HeadGatesConfig(
            base=step.build_config(ctx),
            scored_rows=96,
            calibration_batches=6,
            copy_rows_per_kind=16,
            first_layers=(2, 4, 8, 12, 17, 24, 32, 48),
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_head_gates, build_config=build_config)


if __name__ == "__main__":
    main()
