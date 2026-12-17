# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Isolate how the hero's late residual spike helps the last layer's attention.

Layer 46's MLP writes a large vector on some tokens, and one head of layer 47 cancels it, so the spike acts through
what the other heads read. A head reads the stream five ways: the token's query, the keys and values it finds, the
token's own value (which the model projects out of the result), and the gate on its output. This job gives any of the
five, in any set of heads, an edited view of the spike, and rescores the same text.

It also tests directly whether the spike means "do not read this token": attention to spiked tokens is blocked, with
and without the spike hidden from keys and values. The cancelling head always reads the true stream, and the spike's
direction is taken out of the stream after the attention in every variant.

To say what each head does, every head is also removed alone. The change is split into the true next token, the tokens
the head reads, the tokens that followed them, and everything already in the document. Rows of random tokens that only
copying can predict are scored beside the real text.
"""

import dataclasses
import functools
import io
import logging
import operator
from dataclasses import dataclass
from enum import StrEnum

import click
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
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
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID
from experiments.grug.moe_hero_ep.launch_spike_probe import (
    HIGH_SPIKE,
    LOW_SPIKE,
    _along,
    document_mask,
    finish_last_block,
    stream_around_mlp,
)
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)
_PER_ROW = P(_BATCH_SPEC[0], None, None, None)
# Token classes by spike size, as fractions of HIGH_SPIKE.
WITHOUT_BELOW = 1 / 15
WITH_ABOVE = 5 / 6
SPIKED_ABOVE = 1 / 2
CLASSES = ("all", "without", "with", *COPY_KINDS)
COPY_ROWS_PER_KIND = 16
DOCUMENT_START = 4
"""Heads park attention on a document's first tokens, so those do not count as tokens a head reads."""
TOP_TOKENS = 5
TOP_KEYS = 4
HEAD_EXAMPLES = 40
HEAD_REMOVED = "head {}, write nothing"


class Path(StrEnum):
    """The ways a head reads the stream."""

    QUERY = "query"
    KEY = "key"
    VALUE = "value"
    OWN_VALUE = "own value"
    GATE = "gate"


READER = (Path.QUERY, Path.OWN_VALUE, Path.GATE)
"""What a token reads from itself. Keys and values are what it reads from others."""
SOURCE = (Path.KEY, Path.VALUE)
ALL_PATHS = tuple(Path)


class View(StrEnum):
    """An edited stream, already divided by the norm."""

    HIDDEN = "hidden"
    """The spike is cut to LOW_SPIKE."""
    EVERYWHERE = "everywhere"
    """Every token gets a spike of HIGH_SPIKE."""
    SHRUNK = "shrunk"
    """The spike is cut, but the rest stays as small as the norm made it beside the spike."""
    UNSHRUNK = "unshrunk"
    """The spike stays, and the rest is as large as it would be without it."""
    OTHER_DIRECTION = "other direction"
    """The spike points along a random direction."""
    ALONE = "alone"
    """Spiked tokens hold the spike and nothing else."""


class Output(StrEnum):
    OWN = "own"
    NOTHING = "nothing"
    MEAN = "mean"
    """On spiked tokens, the heads' mean output over spiked tokens."""


class Blocked(StrEnum):
    """Keys the heads may not attend to. A document's first token always stays."""

    NONE = "none"
    SPIKED = "spiked"
    UNSPIKED = "unspiked"


@dataclass(frozen=True)
class Variant:
    heads: tuple[int, ...]
    paths: tuple[Path, ...] = ()
    """The paths that get ``view``."""
    view: View = View.HIDDEN
    blocked: Blocked = Blocked.NONE
    output: Output = Output.OWN


UNEDITED = "unedited"
EXAMPLE_VARIANTS = (
    UNEDITED,
    "hidden: all",
    "hidden: reader",
    "hidden: source",
    "hidden: query",
    "hidden: gate",
    "spiked keys blocked",
    "write nothing",
    "write mean",
)
"""Variants whose predictions and attention are saved for reading beside the text."""


def build_variants(num_heads: int, canceller: int, strong: tuple[int, ...]) -> dict[str, Variant]:
    others = tuple(h for h in range(num_heads) if h != canceller)
    rest = tuple(h for h in others if h not in strong)
    path_sets = {"all": ALL_PATHS, "reader": READER, "source": SOURCE} | {str(p): (p,) for p in Path}
    variants = {UNEDITED: Variant(others)}
    for view in View:
        variants |= {f"{view}: {name}": Variant(others, paths, view) for name, paths in path_sets.items()}
    for path in Path:
        rest_of_paths = tuple(p for p in Path if p != path)
        variants[f"hidden: all but {path}"] = Variant(others, rest_of_paths)
    for blocked in (Blocked.SPIKED, Blocked.UNSPIKED):
        variants[f"{blocked} keys blocked"] = Variant(others, blocked=blocked)
        for name in ("source", "key", "all"):
            variants[f"{blocked} keys blocked, hidden: {name}"] = Variant(others, path_sets[name], blocked=blocked)
    variants |= {f"write {output}": Variant(others, output=output) for output in (Output.NOTHING, Output.MEAN)}
    groups = {"strong heads": strong, "other heads": rest}
    for group, heads in groups.items():
        for name in ("all", "reader", "source", "query", "gate"):
            variants[f"{group}, hidden: {name}"] = Variant(heads, path_sets[name])
        variants[f"{group}, spiked keys blocked"] = Variant(heads, blocked=Blocked.SPIKED)
        for output in (Output.NOTHING, Output.MEAN):
            variants[f"{group}, write {output}"] = Variant(heads, output=output)
    for head in others:
        variants[f"head {head}, hidden: all"] = Variant((head,), ALL_PATHS)
        variants[HEAD_REMOVED.format(head)] = Variant((head,), output=Output.NOTHING)
    return variants


@dataclass(frozen=True)
class SpikePathsConfig:
    base: NeuronAblationConfig
    spike_layer: int
    canceller: int
    strong_heads: tuple[int, ...]
    """Heads that read the spike strongly, tested as a group and shown one by one in the examples."""
    means_path: str
    num_rows: int
    example_rows: int
    output_path: str


def run_probe(config: SpikePathsConfig) -> dict[str, np.ndarray]:
    base, spike = config.base, config.spike_layer
    num_heads, head_dim, hidden_dim = base.model.num_heads, base.model.inferred_head_dim, base.model.hidden_dim
    if spike + 2 != base.model.num_layers:
        raise ValueError("The cancelling layer must be the last one")
    with fsspec.open(config.means_path, "rb") as f:
        mean = np.load(io.BytesIO(f.read()))["mlp"][spike, 0]
    unit = np.asarray(mean / np.linalg.norm(mean), np.float32)
    other = np.random.default_rng(0).standard_normal(hidden_dim).astype(np.float32)
    other -= (other @ unit) * unit
    other /= np.linalg.norm(other)
    probe = probe_batch(base.data, config.num_rows, PROBE_SEQ_LEN)
    synthetic, copied = copy_rows(np.random.default_rng(0), COPY_ROWS_PER_KIND, PROBE_SEQ_LEN)
    kinds = np.repeat(np.arange(len(COPY_KINDS) + 1), [config.num_rows, *[COPY_ROWS_PER_KIND] * len(COPY_KINDS)])
    tokens = np.concatenate([probe.tokens, synthetic]).astype(np.int32)
    segments = np.concatenate([probe.segment_ids, np.zeros_like(synthetic)]).astype(np.int32)
    loss_weight = np.concatenate([probe.loss_weight, predicts(copied)]).astype(np.float32)
    example_rows = np.linspace(0, config.num_rows - 1, config.example_rows).round().astype(int)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    variants = build_variants(num_heads, config.canceller, config.strong_heads)
    shown = [np.arange(num_heads) == h for h in config.strong_heads]
    shown.append(~np.isin(np.arange(num_heads), (*config.strong_heads, config.canceller)))
    shown_heads = np.stack(shown).astype(np.float32)

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def replicated(tree):
        return jax.tree.map(lambda x: jax.sharding.reshard(x, P()), tree)

    @jax.jit
    def stream(params, ids, segment_ids):
        before, mlp_out = stream_around_mlp(to_dropless(cast(params)), spike, ids, segment_ids)
        return before, mlp_out, _along(mlp_out, jnp.asarray(unit))[..., 0]

    @functools.partial(jax.jit, static_argnames="view")
    def normalized_view(params, before, mlp_out, size, ids, view: View | None):
        """What the last attention reads, after its norms."""
        block = jax.tree.map(lambda leaf: leaf[spike + 1], cast(params).stacked_blocks.stacked)
        u = jnp.asarray(unit)
        own = before.astype(jnp.float32) + mlp_out.astype(jnp.float32)
        ordinary = (ids != BOS_ID)[..., None]
        size = size[..., None]
        hidden = own - ordinary * jnp.maximum(size - LOW_SPIKE, 0.0) * u
        spiked = ordinary & (size > SPIKED_ABOVE * HIGH_SPIKE)
        x = {
            None: own,
            View.HIDDEN: hidden,
            View.EVERYWHERE: own + ordinary * (HIGH_SPIKE - size) * u,
            View.SHRUNK: hidden,
            View.UNSHRUNK: own,
            View.OTHER_DIRECTION: hidden + ordinary * jnp.maximum(size - LOW_SPIKE, 0.0) * jnp.asarray(other),
            View.ALONE: jnp.where(spiked, size * u, own),
        }[view].astype(before.dtype)
        normed = block.rms_attn(x)
        shrink = jnp.linalg.norm(hidden, axis=-1, keepdims=True) / jnp.linalg.norm(own, axis=-1, keepdims=True)
        if view == View.SHRUNK:
            normed = (normed * shrink).astype(normed.dtype)
        if view == View.UNSHRUNK:
            normed = (normed / shrink).astype(normed.dtype)
        # XLA rejects a bf16 argument that feeds a matrix product directly, so the views cross between programs as fp32.
        return block.attn_gated_norm(normed).astype(jnp.float32)

    def head_reads(block, normed, mask) -> dict[Path, jax.Array]:
        """Per head: query, key and value as the model hands them to its attention backend, and the output gate."""
        calls: list[tuple[jax.Array, ...]] = []
        with recorded_attention(calls):
            block.attn(normed, mask, disable_rope=jnp.array(True), is_global=jnp.array(True))
        ((q, k, v, _),) = calls
        q, k, v = (jax.sharding.reshard(t.astype(jnp.float32), _PER_ROW) for t in (q, k, v))
        k, v = (align_kv_heads(t, num_q_heads=num_heads) for t in (k, v))
        gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dh->bsh", normed, block.attn.attn_gate).astype(jnp.float32))
        return {Path.QUERY: q, Path.KEY: k, Path.VALUE: v, Path.OWN_VALUE: v, Path.GATE: gate[..., None]}

    @jax.jit
    def finish(params, before, mlp_out, size, ids, segment_ids, own, edited, switches, mean_output, reference, weights):
        """Score one variant. ``switches`` holds its choices per head, so every variant shares one compilation."""
        model = to_dropless(cast(params))
        block = jax.tree.map(lambda leaf: leaf[spike + 1], model.stacked_blocks.stacked)
        mask = document_mask(base.model.sliding_window, segment_ids, True)
        u = jnp.asarray(unit)
        ordinary = ids != BOS_ID
        spiked = ordinary & (size > SPIKED_ABOVE * HIGH_SPIKE)
        own_reads, edited_reads = (head_reads(block, x.astype(before.dtype), mask) for x in (own, edited))
        reads = {
            path: jnp.where(switches["paths"][i][None, None, :, None], edited_reads[path], own_reads[path])
            for i, path in enumerate(Path)
        }
        is_first = segment_ids != jnp.pad(segment_ids, ((0, 0), (1, 0)), constant_values=-1)[:, :-1]
        blocked = jnp.stack([spiked, ~spiked]) & ~is_first
        blocked = jnp.einsum("ch,cbk->bhk", switches["blocked"], blocked.astype(jnp.float32)) > 0
        allowed = mask.materialize_mask(ids.shape[1], ids.shape[1])[:, None] & ~blocked[:, :, None, :]
        scores = jnp.einsum("bqhd,bkhd->bhqk", reads[Path.QUERY], reads[Path.KEY]) / np.sqrt(head_dim)
        attention = jax.nn.softmax(jnp.where(allowed, scores, -jnp.inf), axis=-1)
        found = jnp.einsum("bhqk,bkhd->bqhd", attention, reads[Path.VALUE])
        v = reads[Path.OWN_VALUE]
        along_value = jnp.sum(found * v, axis=-1, keepdims=True) / (jnp.sum(v * v, axis=-1, keepdims=True) + 1e-6)
        written = reads[Path.GATE] * (found - along_value * v)
        w_o = jax.sharding.reshard(block.attn.w_o, P(None, None)).astype(jnp.float32)
        w_o = w_o.reshape(num_heads, head_dim, hidden_dim)

        def project(heads):
            return jnp.einsum("bqhd,h,hdm->bqm", written, heads, w_o)

        chosen = switches["heads"]
        picked = project(chosen)
        with_weight = weights[:, 2]
        picked_mean = jnp.einsum("bqm,bq->m", picked, with_weight, out_sharding=P()) / jnp.sum(with_weight)
        changed = jnp.where(spiked[..., None], mean_output, picked)
        picked = jnp.where(switches["mean"], changed, picked) * (1.0 - switches["nothing"])
        out = (picked + project(1.0 - chosen)).astype(before.dtype)
        if block.sconv_attn is not None:
            out = block.sconv_attn(out, segment_ids)
        x = before.astype(jnp.float32) + mlp_out.astype(jnp.float32) + out.astype(jnp.float32)
        x = x - ordinary[..., None] * (_along(x, u) - _along(before, u)) * u
        _, _, logp = finish_last_block(model, block, x.astype(before.dtype), ids, segment_ids)

        labels = jax.nn.one_hot(jnp.pad(ids[:, 1:], ((0, 0), (0, 1))), logp.shape[-1], dtype=jnp.float32)
        top_logp, top_ids = jax.lax.top_k(logp, TOP_TOKENS)
        per_token = {
            "loss": -jnp.sum(logp * labels, axis=-1),
            "entropy": -jnp.sum(jnp.exp(logp) * logp, axis=-1),
            "kl": (
                jnp.zeros(ids.shape, out_sharding=_BATCH_SPEC)
                if reference is None
                else jnp.sum(jnp.exp(reference) * (reference - logp), axis=-1)
            ),
        }
        each_weight, each_index = jax.lax.top_k(attention, TOP_KEYS)
        shown = jnp.einsum("bhqk,gh->bqgk", attention, jnp.asarray(shown_heads / shown_heads.sum(1, keepdims=True)))
        key_weight, key_index = jax.lax.top_k(shown, TOP_KEYS)
        examples = {"top_ids": top_ids, "top_logp": top_logp, "key_weight": key_weight, "key_index": key_index}
        examples |= {
            "head_key_weight": jnp.moveaxis(each_weight, 1, 2),
            "head_key_index": jnp.moveaxis(each_index, 1, 2),
        }
        examples = {name: x[jnp.asarray(example_rows)] for name, x in replicated(examples).items()}
        # Attention given to spiked keys, beside the share of readable keys that are spiked.
        to_spiked = jnp.einsum("bhqk,bk->bhq", attention, spiked.astype(jnp.float32))
        readable = mask.materialize_mask(ids.shape[1], ids.shape[1]).astype(jnp.float32)
        available = jnp.einsum("bqk,bk->bq", readable, spiked.astype(jnp.float32)) / jnp.sum(readable, axis=-1)
        total = jnp.sum(weights, axis=(0, 2))
        before_edit = logp if reference is None else reference
        effect = before_edit - logp  # what the chosen heads add to each token's log probability
        position = jnp.arange(ids.shape[1])
        from_start = position - jax.lax.cummax(jnp.where(is_first, position, 0), axis=1)
        one_hot = jax.nn.one_hot(ids, logp.shape[-1], dtype=jnp.float32)
        one_hot_next = jnp.pad(one_hot[:, 1:], ((0, 0), (0, 1), (0, 0)))
        read = jnp.einsum("bhqk,h->bqk", attention, chosen / jnp.sum(chosen))
        read = read * (from_start >= DOCUMENT_START)[:, None, :]
        read_total = jnp.einsum("bqk,bcq->c", read, weights, out_sharding=P())
        is_past = (position[:, None] > position[None, :])[None]

        def on_tokens(values, tokens):  # [B, Q, V] values at the token each key holds
            return jnp.einsum("bqv,bkv->bqk", values, tokens)

        same = on_tokens(one_hot, one_hot) * readable * is_past
        is_new = jnp.sum(same, axis=-1) == 0  # the token's first time in its document
        probability_change = jnp.exp(before_edit) - jnp.exp(logp)
        in_document = on_tokens(probability_change, one_hot) * readable * is_new[:, None, :]
        stats = {
            "to_spiked": jnp.einsum("bhq,bcq->ch", to_spiked, weights, out_sharding=P()) / total[:, None],
            "available": jnp.einsum("bq,bcq->c", available, weights, out_sharding=P()) / total,
            "picked_mean": picked_mean,
            # Mean change in log probability of the tokens read, and of the tokens that followed them.
            "effect_on_read": (
                jnp.einsum("bqk,bqk,bcq->c", read, on_tokens(effect, one_hot), weights, out_sharding=P()) / read_total
            ),
            "effect_on_next": (
                jnp.einsum("bqk,bqk,bcq->c", read * is_past, on_tokens(effect, one_hot_next), weights, out_sharding=P())
                / jnp.einsum("bqk,bcq->c", read * is_past, weights, out_sharding=P())
            ),
            "read_share": read_total / total,
            "effect_on_document": jnp.einsum("bqk,bcq->c", in_document, weights, out_sharding=P()) / total,
            "effect_on_vocabulary": jnp.einsum("bqv,bcq->cv", effect, weights, out_sharding=P())[:3] / total[:3, None],
        }
        return replicated(per_token), examples, replicated(stats), logp

    def switches_of(variant: Variant) -> dict[str, np.ndarray]:
        heads = np.isin(np.arange(num_heads), variant.heads)
        kinds = (Blocked.SPIKED, Blocked.UNSPIKED)
        return {
            "heads": heads.astype(np.float32),
            "paths": np.stack([heads & (path in variant.paths) for path in Path]),
            "blocked": np.stack([heads & (variant.blocked == kind) for kind in kinds]).astype(np.float32),
            "mean": np.asarray(variant.output == Output.MEAN),
            "nothing": np.asarray(variant.output == Output.NOTHING, np.float32),
        }

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        ids, segment_ids = on_mesh(tokens), on_mesh(segments)
        before, mlp_out, size = stream(params, ids, segment_ids)
        spike_size = np.asarray(jax.jit(replicated)(size))
        scored = loss_weight * (tokens != BOS_ID)
        is_real = kinds[:, None] == 0
        has = {
            "all": np.broadcast_to(is_real, scored.shape),
            "without": is_real & (spike_size < WITHOUT_BELOW * HIGH_SPIKE),
            "with": is_real & (spike_size > WITH_ABOVE * HIGH_SPIKE),
        }
        has |= {kind: np.broadcast_to(kinds[:, None] == i + 1, scored.shape) for i, kind in enumerate(COPY_KINDS)}
        class_weight = np.stack([scored * has[name] for name in CLASSES], axis=1).astype(np.float32)
        weights = jax.make_array_from_callback(
            class_weight.shape,
            jax.sharding.NamedSharding(mesh, P(_BATCH_SPEC[0], None, None)),
            functools.partial(operator.getitem, class_weight),
        )
        out = {
            "tokens": tokens,
            "segment_ids": segments,
            "loss_weight": loss_weight,
            "kinds": kinds,
            "sets": np.asarray(probe.sets),
            "spike_size": spike_size,
            "example_rows": example_rows,
            "classes": np.asarray(CLASSES),
            "class_tokens": class_weight.sum(2),
            "variants": np.asarray(list(variants)),
        }
        own = normalized_view(params, before, mlp_out, size, ids, None)
        # Variants that share a view sit together, so only one edited stream is held.
        edited, held = own, None
        reference, baseline = None, {}
        heads_removed = {HEAD_REMOVED.format(head): head for head in range(num_heads)}
        means: dict[tuple[int, ...], jax.Array] = {}
        score = functools.partial(finish, params, before, mlp_out, size, ids, segment_ids, own)

        def mean_output(heads: tuple[int, ...]):
            if heads not in means:
                stats = score(own, switches_of(Variant(heads)), jnp.zeros(hidden_dim), reference, weights)[2]
                means[heads] = np.asarray(stats["picked_mean"])
            return means[heads]

        for name, variant in variants.items():
            if variant.paths and variant.view != held:
                edited, held = normalized_view(params, before, mlp_out, size, ids, variant.view), variant.view
            fill = mean_output(variant.heads) if variant.output == Output.MEAN else np.zeros(hidden_dim, np.float32)
            view = edited if variant.paths else own
            per_token, examples, stats, logp = score(view, switches_of(variant), fill, reference, weights)
            per_token = {key: np.asarray(value) for key, value in per_token.items()}
            if reference is None:
                reference, baseline = logp, per_token
            del logp
            for key, value in per_token.items():
                out[f"{key}_sum/{name}"] = np.einsum("bq,bcq->bc", value, class_weight)
            own_keys = ("picked_mean", "effect_on_vocabulary")
            if name.startswith("head "):
                out |= {f"{key}/{name}": np.asarray(value) for key, value in stats.items() if key not in own_keys}
            else:
                out[f"loss_change/{name}"] = (per_token["loss"] - baseline["loss"]).astype(np.float16)
                out[f"entropy_change/{name}"] = (per_token["entropy"] - baseline["entropy"]).astype(np.float16)
                out |= {f"{key}/{name}": np.asarray(value) for key, value in stats.items() if key not in own_keys}
            each_head = {key: np.asarray(examples.pop(key)) for key in ("head_key_weight", "head_key_index")}
            examples = {key: np.asarray(value) for key, value in examples.items()}
            if name in EXAMPLE_VARIANTS:
                out |= {f"{key}/{name}": value for key, value in examples.items()}
            if name == UNEDITED:
                own_examples = examples | each_head
            if name in heads_removed:
                # Where removing the head moves the prediction most: at most one place per 64 tokens of a row.
                moved = per_token["kl"][example_rows] * scored[example_rows]
                blocks = moved.reshape(len(moved), -1, min(64, moved.shape[1]))
                at = blocks.argmax(-1) + np.arange(blocks.shape[1]) * blocks.shape[2]
                row, block_at = np.unravel_index(np.argsort(-blocks.max(-1), axis=None)[:HEAD_EXAMPLES], at.shape)
                where, head = (row, at[row, block_at]), heads_removed[name]
                out[f"example_at/{name}"] = np.stack([example_rows[row], where[1]])
                out[f"example_kl/{name}"] = moved[where]
                out[f"example_without/{name}"] = examples["top_ids"][where]
                out[f"example_with/{name}"] = own_examples["top_ids"][where]
                for key in each_head:
                    out[f"example_{key}/{name}"] = own_examples[key][where][:, head]
                out[f"effect_on_vocabulary/{name}"] = np.asarray(stats["effect_on_vocabulary"]).astype(np.float16)
            change = out[f"loss_sum/{name}"].sum(0) - out[f"loss_sum/{UNEDITED}"].sum(0)
            logger.info("PATHS %s: %s", name, np.round(change / class_weight.sum((0, 2)), 4).tolist())
        out |= {"loss": baseline["loss"], "entropy": baseline["entropy"]}
        reference = None

        @jax.jit
        def own_losses(params, ids, segment_ids):
            mask = AttentionMask.causal().with_segment_ids(segment_ids)
            losses = to_dropless(cast(params)).next_token_loss(ids, None, mask=mask, reduction="none")
            return jax.sharding.reshard(losses, P())

        out["loss_model"] = np.asarray(own_losses(params, ids, segment_ids))
        gap = np.average(out["loss"] - out["loss_model"], weights=loss_weight)
        logger.info("PATHS unedited minus model loss %.5f", gap)
    return out


def _run_local(config: SpikePathsConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    arrays = run_probe(config)
    if jax.process_index() == 0:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        with fsspec.open(prefix_join(config.output_path, "paths.npz"), "wb") as f:
            f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_spike_paths(config: SpikePathsConfig) -> None:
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
@build_options
def main(run_id: str, means: str, checkpoint: str) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> SpikePathsConfig:
        return SpikePathsConfig(
            base=step.build_config(ctx),
            spike_layer=46,
            canceller=40,
            strong_heads=(1, 44, 2),
            means_path=means,
            num_rows=96,
            example_rows=48,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_spike_paths, build_config=build_config)


if __name__ == "__main__":
    main()
