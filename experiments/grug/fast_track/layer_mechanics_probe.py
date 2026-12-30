# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How an mvb-d2048 (#13705) run 3 / run 4 checkpoint makes its next-token prediction, layers 30 (KDA) and 31 (MLA).

The final AttnRes readout mixes 9 sources (the embedding, the 7 finished blocks of 4 layers, and the partial sum of
the last block, layers 28-31) and the final norm (RMS, gain, GatedNorm) feeds the head. Frozen at each token's norm
scale and gate, every sublayer output then adds a share of the target's centered logit (its direct logit attribution,
DLA), and the shares of the embedding and the 64 sublayers sum to that logit. The probe, over ``--sequences`` packed
training-mixture sequences masked by document:

1. Per token: loss, entropy, top probability, the final readout weights, the DLA of the embedding and every sublayer
   and, on a second pass, of every attention head of every layer (``model.HEAD_DLA_DIRECTION``).
2. Total effects: loss with each sublayer zeroed, each attention head of layers ``HEAD_LAYERS`` zeroed, each of those
   layers' shared experts zeroed, and a few combinations (``model.SUBLAYER_SCALE``, ``HEAD_SCALE``,
   ``SHARED_NEURON_ABLATION``, all traced, so one compile serves every variant).
3. The MLA heads' softmax rows for ``--queries`` sampled queries per batch (``attention_rows_probe``), reduced on the
   host to per-head pattern scores: distance, self / previous-token / document-start mass, induction (the key after an
   earlier copy of the current token), copy (a key equal to the next token), entropy and the logit parts.
4. Per sublayer, the mean of its DLA-scaled write through the head: the tokens it promotes and suppresses on average.

Uploads the arrays as a W&B artifact.

    python -m experiments.grug.fast_track.layer_mechanics_probe --checkpoint <ckpt dir> --artifact <name>
"""

import argparse
import dataclasses
import logging
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import wandb
from jax.sharding import NamedSharding, reshard
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from rigging.secrets import require_secret

from experiments.grug.fast_track import attention_rows_probe, trace_capture
from experiments.grug.fast_track import model as grug_model
from experiments.grug.fast_track.activation_probe import BATCH_AXES, MP_POLICY, packed_sequences, restore
from experiments.grug.fast_track.attn_res_embed_probe import model_config
from experiments.grug.fast_track.model import (
    _LAYER_KNOB_PREFIX,
    ATTN_ROWS_STAT,
    HEAD_DLA_STAT,
    PROBE_STAT,
    SharedExpertPlacement,
    Transformer,
    _logit_cap,
    _stack_layer_indices,
)
from experiments.grug.fast_track.train import _cast_to_compute

logger = logging.getLogger(__name__)

HEAD_LAYERS = tuple(range(24, 32))
SHARED_LAYERS = tuple(range(24, 32))
LOGIT_CHUNK = 512
LENS_TOKENS = 30
MIN_QUERY_POSITION = 64
SUBLAYERS = ("attn", "mlp")
HALF = ("dla", "head_dla", "entropy", "top_p", "loss", "weights", "target_logit", "hidden_err", "mix_err")
"""Per-token arrays saved in float16 (the rest, which can exceed its range, stay float32)."""


@dataclasses.dataclass(frozen=True)
class Variant:
    name: str
    sublayer: np.ndarray
    """``[L, 2]`` multipliers."""
    head: np.ndarray
    """``[L, H]`` multipliers."""
    shared: np.ndarray
    """``[L, 2I]`` mask of shared neurons set to zero."""


def variants(num_layers: int, num_heads: int, shared_width: int) -> list[Variant]:
    def make(name, sub=(), heads=(), shared=()):
        s = np.ones((num_layers, 2), np.float32)
        for layer, part in sub:
            s[layer, part] = 0
        h = np.ones((num_layers, num_heads), np.float32)
        for layer, head in heads:
            h[layer, head] = 0
        m = np.zeros((num_layers, shared_width), np.float32)
        for layer in shared:
            m[layer] = 1
        return Variant(name, s, h, m)

    both = lambda *layers: [(layer, p) for layer in layers for p in (0, 1)]  # noqa: E731
    out = [make("base")]
    out += [make(f"sub_L{layer}_{SUBLAYERS[p]}", [(layer, p)]) for layer in range(num_layers) for p in (0, 1)]
    out += [make(f"layer_L{layer}", both(layer)) for layer in HEAD_LAYERS]
    out += [make(f"head_L{layer}_h{h}", heads=[(layer, h)]) for layer in HEAD_LAYERS for h in range(num_heads)]
    out += [make(f"shared_L{layer}", shared=[layer]) for layer in SHARED_LAYERS]
    out += [
        make("layers_L30_L31", both(30, 31)),
        make("layers_L28_L31", both(28, 29, 30, 31)),
        make("layers_L24_L27", both(24, 25, 26, 27)),
        make("L31_and_L30_attn", [*both(31), (30, 0)]),
        make("L31_and_L30_mlp", [*both(31), (30, 1)]),
        make("L31_attn_and_L30", [*both(30), (31, 0)]),
        make("L31_mlp_and_L30", [*both(30), (31, 1)]),
        make("mlp_L27_L28", [(27, 1), (28, 1)]),
        make("mlp_L27_to_L30", [(27, 1), (28, 1), (29, 1), (30, 1)]),
        make("shared_L27_L28", shared=[27, 28]),
        make("attn_L29_to_L31", [(29, 0), (30, 0), (31, 0)]),
    ]
    return out


def final_scale(model: Transformer, mixed: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The final norm at each token, frozen: ``hidden = mixed * scale``, and ``hidden``."""
    norm, gated = model.final_norm, model.final_gated_norm
    x = reshard(mixed.astype(jnp.float32), P(BATCH_AXES, None, None))
    inv = jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + norm.eps)
    gain = reshard(norm.gain().astype(jnp.float32), P(None))
    n = x * inv * gain
    if gated is None:
        return inv * gain, n
    w_down = reshard(gated.w_down.astype(jnp.float32), P(None, None))
    w_up = reshard(gated.w_up.astype(jnp.float32), P(None, None))
    hidden = jax.nn.silu(jnp.einsum("bsd,dr->bsr", n, w_down))
    gate = jax.nn.sigmoid(jnp.einsum("bsr,rd->bsd", hidden, w_up))
    return inv * gain * gate, n * gate


def head_terms(model: Transformer, hidden: jax.Array, labels: jax.Array) -> dict[str, jax.Array]:
    """Per position: loss of the next token, entropy, top probability and the model's top token."""
    cap = _logit_cap(model.config)
    head = model.output_proj
    b, s, _ = hidden.shape
    spec = P(BATCH_AXES, None, None)

    def chunk(i):
        h = jax.lax.dynamic_slice_in_dim(hidden, i * LOGIT_CHUNK, LOGIT_CHUNK, axis=1)
        y = jax.lax.dynamic_slice_in_dim(labels, i * LOGIT_CHUNK, LOGIT_CHUNK, axis=1)
        logits = jnp.einsum("bsh,hv->bsv", h, head.astype(h.dtype), out_sharding=spec).astype(jnp.float32)
        if cap is not None:
            logits = cap * jnp.tanh(logits / cap)
        lse = jax.nn.logsumexp(logits, axis=-1)
        p = jnp.exp(logits - lse[..., None])
        picked = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
        entropy = -jnp.sum(p * (logits - lse[..., None]), axis=-1)
        return lse - picked, entropy, jnp.max(p, axis=-1), jnp.argmax(logits, axis=-1).astype(jnp.int32)

    loss, entropy, top, argmax = jax.lax.map(chunk, jnp.arange(s // LOGIT_CHUNK))
    fold = lambda x: jnp.moveaxis(x, 0, 1).reshape(b, s)  # noqa: E731
    return {"loss": fold(loss), "entropy": fold(entropy), "top_p": fold(top), "argmax": fold(argmax)}


def target_direction(model: Transformer, labels: jax.Array, scale: jax.Array) -> jax.Array:
    """``scale * (W_U[:, y] - mean_v W_U[:, v])``: a vector's dot with it is its share of the centered target logit."""
    head = reshard(model.output_proj.astype(jnp.float32), P(None, None))  # [D, V]
    columns = head.T.at[labels].get(out_sharding=P(BATCH_AXES, None, None))
    return scale * (columns - jnp.mean(head, axis=1))


def make_trace_step(cfg):
    """Pass 1: per-token outcomes, readout weights, the sublayer DLA, and each sublayer's mean scaled write."""
    mp = jmp.get_policy(MP_POLICY)
    num_layers, per_block = cfg.num_layers, cfg.num_layers // cfg.attn_res_num_blocks

    @eqx.filter_jit
    def step(model: Transformer, tokens: jax.Array, segments: jax.Array, labels: jax.Array, valid: jax.Array):
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        hidden_model, metrics = model(tokens, mask=mask, return_routing=True)
        out = head_terms(model, hidden_model, labels)

        sources = metrics[f"{PROBE_STAT}trace_final_sources"].astype(jnp.float32)  # [N, B, S, D]
        sources = reshard(sources, P(None, BATCH_AXES, None, None))
        weights = metrics[f"{PROBE_STAT}trace_final_weights"].astype(jnp.float32)  # [N, B, S]
        weights = reshard(weights, P(None, BATCH_AXES, None))
        mixed = reshard(metrics[f"{PROBE_STAT}trace_final_mixed"].astype(jnp.float32), P(BATCH_AXES, None, None))
        hidden_model = reshard(hidden_model, P(BATCH_AXES, None, None))
        scale, hidden = final_scale(model, mixed)
        direction = target_direction(model, labels, scale)
        out["weights"] = weights
        out["target_logit"] = jnp.sum(mixed * direction, axis=-1)  # = hidden . (W_U[:, y] - mean_v W_U[:, v])
        out["hidden_err"] = jnp.sqrt(jnp.mean(jnp.square(hidden - hidden_model.astype(jnp.float32)), axis=-1))
        out["mix_err"] = jnp.sqrt(jnp.mean(jnp.square(mixed - jnp.einsum("nbs,nbsd->bsd", weights, sources)), -1))
        out["direction"] = direction
        dla, writes, block_sums = [], [], {}
        vmask = valid.astype(jnp.float32)[..., None]
        count = jnp.maximum(jnp.sum(vmask), 1.0)
        for layer in range(num_layers):
            source = layer // per_block + 1
            for part in SUBLAYERS:
                v = metrics[f"{_LAYER_KNOB_PREFIX}trace_{part}_out_L{layer}"].astype(jnp.float32)
                v = reshard(v, P(BATCH_AXES, None, None))
                w = weights[source][..., None]
                dla.append(jnp.sum(w * v * direction, axis=-1))
                writes.append(jnp.sum(w * v * scale * vmask, axis=(0, 1)) / count)
                block_sums[source] = block_sums.get(source, 0.0) + v
        e = sources[0]
        dla.insert(0, jnp.sum(weights[0][..., None] * e * direction, axis=-1))
        # The model accumulates the last block's partial in the compute dtype; with its large sublayer writes the
        # rounding is a component of its own. Its share, and the outcome with the partial summed in float32.
        last = sources.shape[0] - 1
        rounding = sources[last] - block_sums[last]
        w_last = weights[last][..., None]
        dla.append(jnp.sum(w_last * rounding * direction, axis=-1))
        _, exact_hidden = final_scale(model, mixed - w_last * rounding)
        out["loss_exact_partial"] = head_terms(model, exact_hidden, labels)["loss"]
        late = {}
        for layer in range(num_layers - 8, num_layers):
            w = weights[layer // per_block + 1][..., None]
            for part in SUBLAYERS:
                v = metrics[f"{_LAYER_KNOB_PREFIX}trace_{part}_out_L{layer}"].astype(jnp.float32)
                late[(layer, part)] = w * reshard(v, P(BATCH_AXES, None, None))
        out["late_mixed_norm"] = jnp.stack([jnp.linalg.norm(x, axis=-1) for x in late.values()])  # [16, B, S]
        a, b = late[(27, "mlp")], late[(28, "mlp")]
        out["cos_L27m_L28m"] = jnp.sum(a * b, -1) / (jnp.linalg.norm(a, axis=-1) * jnp.linalg.norm(b, axis=-1) + 1e-30)
        out["norm_L27m_plus_L28m"] = jnp.linalg.norm(a + b, axis=-1)
        out["norm_late_sum"] = jnp.linalg.norm(sum(late.values()), axis=-1)
        out["norm_mixed"] = jnp.linalg.norm(mixed, axis=-1)
        writes.insert(0, jnp.sum(weights[0][..., None] * e * scale * vmask, axis=(0, 1)) / count)
        out["dla"] = jnp.stack(dla)  # [1 + 2L, B, S]
        out["writes"] = jnp.stack(writes)  # [1 + 2L, D]
        out["block_err"] = jnp.stack(
            [jnp.sqrt(jnp.mean(jnp.square(block_sums[n] - sources[n]))) for n in sorted(block_sums)]
        )
        out["source_rms"] = jnp.sqrt(jnp.mean(jnp.square(sources), axis=-1))
        return out

    return step


def make_head_step(cfg):
    """Pass 2: every attention head's output dotted with the pass-1 target direction (before readout weights)."""
    mp = jmp.get_policy(MP_POLICY)

    @eqx.filter_jit
    def step(model: Transformer, tokens: jax.Array, segments: jax.Array, direction: jax.Array):
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        grug_model.HEAD_DLA_DIRECTION = direction
        try:
            _, metrics = model(tokens, mask=mask, return_routing=True)
        finally:
            grug_model.HEAD_DLA_DIRECTION = None
        return jnp.stack([metrics[f"{HEAD_DLA_STAT}_L{layer}"] for layer in range(cfg.num_layers)])  # [L, B, S, H]

    return step


def make_ablation_step(cfg):
    mp = jmp.get_policy(MP_POLICY)

    @eqx.filter_jit
    def step(model, tokens, segments, labels, sublayer, head, shared_mask):
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        grug_model.SUBLAYER_SCALE, grug_model.HEAD_SCALE = sublayer, head
        grug_model.SHARED_NEURON_ABLATION = (shared_mask, jnp.zeros_like(shared_mask))
        try:
            hidden, _ = model(tokens, mask=mask, return_routing=True)
        finally:
            grug_model.SUBLAYER_SCALE = grug_model.HEAD_SCALE = grug_model.SHARED_NEURON_ABLATION = None
        return head_terms(model, hidden, labels)["loss"]

    return step


def make_rows_step(cfg, softmax_layers: tuple[int, ...]):
    mp = jmp.get_policy(MP_POLICY)

    @eqx.filter_jit
    def step(model, tokens, segments, rows, positions):
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        with attention_rows_probe.attention_rows_probe(rows, positions):
            _, metrics = model(tokens, mask=mask, return_routing=True)
        return jnp.stack([metrics[f"{ATTN_ROWS_STAT}_L{layer}"] for layer in softmax_layers])  # [G, Q, H, F, S]

    return step


ROW_SCORES = (
    "mean_distance",
    "mean_log2_distance",
    "self",
    "previous",
    "local_8",
    "doc_start",
    "induction",
    "copy_next",
    "same_token",
    "entropy",
    "logit_prev",
    "logit_cur",
    "logit_bias",
    "doc_tokens",
)


def row_scores(rows: np.ndarray, tokens: np.ndarray, segments: np.ndarray, q_rows, q_pos) -> np.ndarray:
    """``[G, Q, H, len(ROW_SCORES)]`` pattern scores from ``rows`` ``[G, Q, H, F, S]`` (field 0 the softmax weight; the
    logit parts in fields 1-3)."""
    g, q, h, _, s = rows.shape
    out = np.zeros((g, q, h, len(ROW_SCORES)), np.float32)
    keys = np.arange(s)
    for i in range(q):
        r, p = int(q_rows[i]), int(q_pos[i])
        seq, seg = tokens[r], segments[r]
        in_doc = (keys <= p) & (seg == seg[p])
        start = int(np.argmax(in_doc))
        a = np.where(in_doc, rows[:, i, :, 0, :], 0.0)  # [G, H, S]
        a = a / np.maximum(a.sum(-1, keepdims=True), 1e-30)
        dist = (p - keys).astype(np.float32)
        prev_tok = np.concatenate([[-1], seq[:-1]])
        nxt = seq[p + 1] if p + 1 < s else -1
        masks = {
            "self": keys == p,
            "previous": keys == p - 1,
            "local_8": (dist < 8) & in_doc,
            "doc_start": keys == start,
            "induction": in_doc & (keys > start) & (keys < p) & (prev_tok == seq[p]),
            "copy_next": in_doc & (keys < p) & (seq == nxt),
            "same_token": in_doc & (keys < p) & (seq == seq[p]),
        }
        col = {name: n for n, name in enumerate(ROW_SCORES)}
        out[:, i, :, col["mean_distance"]] = a @ dist
        out[:, i, :, col["mean_log2_distance"]] = a @ np.log2(dist + 1)
        for name, m in masks.items():
            out[:, i, :, col[name]] = a @ m.astype(np.float32)
        out[:, i, :, col["entropy"]] = -np.sum(a * np.log(np.maximum(a, 1e-30)), axis=-1)
        for f, name in ((1, "logit_prev"), (2, "logit_cur"), (3, "logit_bias")):
            out[:, i, :, col[name]] = np.sum(a * np.where(in_doc, rows[:, i, :, f, :], 0.0), axis=-1)
        out[:, i, :, col["doc_tokens"]] = p - start + 1
    return out


def lens(checkpoint_head: np.ndarray, writes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per component, the tokens its mean scaled write promotes and suppresses, and the logit std it adds."""
    logits = writes @ checkpoint_head  # [C, V]
    logits = logits - logits.mean(axis=1, keepdims=True)
    return np.argsort(-logits, axis=1)[:, :LENS_TOKENS], np.argsort(logits, axis=1)[:, :LENS_TOKENS], logits.std(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--sequences", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--queries", type=int, default=48)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    # Shared-expert ablation needs the shared pre-activations, which only a placement other than ``overlap`` reports.
    cfg = dataclasses.replace(model_config(), moe_shared_placement=SharedExpertPlacement.FUSED)
    softmax_layers, _ = _stack_layer_indices(cfg)
    assert cfg.num_heads == cfg.mla_num_heads, (cfg.num_heads, cfg.mla_num_heads)
    shared_width = cfg.num_shared_experts * cfg.shared_expert_intermediate_dim
    all_variants = variants(cfg.num_layers, cfg.num_heads, shared_width)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1, model_axis_size=1)
    tokens, segments = packed_sequences(args.sequences, cfg.max_seq_len)
    labels = np.concatenate([tokens[:, 1:], tokens[:, -1:]], axis=1)
    valid = np.zeros_like(tokens, dtype=bool)
    valid[:, :-1] = segments[:, 1:] == segments[:, :-1]
    print(f"tokens {tokens.shape}, valid {valid.mean():.4f}, softmax layers {softmax_layers}", flush=True)
    rng = np.random.default_rng(0)
    per_token: dict[str, list[np.ndarray]] = {}
    losses: dict[str, list[np.ndarray]] = {v.name: [] for v in all_variants}
    scores, writes_acc, query_meta = [], [], []
    with jax.set_mesh(mesh):
        model = restore(args.checkpoint, cfg, mesh)
        print("restored", flush=True)
        head = np.asarray(jax.device_get(model.output_proj)).astype(np.float32)
        trace_step, head_step = make_trace_step(cfg), make_head_step(cfg)
        ablation_step, rows_step = make_ablation_step(cfg), make_rows_step(cfg, softmax_layers)
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        for start in range(0, args.sequences, args.batch):
            sl = slice(start, start + args.batch)
            batch = [jax.device_put(x[sl], sharding) for x in (tokens, segments, labels, valid)]
            with trace_capture.trace_capture():
                out = trace_step(model, *batch)
            direction = out.pop("direction")
            writes_acc.append(np.asarray(out.pop("writes")))
            for key, value in out.items():
                per_token.setdefault(key, []).append(np.asarray(value))
            per_token.setdefault("head_dla", []).append(np.asarray(head_step(model, batch[0], batch[1], direction)))
            for v in all_variants:
                loss = ablation_step(model, batch[0], batch[1], batch[2], v.sublayer, v.head, v.shared)
                losses[v.name].append(np.asarray(loss))
            b = args.batch
            q_rows = rng.integers(0, b, args.queries)
            q_pos = rng.integers(MIN_QUERY_POSITION, cfg.max_seq_len - 1, args.queries)
            rows = np.asarray(rows_step(model, batch[0], batch[1], jnp.asarray(q_rows), jnp.asarray(q_pos)))
            scores.append(row_scores(rows, tokens[sl], segments[sl], q_rows, q_pos))
            query_meta.append(np.stack([q_rows + start, q_pos], axis=1))
            base = np.concatenate(losses["base"])[valid[: start + b]].mean()
            print(f"batch {start // b + 1}/{-(-args.sequences // b)} base loss {base:.4f}", flush=True)
    arrays = {k: np.concatenate(v, axis=-2) for k, v in per_token.items() if k not in ("block_err", "head_dla")}
    head_dla = np.concatenate(per_token["head_dla"], axis=1)  # [L, N, S, H], before the readout weights
    source_of = np.array([layer // (cfg.num_layers // cfg.attn_res_num_blocks) + 1 for layer in range(cfg.num_layers)])
    head_dla = head_dla * arrays["weights"][source_of][..., None]
    arrays["head_dla"] = head_dla[list(HEAD_LAYERS)]
    arrays["head_dla_mean"] = head_dla[:, valid].mean(axis=1)  # [L, H]
    arrays["head_dla_abs"] = np.abs(head_dla[:, valid]).mean(axis=1)
    arrays["block_err"] = np.stack(per_token["block_err"])
    print(
        "consistency: hidden err",
        float(arrays["hidden_err"].mean()),
        "mix err",
        float(arrays["mix_err"].mean()),
        "block err",
        arrays["block_err"].mean(0).round(4).tolist(),
        "dla sum - target",
        float(np.abs(arrays["dla"].sum(0) - arrays["target_logit"]).mean()),
        "target |logit|",
        float(np.abs(arrays["target_logit"]).mean()),
        flush=True,
    )
    loss_arrays = {name: np.concatenate(v) for name, v in losses.items()}
    base = loss_arrays["base"][valid].mean()
    deltas = {name: float(loss[valid].mean() - base) for name, loss in loss_arrays.items()}
    for name, d in sorted(deltas.items(), key=lambda kv: -kv[1])[:40]:
        print(f"  {name:24s} {d:+.4f}", flush=True)
    writes = np.mean(np.stack(writes_acc), axis=0)
    top, bottom, spread = lens(head, writes)
    keep_per_token = [
        "base",
        *[f"sub_L{layer}_{p}" for layer in range(24, 32) for p in SUBLAYERS],
        *[f"layer_L{layer}" for layer in HEAD_LAYERS],
        *[f"shared_L{layer}" for layer in (30, 31)],
        "layers_L30_L31",
        "layers_L28_L31",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(
            os.path.join(tmp, "mechanics.npz"),
            tokens=tokens,
            segments=segments,
            valid=valid,
            loss_delta_names=np.array(list(deltas)),
            loss_delta=np.array(list(deltas.values()), np.float32),
            row_scores=np.concatenate(scores, axis=1),
            row_score_names=np.array(ROW_SCORES),
            query_meta=np.concatenate(query_meta),
            softmax_layers=np.array(softmax_layers),
            lens_top=top,
            lens_bottom=bottom,
            lens_spread=spread,
            writes=writes.astype(np.float32),
            **{f"loss/{name}": loss_arrays[name].astype(np.float16) for name in keep_per_token},
            **{k: v.astype(np.float16) if v.dtype == np.float32 and k in HALF else v for k, v in arrays.items()},
        )
        wandb.login(key=require_secret("WANDB_API_KEY"))
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


if __name__ == "__main__":
    main()
