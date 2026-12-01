# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A fused multi-token-prediction (MTP) head for the Hero, distilled online from the frozen target.

One dense block, chained over draft depths, with query-only attention over one target layer's cached K/V:

    u   = W_in [rms_e(embed(x_{t+k})); rms_h(h)]                h = target final hidden at t (k = 1), else y^{k-1}
    u  += W_o( gate(a) * Attn(q(a), K_L[<= t], V_L[<= t]) )     a = rms_a(u); q: per-head RMS, half RoPE at t, gain
    u  += W_d( silu(m W_g) * (m W_u) )                           m = rms_m(u)
    y^k = final_gated_norm(final_norm(u))                       the target's frozen final norms
    logits^k = y^k @ output_proj                                 the target's frozen LM head: predicts x_{t+k+1}

K_L and V_L are what target layer L (a sliding-window layer) writes to its KV cache: after the ShortConv, per-head
RMS and half RoPE for K, raw V. The head writes no KV, so serving it adds no KV per sequence, and every draft depth
keeps its query at position t, which sees the target's keys up to t. Training therefore uses the target's own causal
sliding-window mask for every depth.

Training is distillation: per depth k, KL(p_target(x_{t+k+1} | x_<=t+k) || q_head^k), with the depth-k inputs
teacher-forced on the data tokens (the accepted tokens in serving). A position gets weight 0 when its predicted
token is outside the loss mask or in another document.
"""

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from levanter.grug.attention import AttentionMask, attention, fa4_cute_segment_bounds

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer

BF16 = jnp.bfloat16
F32 = jnp.float32
# The target's parameter-free per-head RMS norm of Q and K (`model.rms_norm`).
QK_NORM_EPS = 1e-6
HEAD_CONFIG_FILE = "config.json"


@dataclass(frozen=True)
class HeadConfig:
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    mlp_dim: int
    window: int
    rotary_dim: int
    rope_theta: float
    qk_mult: float
    """Initial per-head query gain: the target's query multiplier."""
    eps: float
    depths: int
    kv_layer: int
    vocab: int
    max_positions: int
    """The target's longest sequence; the drafter's RoPE table must cover the served context."""

    @staticmethod
    def for_target(cfg: GrugModelConfig, *, mlp_dim: int, depths: int, kv_layer: int) -> "HeadConfig":
        """The head for target `cfg`, attending over layer `kv_layer`'s cache.

        Raises:
            ValueError: if the target does not use the fused half RoPE the head reproduces, `kv_layer` is not a
                sliding-window layer, or its sliding-window layers have fewer KV heads than the model stores (the
                frozen K/V would then carry repeated heads, unlike the drafter's cache).
        """
        if not cfg.rope_fused:
            raise ValueError("the head reproduces the target's fused (interleaved-pair) half RoPE; rope_fused is off")
        if not 0 <= kv_layer < cfg.num_layers or is_global_layer(cfg, kv_layer):
            raise ValueError(f"kv_layer {kv_layer} must be a sliding-window layer of the {cfg.num_layers}-layer target")
        kv_heads = cfg.local_kv_heads if cfg.local_kv_heads is not None else cfg.num_kv_heads
        if kv_heads != cfg.stored_kv_heads:
            raise ValueError(f"local layers have {kv_heads} KV heads but store {cfg.stored_kv_heads}")
        return HeadConfig(
            hidden=cfg.hidden_dim,
            heads=cfg.num_heads,
            kv_heads=kv_heads,
            head_dim=cfg.inferred_head_dim,
            mlp_dim=mlp_dim,
            window=cfg.sliding_window,
            rotary_dim=cfg.inferred_head_dim // 2,
            rope_theta=cfg.rope.theta,
            qk_mult=cfg.qk_mult,
            eps=cfg.layer_norm_eps,
            depths=depths,
            kv_layer=kv_layer,
            vocab=cfg.vocab_size,
            max_positions=cfg.max_seq_len,
        )


def is_global_layer(cfg: GrugModelConfig, layer: int) -> bool:
    """Whether target layer `layer` is full-causal (`model._long_layer_schedule`)."""
    return (layer + 1) % cfg.global_every == 0 or layer == cfg.num_layers - 1


class MtpHead(eqx.Module):
    e_norm: jax.Array  # [D]
    h_norm: jax.Array  # [D]
    w_in: jax.Array  # [2D, D]  rows: embedding half first, then hidden half
    a_norm: jax.Array  # [D]
    w_q: jax.Array  # [D, H*hd]
    q_gain: jax.Array  # [H]
    w_gate: jax.Array  # [D, H]   head-wise output gate 2*sigmoid(a W_gate), zero-init
    w_o: jax.Array  # [H*hd, D]
    m_norm: jax.Array  # [D]
    w_g: jax.Array  # [D, F]
    w_u: jax.Array  # [D, F]
    w_d: jax.Array  # [F, D]

    @staticmethod
    def init(cfg: HeadConfig, key: jax.Array) -> "MtpHead":
        D, H, hd, F = cfg.hidden, cfg.heads, cfg.head_dim, cfg.mlp_dim
        ks = jax.random.split(key, 6)

        def normal(k, shape, std):
            return jax.random.normal(k, shape, F32) * std

        return MtpHead(
            e_norm=jnp.ones((D,), F32),
            h_norm=jnp.ones((D,), F32),
            w_in=normal(ks[0], (2 * D, D), 1 / math.sqrt(2 * D)),
            a_norm=jnp.ones((D,), F32),
            w_q=normal(ks[1], (D, H * hd), 1 / math.sqrt(D)),
            q_gain=jnp.full((H,), cfg.qk_mult, F32),
            w_gate=jnp.zeros((D, H), F32),
            w_o=normal(ks[2], (H * hd, D), 0.25 / math.sqrt(H * hd)),
            m_norm=jnp.ones((D,), F32),
            w_g=normal(ks[3], (D, F), 1 / math.sqrt(D)),
            w_u=normal(ks[4], (D, F), 1 / math.sqrt(D)),
            w_d=normal(ks[5], (F, D), 0.25 / math.sqrt(F)),
        )


class TargetOutput(eqx.Module):
    """The frozen target's output layers the head reuses, replicated: the final RMSNorm weight [D] and eps, the final
    GatedNorm (gated_down [D, r], gated_up [r, D]) and the LM head [D, V]."""

    final_norm_weight: jax.Array
    gated_down: jax.Array
    gated_up: jax.Array
    lm_head: jax.Array
    eps: float = eqx.field(static=True)

    def __call__(self, x: jax.Array) -> jax.Array:
        """final_gated_norm(final_norm(x)) as the Hero computes it: RMSNorm in f32 with its weight, then
        x * sigmoid(silu(x W_down) W_up). Written out rather than calling the model's modules so the backward
        rounds exactly as the trainer that produced the measured heads."""
        xf = x.astype(F32)
        rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        y = (xf * rms * self.final_norm_weight.astype(F32)).astype(BF16)
        g = jax.nn.silu(jnp.einsum("...d,dr->...r", y, self.gated_down.astype(y.dtype)))
        g = jax.nn.sigmoid(jnp.einsum("...r,rd->...d", g, self.gated_up.astype(y.dtype)))
        return y * g.astype(y.dtype)


def _replicate(x: jax.Array) -> jax.Array:
    return reshard(x, P(*(None,) * x.ndim))


def target_output(model: Transformer) -> TargetOutput:
    return TargetOutput(
        final_norm_weight=_replicate(model.final_norm.weight),
        gated_down=_replicate(model.final_gated_norm.w_down),
        gated_up=_replicate(model.final_gated_norm.w_up),
        lm_head=_replicate(model.output_proj).astype(BF16),
        eps=model.final_norm.eps,
    )


def _rms(x, w, eps):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (y * w.astype(F32)).astype(BF16) if w is not None else y.astype(BF16)


def _mm(x, w, eq="...d,de->...e"):
    return jnp.einsum(eq, x.astype(BF16), w.astype(BF16), preferred_element_type=F32)


def rope_at_positions(x: jax.Array, positions: jax.Array, rotary_dim: int, theta: float) -> jax.Array:
    """The target's fused half RoPE (`model._apply_rotary_embedding_fused`: adjacent pairs (i, i+1) of the first
    `rotary_dim` dims) at explicit `positions` [L], shared by the rows of a window. x: [B, L, H, hd]."""
    hd = x.shape[-1]
    half = rotary_dim // 2
    inv = 1.0 / (theta ** (jnp.arange(0, half, dtype=F32) / half))
    ang = positions.astype(F32)[:, None] * inv
    first = jnp.repeat(jnp.cos(ang), 2, axis=-1)
    sin = jnp.sin(ang)
    second = jnp.stack([-sin, sin], axis=-1).reshape(*ang.shape[:-1], rotary_dim)
    if rotary_dim < hd:
        first = jnp.concatenate([first, jnp.ones((*first.shape[:-1], hd - rotary_dim), F32)], -1)
        second = jnp.concatenate([second, jnp.zeros((*second.shape[:-1], hd - rotary_dim), F32)], -1)
    flipped = jnp.flip(x.reshape(*x.shape[:-1], hd // 2, 2), axis=-1).reshape(x.shape)
    return (first[None, :, None, :] * x + second[None, :, None, :] * flipped).astype(x.dtype)


def _query(p: MtpHead, cfg: HeadConfig, a, positions):
    B, L, _ = a.shape
    q = _mm(a, p.w_q).astype(BF16).reshape(B, L, cfg.heads, cfg.head_dim)
    q = _rms(q, None, QK_NORM_EPS)
    return rope_at_positions(q, positions, cfg.rotary_dim, cfg.rope_theta)


def _block_input(p: MtpHead, cfg: HeadConfig, h, e):
    x = jnp.concatenate([_rms(e, p.e_norm, cfg.eps), _rms(h, p.h_norm, cfg.eps)], axis=-1)
    return _mm(x, p.w_in).astype(BF16)


def head_block(
    p: MtpHead,
    target: TargetOutput,
    cfg: HeadConfig,
    h: jax.Array,
    e: jax.Array,
    positions: jax.Array,
    k_l: jax.Array,
    v_l: jax.Array,
    mask: AttentionMask,
    implementation: str,
    valid: jax.Array,
) -> jax.Array:
    """One draft depth on a window.

    h, e [B, L, D] (bf16), positions [L], k_l/v_l [B, L, Hk, hd], valid [B, L] (segment >= 0) -> y [B, L, D].
    Padding rows (all keys masked) get a zero attention output, so no kernel's output there reaches the loss or
    the gradients.
    """
    B, L, _ = h.shape
    u = _block_input(p, cfg, h, e)
    a = _rms(u, p.a_norm, cfg.eps)
    q = _query(p, cfg, a, positions)
    q = (q.astype(F32) * p.q_gain.astype(F32)[None, None, :, None]).astype(BF16)
    o = attention(q, k_l, v_l, mask, implementation=implementation)  # softmax scale 1/sqrt(hd)
    o = jnp.where(valid[:, :, None, None], o, jnp.zeros((), o.dtype))
    gate = 2 * jax.nn.sigmoid(_mm(a, p.w_gate))  # [B, L, H]
    o = (o.astype(F32) * gate[..., None]).astype(BF16).reshape(B, L, cfg.heads * cfg.head_dim)
    u = (u.astype(F32) + _mm(o, p.w_o)).astype(BF16)
    m = _rms(u, p.m_norm, cfg.eps)
    act = (jax.nn.silu(_mm(m, p.w_g)) * _mm(m, p.w_u)).astype(BF16)
    u = (u.astype(F32) + _mm(act, p.w_d)).astype(BF16)
    return target(u)


def query_absmax(p: MtpHead, cfg: HeadConfig, h, e, positions, valid) -> jax.Array:
    """max |q| over valid rows at depth 1, after per-head RMS, RoPE and gain: what the attention kernel receives.
    Sets the drafter's FP8 query scale."""
    a = _rms(_block_input(p, cfg, h, e), p.a_norm, cfg.eps)
    q = _query(p, cfg, a, positions).astype(F32) * p.q_gain.astype(F32)[None, None, :, None]
    return jnp.max(jnp.where(valid[:, :, None, None], jnp.abs(q), 0.0))


def _chunk_stats(yq, yt, w, lm_head, temps=(), lookup=None, lookup_hit=None):
    """Per-position stats of one chunk: yq/yt [B, c, D] (head / target normed hidden), w [B, c].
    Returns (weighted KL sum, {metric: per-position values [B, c]})."""
    zq = jnp.einsum("bcd,dv->bcv", yq.astype(BF16), lm_head, preferred_element_type=F32)
    zt = jax.lax.stop_gradient(jnp.einsum("bcd,dv->bcv", yt.astype(BF16), lm_head, preferred_element_type=F32))
    lq = jax.nn.log_softmax(zq, axis=-1)
    lt = jax.nn.log_softmax(zt, axis=-1)
    pt = jnp.exp(lt)
    kl = jnp.sum(pt * (lt - lq), axis=-1)
    loss = jnp.sum(jnp.where(w > 0, kl * w, 0.0))
    sg = jax.lax.stop_gradient
    lq_, zq_ = sg(lq), sg(zq)
    aq = jnp.argmax(zq_, axis=-1)
    at = jnp.argmax(zt, axis=-1)
    met = {
        "kl": sg(kl),
        "top1": (aq == at).astype(F32),  # head argmax == target argmax
        "greedy": jnp.take_along_axis(pt, aq[..., None], -1)[..., 0],  # P_target(sample == head argmax)
        "accept": jnp.sum(jnp.minimum(pt, jnp.exp(lq_)), axis=-1),  # sum_x min(p, q): a sampled draft at T = 1
    }
    if lookup is not None:  # prompt lookup's draft token at this depth: P_target(that token)
        # Without a match the draft is padding (the last token). vLLM's `ngram_gpu` proposes and verifies that padding
        # too, so it counts here; `lkhit` only selects the hybrid.
        met["lookup"] = jnp.take_along_axis(pt, lookup[..., None].astype(jnp.int32), -1)[..., 0]
        met["lkhit"] = lookup_hit.astype(F32)
    for T in temps:
        lt_t = jax.nn.log_softmax(zt / T, axis=-1)
        lq_t = jax.nn.log_softmax(zq_ / T, axis=-1)
        met[f"accept_t{T}"] = jnp.sum(jnp.exp(jnp.minimum(lt_t, lq_t)), axis=-1)
    return loss, met


def kl_and_stats(yq, yt, w, lm_head, chunk: int, temps=(), with_metrics: bool = True, lookup=None, lookup_hit=None):
    """`_chunk_stats` chunked over the sequence axis, each chunk rematerialized in the backward, so no [C, V]
    logits are held. yq/yt [B, C, D], w [B, C]."""
    B, C, _ = yq.shape
    n = C // chunk
    if n * chunk != C:
        raise ValueError(f"loss chunk {chunk} does not divide {C} positions")

    def split(x):
        return jnp.moveaxis(x.reshape(B, n, chunk, *x.shape[2:]), 1, 0)

    @jax.checkpoint
    def body(carry, xs):
        yq_c, yt_c, w_c = xs[:3]
        lk = (xs[3], xs[4]) if len(xs) > 3 else (None, None)
        loss, met = _chunk_stats(yq_c, yt_c, w_c, lm_head, temps, *lk)
        return carry + loss, (met if with_metrics else None)

    xs = (split(yq), split(yt), split(w))
    if lookup is not None:
        xs = (*xs, split(lookup), split(lookup_hit))
    loss, mets = jax.lax.scan(body, jnp.zeros((), F32), xs)
    if with_metrics:
        mets = jax.tree.map(lambda m: jnp.moveaxis(m, 0, 1).reshape(B, C), mets)
    return loss, mets


@dataclass(frozen=True)
class WindowSpec:
    """A training or eval window: `body` positions (the loss region) after `halo` positions of attention context
    (at least the attention window minus one). Its arrays carry `depths` extra positions at the end for the shifted
    inputs and targets."""

    body: int
    halo: int
    depths: int
    loss_chunk: int

    @property
    def length(self) -> int:
        return self.halo + self.body


class Window(eqx.Module):
    """One window of the frozen target's activations. Lw = WindowSpec.length, K = WindowSpec.depths.

    hidden and embed [B, Lw + K, D] are the target's final normed hidden and raw token embeddings; segment and
    label_weight [B, Lw + K] the segment ids (-1 = padding) and each position's label loss weight; k and v
    [B, Lw, Hk, hd] layer L's cache values; positions [Lw] the positions the target rotated K at. lookup [B, body, K]
    and lookup_hit [B, body] are prompt lookup's drafts for the loss rows (eval only).
    """

    hidden: jax.Array
    embed: jax.Array
    segment: jax.Array
    label_weight: jax.Array
    k: jax.Array
    v: jax.Array
    positions: jax.Array
    lookup: jax.Array | None = None
    lookup_hit: jax.Array | None = None


class DepthResult(NamedTuple):
    weight_sum: jax.Array
    kl: jax.Array
    metrics: dict | None
    weights: jax.Array


def window_forward(
    params: MtpHead,
    target: TargetOutput,
    cfg: HeadConfig,
    ws: WindowSpec,
    win: Window,
    implementation: str,
    depth_weights,
    temps=(),
    with_metrics=True,
    remat=True,
) -> tuple[jax.Array, dict[int, DepthResult]]:
    """The depth-weighted KL sum on one window's loss rows [halo, halo + body) and each depth's result."""
    Lw, Hb, C, K = ws.length, ws.halo, ws.body, ws.depths
    seg = win.segment
    seg_q = seg[:, :Lw]
    mask = AttentionMask(is_causal=True, sliding_window=cfg.window, segment_ids=(seg_q, seg_q))
    if implementation.startswith("gpu_fa4"):
        lb, fa4_valid = fa4_cute_segment_bounds(mask, batch_size=seg_q.shape[0], seq_len=Lw, sliding_window=cfg.window)
        mask = mask.with_fa4_bounds(lb, fa4_valid)
    blk = jax.checkpoint(head_block, static_argnums=(2, 9)) if remat else head_block
    valid = seg_q >= 0
    h = win.hidden[:, :Lw]
    total = jnp.zeros((), F32)
    out = {}
    base_seg = seg[:, Hb : Hb + C]
    for k in range(1, K + 1):
        e = win.embed[:, k : k + Lw]
        y = blk(params, target, cfg, h, e, win.positions, win.k, win.v, mask, implementation, valid)
        tgt_seg = seg[:, Hb + k : Hb + k + C]
        same_doc = (base_seg == tgt_seg) & (base_seg >= 0)
        w = win.label_weight[:, Hb + k : Hb + k + C].astype(F32) * same_doc.astype(F32)
        lookup = (win.lookup[:, :, k - 1], win.lookup_hit) if win.lookup is not None else (None, None)
        loss_k, met = kl_and_stats(
            y[:, Hb:], win.hidden[:, Hb + k : Hb + k + C], w, target.lm_head, ws.loss_chunk, temps, with_metrics, *lookup
        )
        total = total + depth_weights[k - 1] * loss_k
        out[k] = DepthResult(jnp.sum(w), loss_k, met, w)
        h = y
    return total, out


def summarize(out: dict[int, DepthResult]) -> dict[str, jax.Array]:
    """Device-side sums from `window_forward`'s per-depth results.

    Per depth: the weight, KL and metric sums. Per chain: the expected tokens per verification step of a K-draft
    chain started at each position, 1 + sum_k prod_{j<=k} a_j, for each per-position acceptance a (top1: greedy
    target; greedy: head argmax under a sampling target; accept*: sampled drafts; lookup: prompt lookup's drafts),
    on positions where all K depths are valid. With lookup drafts, also the hybrid that uses lookup where it found
    a match and the head elsewhere, and the per-position better of the two.
    """
    res, prods, toks, valid, hit = {}, {}, {}, None, None
    for k in sorted(out):
        _, loss_k, met, w = out[k]
        res[f"d{k}/n"] = jnp.sum(w)
        res[f"d{k}/kl"] = loss_k
        valid = (w > 0) if valid is None else (valid & (w > 0))
        for name, m in met.items():
            if name == "kl":
                continue
            res[f"d{k}/{name}"] = jnp.sum(m * w)
            if name == "lkhit":
                hit = m > 0
                continue
            prods[name] = m if k == 1 else prods[name] * m
            toks[name] = 1.0 + prods[name] if k == 1 else toks[name] + prods[name]
    cw = valid.astype(F32)
    res["chain/n"] = jnp.sum(cw)
    if hit is not None:
        toks["hyb_greedy"] = jnp.where(hit, toks["lookup"], toks["greedy"])
        toks["hyb_accept"] = jnp.where(hit, toks["lookup"], toks["accept"])
        toks["oracle_greedy"] = jnp.maximum(toks["lookup"], toks["greedy"])
        res["chain/lkhit_frac"] = jnp.sum(hit.astype(F32) * cw)
    for name, t in toks.items():
        res[f"chain/{name}"] = jnp.sum(t * cw)
    return res


def finalize(sums: dict[str, float]) -> dict[str, float]:
    """Ratios from accumulated host sums. Keys ending in "max" are maxima and pass through."""
    out = {}
    for key, v in sums.items():
        if key.endswith("/n"):
            continue
        if key.endswith("max"):
            out[key] = v
            continue
        denominator = sums["chain/n"] if key.startswith("chain/") else sums[f"{key.split('/')[0]}/n"]
        out[key] = v / max(denominator, 1.0)
    out["n_d1"] = sums.get("d1/n", 0.0)
    out["n_chain"] = sums.get("chain/n", 0.0)
    return out


def save_head(path: str | Path, params: MtpHead, cfg: HeadConfig, extra: dict | None = None) -> None:
    """Each leaf as f32 <name>.npy, plus config.json; `export` converts these to the drafter's format."""
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    for f in dataclasses.fields(MtpHead):
        np.save(d / f"{f.name}.npy", np.asarray(jax.device_get(getattr(params, f.name)), np.float32))
    (d / HEAD_CONFIG_FILE).write_text(json.dumps({"head": dataclasses.asdict(cfg), **(extra or {})}, indent=1))


def load_head(path: str | Path) -> tuple[MtpHead, HeadConfig, dict]:
    d = Path(path)
    meta = json.loads((d / HEAD_CONFIG_FILE).read_text())
    leaves = {f.name: jnp.asarray(np.load(d / f"{f.name}.npy")) for f in dataclasses.fields(MtpHead)}
    return MtpHead(**leaves), HeadConfig(**meta["head"]), meta
