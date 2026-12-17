# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The frozen target's forward for MTP training.

`target_pass` is the Hero `Transformer.__call__` (inference, no remat) that also keeps one layer's block input;
`layer_kv` turns that input into the K/V the layer's KV cache holds. `make_target_forward` returns, per row,

    hidden [B, W + S + E, D]      final normed hidden (final_gated_norm(final_norm(.)), what vLLM hands a drafter)
    embed  [B, W + S + E, D]      raw token embeddings (the drafter's embed_tokens lookup)
    k, v   [B, W + S + E, Hk, hd] layer `kv_layer`'s attention K/V as its KV cache holds them: K after the ShortConv,
                                  the logical-head alignment, per-head RMS and half RoPE (none on global layers);
                                  V after the alignment

padded with W zero rows in front and E at the end, so the head's windows are uniform static slices (the padding
carries segment id -1 and is masked). Nothing is stored beyond the batch: the head trains on these on device.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import (
    AttentionMask,
    align_kv_heads,
    fa4_cute_segment_bounds,
    token_validity_from_attention_mask,
)
from levanter.utils.activation import ActivationFunctionEnum

from experiments.grug.moe_hero_ep import model as hm
from experiments.grug.moe_hero_ep.mtp.head import is_global_layer

# `target_pass`, `block_forward` and `layer_kv` mirror `Transformer.__call__`, `Block.__call__` and
# `CausalSelfAttention.__call__` step by step, so they
# go through the model's private helpers (`_embedding_gather`, `_batch_reshard`, `_seq_axis`, `_global_query_scale`,
# `_long_layer_schedule`, `_apply_rotary_embedding_fused`, `_BATCH_AXES`); the model has no public equivalents.
# `test_mtp.py` pins both against `Transformer.__call__` and the layer's own attention inputs, so drift in the model
# fails there.
BATCH_AXES = hm._BATCH_AXES


class TargetActivations(eqx.Module):
    hidden: jax.Array
    embed: jax.Array
    k: jax.Array
    v: jax.Array


def layer_slice(tree, layer: int):
    """Layer `layer` of stacked [L, ...] leaves, replicated (dense attention weights only, which are small)."""
    return jax.tree.map(lambda a: reshard(a[layer], P(*(None,) * (a.ndim - 1))), tree)


def layer_kv(model: hm.Transformer, x: jax.Array, segment_ids: jax.Array, layer: int) -> tuple[jax.Array, jax.Array]:
    """K/V of layer `layer` from its block input x [B, S, D], as the Hero's `CausalSelfAttention` computes them."""
    cfg = model.config
    blocks = model.stacked_blocks.stacked
    is_global = is_global_layer(cfg, layer)
    rms_attn = layer_slice(blocks.rms_attn, layer)
    gated_norm = layer_slice(blocks.attn_gated_norm, layer)
    w_k = layer_slice(blocks.attn.w_k, layer)
    w_v = layer_slice(blocks.attn.w_v, layer)
    attn_in = gated_norm(rms_attn(x))
    k = jnp.einsum("bsh,hd->bsd", attn_in, w_k)
    v = jnp.einsum("bsh,hd->bsd", attn_in, w_v)
    if blocks.attn.sconv_k is not None:
        k = layer_slice(blocks.attn.sconv_k, layer)(k, segment_ids)
    hd = cfg.inferred_head_dim
    B, S = x.shape[:2]
    kv_spec = P(BATCH_AXES, None, None, None)
    k = reshard(k.reshape(B, S, -1, hd), kv_spec)
    v = reshard(v.reshape(B, S, -1, hd), kv_spec)
    if cfg.local_kv_heads is not None and cfg.global_kv_heads is not None:
        n = cfg.global_kv_heads if is_global else cfg.local_kv_heads
        if n != cfg.stored_kv_heads:
            k = align_kv_heads(k[:, :, :n, :], num_q_heads=cfg.stored_kv_heads)
            v = align_kv_heads(v[:, :, :n, :], num_q_heads=cfg.stored_kv_heads)
    k = hm.rms_norm(k)
    if not is_global:
        _, k = hm._apply_rotary_embedding_fused(
            jnp.zeros_like(k[:, :, :1]),
            k,
            seq_len=S,
            head_dim=hd,
            rotary_dim=hd // 2,
            rope=cfg.rope,
            disable_rope=False,
        )
    return k, v


def block_forward(
    layer: hm.Block, x: jax.Array, mask: AttentionMask, use_long: jax.Array, global_query_scale, moe_token_chunks: int
) -> tuple[jax.Array, jax.Array]:
    """`Block.__call__` with the routed MoE run over `moe_token_chunks` sequence chunks of each row, one at a time.

    The routed MoE's dispatch buffers scale with the tokens of one call: dropless (capacity factor 8) at EP8 and
    131,072 tokens per GPU, one call's ragged all-to-all needs a 30 GiB collective buffer. Routing is per token, so the
    chunks change no output. Returns the block output and its dropped MoE assignments.
    """
    if moe_token_chunks == 1:
        h, stats = layer(x, mask, use_long, use_long, global_query_scale)
        return h, stats["capacity_overflow"]
    seg = mask.segment_ids[0]
    attn_in = layer.attn_gated_norm(layer.rms_attn(x))
    attn_out = layer.attn(
        attn_in, mask, disable_rope=use_long, is_global=use_long, global_query_scale=global_query_scale
    )
    if layer.sconv_attn is not None:
        attn_out = layer.sconv_attn(attn_out, seg)
    x = x + attn_out
    mlp_in = layer.mlp_gated_norm(layer.rms_mlp(x))
    B, S, D = mlp_in.shape
    token_valid = token_validity_from_attention_mask(mask, batch_size=B, sequence_length=S)

    def chunks(a):
        return jnp.moveaxis(a.reshape(B, moe_token_chunks, S // moe_token_chunks, *a.shape[2:]), 1, 0)

    def routed(_, xs):
        out, stats = layer.mlp(*xs)
        return None, (out, stats["capacity_overflow"])

    _, (mlp_out, overflow) = jax.lax.scan(routed, None, (chunks(mlp_in), chunks(token_valid)))
    mlp_out = jnp.moveaxis(mlp_out, 0, 1).reshape(B, S, D)
    if layer.shared is not None:
        for shared_expert in layer.shared:
            mlp_out = mlp_out + shared_expert(mlp_in, activation=ActivationFunctionEnum.silu)
    if layer.sconv_mlp is not None:
        mlp_out = layer.sconv_mlp(mlp_out, seg)
    return x + mlp_out, jnp.sum(overflow, axis=0)


def target_pass(
    model: hm.Transformer, tokens: jax.Array, segment_ids: jax.Array, kv_layer: int, moe_token_chunks: int = 1
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """`Transformer.__call__` on packed rows, keeping layer `kv_layer`'s block input; `block_forward` runs the layers.

    Returns (final normed hidden, raw token embeddings, layer `kv_layer`'s block input, the segment ids as the layers
    see them, dropped MoE assignments summed over layers).
    """
    cfg = model.config
    embed = hm._embedding_gather(model.token_embed, tokens)
    hidden = model.embed_gated_norm(model.embed_norm(embed))
    q_seg = hm._batch_reshard(segment_ids)
    seg_pair = (q_seg, q_seg)
    short_mask = AttentionMask(is_causal=True, sliding_window=cfg.sliding_window, segment_ids=seg_pair)
    long_mask = AttentionMask(is_causal=True, sliding_window=None, segment_ids=seg_pair)
    B, S = hidden.shape[0], hidden.shape[1]
    if S % moe_token_chunks:
        raise ValueError(f"moe_token_chunks {moe_token_chunks} must divide the row length {S}")
    long_lb, valid = fa4_cute_segment_bounds(long_mask, batch_size=B, seq_len=S, sliding_window=None)
    short_lb, _ = fa4_cute_segment_bounds(short_mask, batch_size=B, seq_len=S, sliding_window=cfg.sliding_window)
    bounds_spec = P(BATCH_AXES, hm._seq_axis(get_abstract_mesh()))
    long_lb, short_lb, valid = reshard(long_lb, bounds_spec), reshard(short_lb, bounds_spec), reshard(valid, bounds_spec)
    global_query_scale = hm._global_query_scale(cfg, long_lb, valid)
    schedule = hm._long_layer_schedule(cfg.num_layers, cfg.global_every)

    def body(carry, xs):
        h, saved = carry
        layer, use_long, idx = xs
        saved = jnp.where(idx == kv_layer, h, saved)
        use_long = jnp.asarray(use_long, dtype=jnp.bool_)
        lower_bounds = jnp.where(use_long, long_lb, short_lb)
        layer_mask = long_mask.with_fa4_bounds(lower_bounds, valid)
        h, overflow = block_forward(layer, h, layer_mask, use_long, global_query_scale, moe_token_chunks)
        return (h, saved), overflow

    (hidden, saved), overflow = jax.lax.scan(
        body,
        (hidden, jnp.zeros_like(hidden)),
        xs=(model.stacked_blocks.stacked, schedule, jnp.arange(cfg.num_layers)),
    )
    hidden = model.final_gated_norm(model.final_norm(hidden))
    return hidden, embed, saved, q_seg, jnp.sum(overflow.astype(jnp.float32))


def make_target_forward(
    kv_layer: int, pad_front: int, pad_back: int, moe_token_chunks: int = 1
) -> Callable[[hm.Transformer, jax.Array, jax.Array], tuple[TargetActivations, jax.Array]]:
    """The jitted frozen forward: (model, tokens [B, S], segment ids [B, S]) -> (padded activations, drops)."""

    @eqx.filter_jit
    def forward(model, tokens, segment_ids):
        hidden, embed, saved, q_seg, overflow = target_pass(model, tokens, segment_ids, kv_layer, moe_token_chunks)
        k, v = layer_kv(model, saved, q_seg, kv_layer)

        def pad(x):
            return jnp.pad(x, ((0, 0), (pad_front, pad_back)) + ((0, 0),) * (x.ndim - 2))

        out = TargetActivations(
            hidden=pad(hidden), embed=pad(embed), k=pad(k.astype(jnp.bfloat16)), v=pad(v.astype(jnp.bfloat16))
        )
        return out, overflow

    return forward
