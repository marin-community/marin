# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The hero transformer with per-layer edits to its branch outputs and residual stream.

These classes cannot live in a launcher: a launcher runs as ``__main__``, so its classes are pickled by value, and an
Equinox module rebuilt that way registers no fields.
"""

import dataclasses
import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import token_validity_from_attention_mask
from levanter.utils.activation import ActivationFunctionEnum

from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID
from experiments.grug.moe_hero_ep.model import Block, Transformer

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)


class LayerEdits(eqx.Module):
    """Edits to one layer, or to all of them when stacked. ``none`` changes nothing.

    ``*_fill`` holds a vector for ordinary tokens and one for start-of-text tokens. The other vectors act on ordinary
    tokens only.
    """

    head_scale: jax.Array  # [H], on each attention head's output
    heads_fill: jax.Array  # [2, D], added after head_scale, before attention's short conv
    attn_scale: jax.Array
    routed_scale: jax.Array
    shared_scale: jax.Array
    attn_fill: jax.Array  # [2, D], added after attn_scale
    routed_fill: jax.Array  # [2, D], added after routed_scale, before the MLP's short conv
    shared_fill: jax.Array
    attn_read_offset: jax.Array  # [D], added to what attention reads but not to the stream
    attn_drop: jax.Array  # [D], unit direction removed from attention's output; zero removes nothing
    mlp_drop: jax.Array
    mlp_offset: jax.Array  # [D], added to the whole MLP output
    stream_scale: jax.Array  # [D], applied with stream_fill to every token's stream after the layer
    stream_fill: jax.Array

    @staticmethod
    def none(num_layers: int, hidden_dim: int, num_heads: int) -> "LayerEdits":
        """Host arrays stacked over layers, so an arm can edit them in place."""
        ones, vectors = np.ones(num_layers, np.float32), np.zeros((num_layers, hidden_dim), np.float32)
        fill = np.zeros((num_layers, 2, hidden_dim), np.float32)
        return LayerEdits(
            head_scale=np.ones((num_layers, num_heads), np.float32),
            heads_fill=fill.copy(),
            attn_scale=ones.copy(),
            routed_scale=ones.copy(),
            shared_scale=ones.copy(),
            attn_fill=fill.copy(),
            routed_fill=fill.copy(),
            shared_fill=fill.copy(),
            attn_read_offset=vectors.copy(),
            attn_drop=vectors.copy(),
            mlp_drop=vectors.copy(),
            mlp_offset=vectors.copy(),
            stream_scale=np.ones_like(vectors),
            stream_fill=vectors.copy(),
        )


def _filled(out: jax.Array, scale: jax.Array, fill: jax.Array, is_bos: jax.Array) -> jax.Array:
    fill = jnp.where(is_bos[..., None], fill[1], fill[0])
    return (out.astype(jnp.float32) * scale + fill).astype(out.dtype)


def _dropped(out: jax.Array, direction: jax.Array, is_bos: jax.Array) -> jax.Array:
    out32, direction = out.astype(jnp.float32), direction.astype(jnp.float32)
    along = jnp.where(is_bos, 0.0, jnp.einsum("bsd,d->bs", out32, direction))
    return (out32 - along[..., None] * direction).astype(out.dtype)


def edited_layer(
    block: Block, edits: LayerEdits, is_bos, x, mask, disable_rope, is_global, global_query_scale=None, replay=None
) -> tuple[jax.Array, dict, dict[str, jax.Array]]:
    """``Block.__call__`` with ``edits``: the new stream, the router stats, and the branch outputs before their edits."""
    segment_ids = mask.segment_ids[0] if mask.segment_ids is not None else None
    ordinary = jnp.where(is_bos, 0.0, 1.0)[..., None]

    attn_in = (x.astype(jnp.float32) + ordinary * edits.attn_read_offset).astype(x.dtype)
    # A head's output enters the stream through its own rows of w_o.
    rows_scale = jnp.repeat(edits.head_scale, block.attn.cfg.inferred_head_dim)[:, None]
    attn = dataclasses.replace(block.attn, w_o=block.attn.w_o * rows_scale.astype(block.attn.w_o.dtype))
    attn_out = attn(
        block.attn_gated_norm(block.rms_attn(attn_in)),
        mask,
        disable_rope=disable_rope,
        is_global=is_global,
        global_query_scale=global_query_scale,
    )
    attn_out = _filled(attn_out, jnp.float32(1.0), edits.heads_fill, is_bos)
    if block.sconv_attn is not None:
        attn_out = block.sconv_attn(attn_out, segment_ids)
    outputs = {"attn": attn_out}
    attn_out = _dropped(attn_out, edits.attn_drop, is_bos)
    x = x + _filled(attn_out, edits.attn_scale, edits.attn_fill, is_bos)

    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    token_valid = token_validity_from_attention_mask(mask, batch_size=x.shape[0], sequence_length=x.shape[1])
    routed_out, router_stats = block.mlp(mlp_in, token_valid, replay)
    assert block.shared is not None
    shared_outs = [expert(mlp_in, activation=ActivationFunctionEnum.silu) for expert in block.shared]
    outputs |= {"routed": routed_out, "shared": functools.reduce(jnp.add, shared_outs)}
    # The model adds the shared experts one at a time; keep its order, so that no edit gives its exact rounding.
    mlp_out = _filled(routed_out, edits.routed_scale, edits.routed_fill, is_bos)
    for i, shared_out in enumerate(shared_outs):
        fill = edits.shared_fill if i == 0 else jnp.zeros_like(edits.shared_fill)
        mlp_out = mlp_out + _filled(shared_out, edits.shared_scale, fill, is_bos)
    if block.sconv_mlp is not None:
        mlp_out = block.sconv_mlp(mlp_out, segment_ids)
    outputs["mlp"] = mlp_out
    mlp_out = _dropped(mlp_out, edits.mlp_drop, is_bos)
    x = x + (mlp_out.astype(jnp.float32) + ordinary * edits.mlp_offset).astype(x.dtype)
    outputs["stream"] = x
    x = (x.astype(jnp.float32) * edits.stream_scale + edits.stream_fill).astype(x.dtype)
    return x, router_stats, outputs


class EditedBlock(Block):
    edits: LayerEdits
    is_bos: jax.Array | None  # [B, S]; EditedTransformer sets it per batch

    def __call__(self, x, mask, disable_rope=False, is_global=False, global_query_scale=None, replay=None):
        x, router_stats, _ = edited_layer(
            self, self.edits, self.is_bos, x, mask, disable_rope, is_global, global_query_scale, replay
        )
        return x, router_stats


class EditedTransformer(Transformer):
    def __call__(self, token_ids, mask=None, *, replay_experts=None):
        is_bos = jax.sharding.reshard(token_ids == BOS_ID, _BATCH_SPEC)
        per_layer = jnp.broadcast_to(is_bos, (self.config.num_layers, *is_bos.shape))
        model = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.is_bos, self, per_layer, is_leaf=lambda leaf: leaf is None
        )
        return Transformer.__call__(model, token_ids, mask, replay_experts=replay_experts)


def _fields(module: eqx.Module) -> dict:
    return {field.name: getattr(module, field.name) for field in dataclasses.fields(module)}


def edited_model(params: Transformer, edits: LayerEdits, experts_per_token: int) -> EditedTransformer:
    stacked = params.stacked_blocks.stacked
    mlp_cfg = dataclasses.replace(stacked.mlp.cfg, num_experts_per_token=experts_per_token)
    stacked = dataclasses.replace(stacked, mlp=dataclasses.replace(stacked.mlp, cfg=mlp_cfg))
    block = EditedBlock(**_fields(stacked), edits=edits, is_bos=None)
    blocks = dataclasses.replace(params.stacked_blocks, stacked=block)
    return EditedTransformer(**{**_fields(params), "stacked_blocks": blocks})
