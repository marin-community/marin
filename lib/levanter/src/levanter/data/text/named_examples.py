# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Conversions between raw LM examples and Haliax model inputs."""


import dataclasses
from typing import TypeGuard

import haliax as hax
import jax
import jax.numpy as jnp
from haliax import Axis, AxisSelector, NamedArray

from haliax.partitioning import ResourceMapping

from levanter.data.text.examples import LabeledLmExample, LmExample
from levanter.grug.attention import AttentionMask as GrugAttentionMask
from levanter.layers.attention import AttentionMask


def is_lm_example(value: object) -> TypeGuard[LmExample | LabeledLmExample]:
    return isinstance(value, (LmExample, LabeledLmExample))


def lm_batch_pspecs(
    example: LmExample | LabeledLmExample,
    Batch: Axis,
    axis_resources: ResourceMapping | None,
    *,
    Pos: Axis | None = None,
):
    """Place token fields on position and the key segments on key_position."""
    if Pos is None:
        Pos = Axis("position", example.tokens.shape[-1])
    token_spec = hax.partitioning.pspec_for_axis((Batch, Pos), axis_resources)
    batch_spec = hax.partitioning.pspec_for_axis(Batch, axis_resources)
    specs = jax.tree.map(lambda array: token_spec if array.ndim else batch_spec, example)
    if example.attn_mask.segment_ids is None:
        return specs
    key_spec = hax.partitioning.pspec_for_axis((Batch, Pos.alias("key_position")), axis_resources)
    mask = dataclasses.replace(specs.attn_mask, segment_ids=(token_spec, key_spec))
    return dataclasses.replace(specs, attn_mask=mask)


def grug_attention_mask_from_named(mask: AttentionMask) -> GrugAttentionMask:
    if mask.explicit_mask is not None:
        raise NotImplementedError("Explicit attention masks are not supported by GrugAttentionMask.")

    if mask.causal_offset is not None:
        offset = jnp.asarray(mask.causal_offset.array)
        if offset.ndim != 0 or int(offset) != 0:
            raise NotImplementedError("Non-zero causal offsets are not supported by GrugAttentionMask.")

    segment_ids: tuple[jax.Array, jax.Array] | None = None
    if mask.segment_ids is not None:
        q_seg, kv_seg = mask.segment_ids
        segment_ids = (q_seg.array, kv_seg.array)

    return GrugAttentionMask(
        is_causal=mask.is_causal,
        segment_ids=segment_ids,
        sliding_window=mask.sliding_window,
    )


def _resolve_batch_axis(batch_axis: AxisSelector | None, batch_size: int) -> Axis:
    if batch_axis is None:
        return Axis("batch", batch_size)
    if isinstance(batch_axis, Axis):
        if batch_axis.size != batch_size:
            raise ValueError(f"Batch axis size ({batch_axis.size}) must match batched array size ({batch_size}).")
        return batch_axis
    if isinstance(batch_axis, str):
        return Axis(batch_axis, batch_size)
    raise TypeError(f"Unsupported batch axis selector: {batch_axis!r}")


def named_attention_mask_from_grug(
    mask: GrugAttentionMask,
    Pos: Axis,
    batch_axis: AxisSelector | None = None,
) -> AttentionMask:
    KeyPos = Pos.alias("key_position")

    segment_ids: tuple[NamedArray, NamedArray] | None = None
    if mask.segment_ids is not None:
        q_seg, kv_seg = mask.segment_ids

        if q_seg.ndim == 1 and kv_seg.ndim == 1:
            segment_ids = (
                hax.named(q_seg, Pos),
                hax.named(kv_seg, KeyPos),
            )
        elif q_seg.ndim == 2 and kv_seg.ndim == 2:
            Batch = _resolve_batch_axis(batch_axis, q_seg.shape[0])
            if q_seg.shape != (Batch.size, Pos.size):
                raise ValueError(
                    f"Query segment_ids shape {q_seg.shape} must match {(Batch.size, Pos.size)} for axes (Batch, Pos)."
                )
            if kv_seg.shape != (Batch.size, KeyPos.size):
                raise ValueError(
                    f"KV segment_ids shape {kv_seg.shape} must match {(Batch.size, KeyPos.size)} for axes (Batch, KeyPos)."
                )
            segment_ids = (
                hax.named(q_seg, (Batch, Pos)),
                hax.named(kv_seg, (Batch, KeyPos)),
            )
        else:
            raise ValueError(
                f"segment_ids must be both rank-1 or both rank-2, got ranks {q_seg.ndim} and {kv_seg.ndim}"
            )

    return AttentionMask(
        is_causal=mask.is_causal,
        segment_ids=segment_ids,
        sliding_window=mask.sliding_window,
    )


def named_lm_inputs(
    example: LmExample, Pos: Axis, batch_axis: AxisSelector = "batch"
) -> tuple[NamedArray, AttentionMask]:
    """Attach the model's logical axes to an unbatched or batched LM input."""
    tokens = example.tokens
    if tokens.ndim not in (1, 2) or tokens.shape != example.loss_weight.shape:
        raise ValueError(
            f"Expected matching [position] or [batch, position] arrays, got {tokens.shape} and {example.loss_weight.shape}"
        )
    Pos = Pos.resize(tokens.shape[-1])
    axes = (Pos,) if tokens.ndim == 1 else (_resolve_batch_axis(batch_axis, tokens.shape[0]), Pos)
    inputs = hax.named(tokens, axes), named_attention_mask_from_grug(example.attn_mask, Pos, batch_axis)
    return hax.auto_sharded(inputs)
