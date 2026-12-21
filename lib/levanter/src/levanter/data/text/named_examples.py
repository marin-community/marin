# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Conversions between raw LM examples and Haliax model inputs."""

from typing import Sequence

import haliax as hax
import jax
import jax.numpy as jnp
from haliax import Axis, AxisSelector, NamedArray

from levanter.data.text.examples import LOSS_IGNORE_LABEL, GrugLmExample, LabeledLmExample
from levanter.grug.attention import AttentionMask as GrugAttentionMask
from levanter.layers.attention import AttentionMask
from levanter.models.lm_model import LmExample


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


def _resolve_token_axes(
    tokens: jax.Array,
    Pos: Axis,
    batch_axis: AxisSelector | None,
    *,
    kind: str,
) -> tuple[tuple[Axis, ...], AxisSelector | None]:
    """Resolve axes for a rank-1 ``(Pos,)`` or rank-2 ``(Batch, Pos)`` example array.

    ``kind`` names the example type (e.g. ``"GrugLmExample"``) so validation errors point at
    the caller's data. Returns the token axes and the resolved batch axis (``None`` when rank-1).
    """
    if tokens.ndim == 1:
        if tokens.shape[0] != Pos.size:
            raise ValueError(f"{kind} token length ({tokens.shape[0]}) must match Pos axis size ({Pos.size})")
        return (Pos,), None
    if tokens.ndim == 2:
        Batch = _resolve_batch_axis(batch_axis, tokens.shape[0])
        if tokens.shape[1] != Pos.size:
            raise ValueError(f"{kind} position length ({tokens.shape[1]}) must match Pos axis size ({Pos.size})")
        return (Batch, Pos), Batch
    raise ValueError(f"{kind} tokens must be rank-1 or rank-2, got rank={tokens.ndim}")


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


def grug_lm_example_from_named(example: LmExample) -> GrugLmExample:
    if isinstance(example.attn_mask, NamedArray):
        raise NotImplementedError("NamedArray attention masks are not supported for Grug conversion.")

    return GrugLmExample(
        tokens=example.tokens.array,
        loss_weight=example.loss_weight.array,
        attn_mask=grug_attention_mask_from_named(example.attn_mask),
    )


def named_lm_example_from_labeled(
    example: LabeledLmExample,
    Pos: Axis,
    batch_axis: AxisSelector | None = None,
    *,
    scored_labels: Sequence[int] | None = None,
) -> tuple[LmExample, NamedArray]:
    if example.tokens.shape != example.loss_labels.shape:
        raise ValueError(
            f"LabeledLmExample token shape {example.tokens.shape} must match loss_labels shape "
            f"{example.loss_labels.shape}."
        )

    token_axes, resolved_batch_axis = _resolve_token_axes(example.tokens, Pos, batch_axis, kind="LabeledLmExample")

    labels = hax.named(example.loss_labels.astype(jnp.int32), token_axes)
    if scored_labels is None:
        loss_weight_array = example.loss_labels != LOSS_IGNORE_LABEL
    else:
        label_ids = jnp.asarray(tuple(scored_labels), dtype=example.loss_labels.dtype)
        if label_ids.size == 0:
            raise ValueError("scored_labels must contain at least one label id")
        loss_weight_array = jnp.isin(example.loss_labels, label_ids)

    lm_example = LmExample(
        tokens=hax.named(example.tokens, token_axes),
        loss_weight=hax.named(loss_weight_array.astype(jnp.float32), token_axes),
        attn_mask=named_attention_mask_from_grug(example.attn_mask, Pos, batch_axis=resolved_batch_axis),
    )
    return lm_example, labels


def named_lm_example_from_grug(
    example: GrugLmExample,
    Pos: Axis,
    batch_axis: AxisSelector | None = None,
) -> LmExample:
    if example.tokens.shape != example.loss_weight.shape:
        raise ValueError(
            f"GrugLmExample token shape {example.tokens.shape} must match loss_weight shape {example.loss_weight.shape}."
        )

    token_axes, resolved_batch_axis = _resolve_token_axes(example.tokens, Pos, batch_axis, kind="GrugLmExample")

    return LmExample(
        tokens=hax.named(example.tokens, token_axes),
        loss_weight=hax.named(example.loss_weight, token_axes),
        attn_mask=named_attention_mask_from_grug(example.attn_mask, Pos, batch_axis=resolved_batch_axis),
    )
