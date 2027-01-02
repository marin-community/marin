# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_dataclass

from levanter.grug.attention import AttentionMask as GrugAttentionMask


LOSS_IGNORE_LABEL = 0


@dataclass(frozen=True)
class LossLabelSpan:
    """An exclusive typed span used to evaluate per-span-type LM loss.

    The span is over next-token loss positions, not raw token positions:
    `[start, end)` labels losses for predicting `tokens[start + 1]` through
    `tokens[end]`. Spans are intentionally exclusive so each loss position has
    one semantic type before aggregate metrics roll those types up.
    """

    start: int
    end: int
    label: int


@dataclass(frozen=True)
class LossLabelSpec:
    """Names exclusive loss labels and defines metric rollups.

    `id_to_name` names the leaf span types stored in `LabeledLmExample.loss_labels`.
    `aggregates` maps metric names to one or more leaf label ids, so callers can
    report both specific span types and rollups such as assistant = assistant
    text plus assistant tool calls. If aggregates is omitted, each non-ignored
    label id gets its own metric.
    """

    id_to_name: Mapping[int, str]
    aggregates: Mapping[str, Sequence[int]] | None = None
    dont_score_label: int = LOSS_IGNORE_LABEL

    def __post_init__(self):
        for label_id, name in self.id_to_name.items():
            if not isinstance(label_id, int):
                raise TypeError(f"label id must be an int, got {label_id!r}")
            if not isinstance(name, str):
                raise TypeError(f"label name for id {label_id} must be a str, got {name!r}")
        if len(set(self.id_to_name.values())) != len(self.id_to_name):
            raise ValueError("label names must be unique")

        for name, label_ids in self._aggregate_mapping().items():
            if not isinstance(name, str):
                raise TypeError(f"aggregate name must be a str, got {name!r}")
            if not label_ids:
                raise ValueError(f"aggregate {name!r} must include at least one label id")
            if self.dont_score_label in label_ids:
                raise ValueError(f"aggregate {name!r} includes dont_score_label={self.dont_score_label}")
            for label_id in label_ids:
                if not isinstance(label_id, int):
                    raise TypeError(f"aggregate {name!r} label id must be an int, got {label_id!r}")
                if label_id not in self.id_to_name:
                    raise ValueError(f"aggregate {name!r} references unknown label id {label_id}")

    def _aggregate_mapping(self) -> Mapping[str, Sequence[int]]:
        if self.aggregates is not None:
            return self.aggregates
        return {
            label_name: (label_id,)
            for label_id, label_name in self.id_to_name.items()
            if label_id != self.dont_score_label
        }

    @property
    def aggregate_names(self) -> tuple[str, ...]:
        return tuple(self._aggregate_mapping().keys())

    @property
    def aggregate_label_ids(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(label_ids) for label_ids in self._aggregate_mapping().values())


def loss_labels_from_spans(
    seq_len: int,
    spans: Sequence[LossLabelSpan],
    *,
    default_label: int = LOSS_IGNORE_LABEL,
) -> jax.Array:
    labels = np.full(seq_len, default_label, dtype=np.int32)
    claimed = np.zeros(seq_len, dtype=bool)

    for span in spans:
        if span.start < 0 or span.end > seq_len or span.start >= span.end:
            raise ValueError(f"Invalid label span [{span.start}, {span.end}) for sequence length {seq_len}")
        if np.any(claimed[span.start : span.end]):
            raise ValueError(f"Label span [{span.start}, {span.end}) overlaps a previous span")

        labels[span.start : span.end] = span.label
        claimed[span.start : span.end] = True

    return jnp.asarray(labels)


@register_dataclass
@dataclass(frozen=True)
class LmExample:
    """Token IDs, next-token weights and attention metadata as JAX arrays.

    The final dimension is position. Weight i scores the prediction of token i + 1.
    """

    tokens: jax.Array
    loss_weight: jax.Array
    attn_mask: GrugAttentionMask = GrugAttentionMask.causal()

    def next_token_weights(self) -> jax.Array:
        """Zero the final weight without slicing a sharded position axis."""
        return jnp.where(self.causal_loss_mask(self.tokens.shape[-1]), self.loss_weight, 0)

    @staticmethod
    def causal(
        tokens: jax.Array,
        *,
        loss_weight: jax.Array | None = None,
        ignore_id: int | None = None,
        eos_id: int | None = None,
        segment_ids: jax.Array | None = None,
        sliding_window: int | None = None,
        block_cross_document_attention: bool = True,
    ) -> "LmExample":
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1D array")

        if not jnp.issubdtype(tokens.dtype, jnp.integer):
            raise ValueError("tokens must be an integer array")

        seq_len = tokens.shape[0]
        causal_loss_mask = LmExample.causal_loss_mask(seq_len)

        if loss_weight is not None:
            dtype = jnp.result_type(loss_weight.dtype, jnp.float32)
            loss_weight = loss_weight.astype(dtype) * causal_loss_mask.astype(dtype)
        else:
            dtype = jnp.float32
            loss_weight = causal_loss_mask.astype(dtype)

        # Packed datasets use segment ID -1 for padding.
        if segment_ids is not None:
            next_segment_ids = jnp.roll(segment_ids, -1)
            predicts_real_token = next_segment_ids >= 0
            if block_cross_document_attention:
                predicts_real_token &= next_segment_ids == segment_ids
            loss_weight = loss_weight * predicts_real_token.astype(dtype)

        if ignore_id is not None:
            ignore_mask = jnp.roll(tokens, -1) != ignore_id
            ignore_mask = ignore_mask.astype(loss_weight.dtype)
            loss_weight = loss_weight * ignore_mask

        loss_weight = loss_weight.astype(dtype)

        attn_mask = GrugAttentionMask.causal(sliding_window=sliding_window)
        if block_cross_document_attention:
            if eos_id is not None and segment_ids is None:
                eos_mask = jnp.roll(tokens, 1) == eos_id
                eos_mask = eos_mask.at[0].set(False).astype(jnp.int32)
                segment_ids = jnp.cumsum(eos_mask, axis=0)
                attn_mask = attn_mask.with_segment_ids(segment_ids)
            elif segment_ids is not None:
                attn_mask = attn_mask.with_segment_ids(segment_ids)

        return LmExample(tokens=tokens, loss_weight=loss_weight, attn_mask=attn_mask)

    @staticmethod
    def from_prompt_and_completion(
        tokens: jax.Array,
        prompt_length: int | jax.Array,
        *,
        ignore_id: int | None = None,
        all_causal: bool = True,
        sliding_window: int | None = None,
    ) -> "LmExample":
        if all_causal:
            attn_mask = GrugAttentionMask.causal(sliding_window=sliding_window)
        else:
            raise NotImplementedError("Not implemented yet")

        loss_weight = LmExample.causal_loss_mask(tokens.shape[0], prompt_length=prompt_length).astype(jnp.float32)

        if ignore_id is not None:
            ignore_mask = jnp.roll(tokens, -1) != ignore_id
            loss_weight = loss_weight * ignore_mask.astype(loss_weight.dtype)

        return LmExample(tokens=tokens, loss_weight=loss_weight, attn_mask=attn_mask)

    @staticmethod
    def causal_loss_mask(seq_len: int, prompt_length: int | jax.Array | None = None) -> jax.Array:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        loss_weight = jnp.arange(seq_len) < (seq_len - 1)
        if prompt_length is not None:
            prompt_mask = jnp.arange(seq_len) >= (prompt_length - 1)
            loss_weight = jnp.logical_and(loss_weight, prompt_mask)

        return loss_weight


@register_dataclass
@dataclass(frozen=True)
class LabeledLmExample:
    """An LM example with exclusive labels for loss evaluation.

    Use this when an eval needs to report loss by token or span type, such as
    assistant text, tool calls, observations, or derived answer spans.
    `loss_labels[i]` labels the loss for predicting `tokens[i + 1]`; the final
    position should normally use `LOSS_IGNORE_LABEL` because it has no next
    token to predict.
    """

    tokens: jax.Array
    loss_labels: jax.Array
    attn_mask: GrugAttentionMask = GrugAttentionMask.causal()


def synthetic_examples(count: int, seq_len: int, vocab_size: int, seed: int = 0) -> list[LmExample]:
    """Generate uniform random LM examples with the last prediction masked."""
    rng = np.random.default_rng(seed)
    loss_weight = np.ones(seq_len, dtype=np.float32)
    loss_weight[-1] = 0
    return [
        LmExample(tokens=rng.integers(0, vocab_size, seq_len, dtype=np.int32), loss_weight=loss_weight)
        for _ in range(count)
    ]
