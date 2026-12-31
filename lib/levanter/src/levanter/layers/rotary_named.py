# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import equinox as eqx
import haliax as hax
import jax
from haliax import Axis, NamedArray

from levanter.layers.rotary import RotaryEmbeddingsConfig


def _rotate_half(x: NamedArray, HeadSize: Axis) -> NamedArray:
    """Rotates half of the hidden dims of the input and concatenates them."""
    x1 = x[HeadSize, : HeadSize.size // 2]
    x2 = x[HeadSize, HeadSize.size // 2 :]
    out = hax.concatenate(HeadSize, (-x2, x1))
    return out


class RotaryEmbeddings(eqx.Module):
    HeadDim: Axis = eqx.field(static=True)
    config: RotaryEmbeddingsConfig = eqx.field(static=True)

    def __call__(self, q: NamedArray, position_ids: NamedArray) -> NamedArray:
        return _apply_named_rotary(q, position_ids, self.HeadDim, self.config)


def _apply_named_rotary(
    q: NamedArray, position_ids: NamedArray, head: Axis, config: RotaryEmbeddingsConfig
) -> NamedArray:
    with jax.ensure_compile_time_eval():
        inv_freq = hax.named(config.inverse_frequencies(head.size), head.resize(head.size // 2))
    frequencies = inv_freq.broadcast_axis(position_ids.axes) * position_ids
    angles = hax.concatenate(head, (frequencies, frequencies))
    cos, sin = config.scale_coefficients(hax.cos(angles).astype(q.dtype), hax.sin(angles).astype(q.dtype))
    return q * cos + _rotate_half(q, head) * sin
