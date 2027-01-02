# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Results shared by paged language models and the inference engine."""

from typing import Generic, NamedTuple

import jax
from haliax import NamedArray

from levanter.layers.kv_cache import PageCacheT


class DecodeRoutes(NamedTuple):
    """Expert IDs for every input row, including the padding marked by token_valid."""

    expert_ids: jax.Array  # [layer, position, top_k]
    token_valid: jax.Array  # [position]


class PagedDecodeOutput(NamedTuple, Generic[PageCacheT]):
    """Logits for the requested rows and updated KV state for all input rows."""

    logits: NamedArray
    cache: PageCacheT
    routed_experts: DecodeRoutes | None = None
