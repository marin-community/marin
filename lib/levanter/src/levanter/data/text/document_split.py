# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Content-keyed train/validation split of a cache's documents.

A document's side depends only on its own content: a keyed hash of its tokens is compared to a fixed fraction.
Adding, removing, or reordering other documents never moves a document between train and validation, and
identical documents always land on the same side.
"""

import hashlib
from collections.abc import Sequence

import jax
import numpy as np

from levanter.store.cache import TreeCache

DOCUMENT_SPLIT_KEY = b"levanter-docsplit-v1"
"""Hash key of the split. Changing it reassigns every document."""

_READ_CHUNK_TOKENS = 1 << 24


def heldout_document_mask(cache: TreeCache[dict], fraction: float) -> np.ndarray:
    """Return a boolean mask over the cache's documents, True for held-out (validation) documents.

    A document is held out when the keyed hash of its contents, read as a number in [0, 1), is below
    ``fraction``. The hash covers every field of the document in sorted field order. Training and validation
    datasets ask for the same mask, so it is computed once per cache directory, row count, and fraction.
    """
    if not 0 < fraction < 1:
        raise ValueError(f"Held-out document fraction must be in (0, 1), got {fraction}")
    key = (cache.cache_dir, len(cache), fraction)
    if key not in _HELDOUT_MASKS:
        mask = _compute_heldout_mask(cache, fraction)
        mask.flags.writeable = False
        _HELDOUT_MASKS[key] = mask
    return _HELDOUT_MASKS[key]


_HELDOUT_MASKS: dict[tuple[str, int, float], np.ndarray] = {}


def _compute_heldout_mask(cache: TreeCache[dict], fraction: float) -> np.ndarray:
    stores = _sorted_field_stores(cache.jagged_array_tree())
    offsets = [_document_offsets(store) for store in stores]
    num_documents = len(offsets[0]) - 1
    if any(len(o) - 1 != num_documents for o in offsets):
        raise ValueError("Cache fields disagree on the number of documents")

    threshold = int(fraction * 2**64)
    mask = np.zeros(num_documents, dtype=bool)
    for start, stop in _document_chunks(offsets[0], _READ_CHUNK_TOKENS):
        chunks = [store.data[o[start] : o[stop]].read().result() for store, o in zip(stores, offsets, strict=True)]
        for doc in range(start, stop):
            digest = hashlib.blake2b(digest_size=8, key=DOCUMENT_SPLIT_KEY)
            for chunk, o in zip(chunks, offsets, strict=True):
                tokens = np.ascontiguousarray(chunk[o[doc] - o[start] : o[doc + 1] - o[start]])
                digest.update(len(tokens).to_bytes(8, "little"))
                digest.update(tokens.tobytes())
            mask[doc] = int.from_bytes(digest.digest(), "little") < threshold
    return mask


def _sorted_field_stores(tree) -> list:
    leaves_with_paths = jax.tree_util.tree_flatten_with_path(tree)[0]
    return [store for _, store in sorted(leaves_with_paths, key=lambda item: jax.tree_util.keystr(item[0]))]


def _document_offsets(store) -> np.ndarray:
    """Cumulative token offsets with a leading 0; a store keeps its row count in slot 0."""
    offsets = np.array(store.offsets[0 : store.num_rows + 1].read().result(), dtype=np.int64)
    offsets[0] = 0
    return offsets


def _document_chunks(offsets: np.ndarray, max_tokens: int) -> Sequence[tuple[int, int]]:
    """Split documents into consecutive ranges of at most ``max_tokens`` tokens, or one document if longer."""
    chunks = []
    start = 0
    num_documents = len(offsets) - 1
    while start < num_documents:
        stop = int(np.searchsorted(offsets, offsets[start] + max_tokens, side="right")) - 1
        stop = min(max(stop, start + 1), num_documents)
        chunks.append((start, stop))
        start = stop
    return chunks
