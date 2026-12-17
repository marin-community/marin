# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split cache rows into training and validation by their tokens."""

import hashlib

import numpy as np

from levanter.store.cache import TreeCache
from levanter.store.jagged_array import JaggedArrayStore, read_row_offsets

DOCUMENT_SPLIT_KEY = b"levanter-docsplit-v1"
"""Hash key of the split. Changing it reassigns every document."""

_READ_CHUNK_TOKENS = 1 << 24

_HELDOUT_MASKS: dict[tuple[str, str, float, bytes], np.ndarray] = {}


def heldout_document_mask(cache: TreeCache[dict], token_key: str, fraction: float) -> np.ndarray:
    """Return a boolean mask with True for validation rows.

    A row enters validation when the keyed hash of its ``token_key`` field, scaled to [0, 1), falls below
    ``fraction``. Other fields, such as loss weights or chat masks, do not affect the split. Each process
    memoizes masks by cache directory, field, fraction, and a digest of the row offsets.
    """
    if not 0 < fraction < 1:
        raise ValueError(f"Held-out document fraction must be in (0, 1), got {fraction}")
    store = cache.jagged_array_tree()[token_key]
    offsets = read_row_offsets(store)
    key = (cache.cache_dir, token_key, fraction, hashlib.blake2b(offsets.tobytes(), digest_size=16).digest())
    if key not in _HELDOUT_MASKS:
        mask = _hash_rows(store, offsets) < int(fraction * 2**64)
        mask.flags.writeable = False
        _HELDOUT_MASKS[key] = mask
    return _HELDOUT_MASKS[key]


def _hash_rows(store: JaggedArrayStore, offsets: np.ndarray) -> np.ndarray:
    """Keyed 64-bit hash of each row's tokens, reading at most ``_READ_CHUNK_TOKENS`` tokens per read."""
    hashes = np.zeros(len(offsets) - 1, dtype=np.uint64)
    start = 0
    while start < len(hashes):
        stop = int(np.searchsorted(offsets, offsets[start] + _READ_CHUNK_TOKENS, side="right")) - 1
        stop = min(max(stop, start + 1), len(hashes))
        chunk = store.data[offsets[start] : offsets[stop]].read().result()
        for row in range(start, stop):
            tokens = np.ascontiguousarray(chunk[offsets[row] - offsets[start] : offsets[row + 1] - offsets[start]])
            digest = hashlib.blake2b(tokens.tobytes(), digest_size=8, key=DOCUMENT_SPLIT_KEY).digest()
            hashes[row] = int.from_bytes(digest, "little")
        start = stop
    return hashes
