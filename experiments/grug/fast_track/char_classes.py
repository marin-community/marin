# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""First-character classes of the vocabulary (``char_class_target_offset``).

A token's class is ``(starts with a space, first byte after it)``: ``256 + surface[1]`` when the surface is a space
followed by at least one byte, else ``surface[0]`` (0 for an empty surface). The surfaces are ``spelling_bytes``'
stored hero 16k BPE vocabulary, so the table reads the current tokenizer and changes nothing about tokenization.
"""

import functools

import numpy as np

from experiments.grug.fast_track.spelling_bytes import stored_surfaces

NUM_CHAR_CLASSES = 512
_SPACE = 0x20


def char_class(surface: bytes) -> int:
    if len(surface) > 1 and surface[0] == _SPACE:
        return 256 + surface[1]
    return surface[0] if surface else 0


@functools.cache
def char_class_table(vocab_size: int) -> np.ndarray:
    """``[vocab_size]`` int32 class of each of the first ``vocab_size`` stored tokens."""
    surfaces = stored_surfaces()
    if vocab_size > len(surfaces):
        raise ValueError(f"char_class_target_offset: vocab_size {vocab_size} exceeds the {len(surfaces)} stored tokens")
    return np.asarray([char_class(s) for s in surfaces[:vocab_size]], np.int32)
