# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rows of random tokens that only copying can predict."""

import numpy as np

from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID

COPY_KINDS = ("repeat", "far")
REPEAT_BLOCK = 512
FAR_BLOCK = 256
RANDOM_TOKENS = (1_000, 100_000)
"""Rows draw distinct token ids from this range, which holds no special tokens."""


def copy_rows(rng: np.random.Generator, rows_per_kind: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """``rows_per_kind`` rows of each kind in COPY_KINDS order, and which of their tokens are copies.

    ``repeat`` rows repeat one block to the end. ``far`` rows hold a block, random filler, and the block again.
    """
    tokens, copied = [], []
    for kind in COPY_KINDS:
        for _ in range(rows_per_kind):
            fresh = rng.choice(np.arange(*RANDOM_TOKENS), size=seq_len, replace=False)
            if kind == "repeat":
                body = np.tile(fresh[:REPEAT_BLOCK], seq_len // REPEAT_BLOCK + 1)[: seq_len - 1]
                first_copied = 1 + REPEAT_BLOCK
            else:
                first_copied = seq_len - FAR_BLOCK
                body = np.concatenate([fresh[: first_copied - 1], fresh[:FAR_BLOCK]])
            tokens.append(np.concatenate([[BOS_ID], body]))
            # A copy's first token cannot be predicted, and its second only from one token of context.
            copied.append(np.arange(seq_len) >= first_copied + 2)
    return np.stack(tokens).astype(np.int32), np.stack(copied)


def predicts(targets: np.ndarray) -> np.ndarray:
    """Loss weights that score only the predictions of ``targets``."""
    return np.concatenate([targets[:, 1:], np.zeros((len(targets), 1), bool)], axis=1).astype(np.float32)
