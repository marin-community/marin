# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact repetition checks over sampled completion tokens."""

from collections.abc import Sequence

MAX_PERIOD = 2048
MIN_COPIES = 6
MIN_REPEAT_TOKENS = 1024
CHECK_REPETITION = "check_repetition"


def has_repeating_suffix(tokens: Sequence[int], *, min_repeat_tokens: int = MIN_REPEAT_TOKENS) -> bool:
    """Check for an exact suffix with enough copies and enough total tokens."""
    end = len(tokens)
    if end < min_repeat_tokens:
        return False

    last = end - 1
    anchor = tokens[last]
    start = last - min(MAX_PERIOD, end // MIN_COPIES)
    while start < last:
        try:
            match = tokens.index(anchor, start, last)
        except ValueError:
            return False
        start = match + 1
        period = last - match
        # Cheap comparisons reject most candidates before allocating the suffix slices.
        if tokens[last - 2 * period] != anchor or tokens[match - 1] != tokens[last - 1]:
            continue
        extent = max(min_repeat_tokens, MIN_COPIES * period)
        if tokens[end - extent : end - period] == tokens[end - extent + period : end]:
            return True
    return False
