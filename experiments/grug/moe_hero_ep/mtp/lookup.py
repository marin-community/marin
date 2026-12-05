# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline prompt-lookup drafts on packed rows, scored by the head's eval under the same target on the same
positions.

At row position t (a chain start: the target has emitted x_{t+1}), the proposer sees the document's tokens
x_0..x_{t+1} and drafts K tokens for x_{t+2}..x_{t+K+1}: the tokens after the rightmost earlier occurrence of the
longest matching suffix n-gram (max down to min length), capped at the known context, with unused slots padded with
the last token. This is what vLLM's V2 GPU n-gram proposer (`ngram_gpu`) drafts.
"""

import numpy as np

MIN_NGRAM = 2
MAX_NGRAM = 4


def document_drafts(doc: np.ndarray, depths: int, nmin: int = MIN_NGRAM, nmax: int = MAX_NGRAM):
    """Drafts for one document of n tokens: (drafts [n, depths], hit [n]).

    Row i is the chain start at document position i (context doc[:i + 2]); hit marks a real n-gram match, so rows
    without one are pure padding. Rows i >= n - 1 (no x_{i+1}) are zero and False.
    """
    n = len(doc)
    drafts = np.zeros((n, depths), np.int32)
    hit = np.zeros(n, bool)
    tokens = doc.tolist()
    index: dict[int, dict[tuple, int]] = {m: {} for m in range(nmax, nmin - 1, -1)}
    indexed_until = 0
    for i in range(n - 1):
        end_of_context = i + 2
        for end in range(indexed_until, end_of_context):
            for m, idx in index.items():
                if end >= m:
                    idx[tuple(tokens[end - m : end])] = end
        indexed_until = end_of_context
        draft = []
        for m, idx in index.items():
            if end_of_context < m:
                continue
            start = idx.get(tuple(tokens[end_of_context - m : end_of_context]))
            if start is not None:
                draft = tokens[start : min(start + depths, end_of_context)]
                hit[i] = True
                break
        draft = draft + [tokens[end_of_context - 1]] * (depths - len(draft))
        drafts[i] = draft[:depths]
    return drafts, hit


def row_drafts(tokens: np.ndarray, labels: np.ndarray, segment_ids: np.ndarray, depths: int):
    """Drafts for one packed row (`PackedRows.row`): (drafts [S, depths], hit [S])."""
    S = len(tokens)
    drafts = np.zeros((S, depths), np.int32)
    hit = np.zeros(S, bool)
    for d in np.unique(segment_ids[segment_ids >= 0]):
        ix = np.nonzero(segment_ids == d)[0]
        s, e = int(ix[0]), int(ix[-1]) + 1
        doc = np.concatenate([tokens[s:e], labels[e - 1 : e]])  # the document's n tokens (n - 1 row positions)
        p, h = document_drafts(doc, depths)
        drafts[s:e] = p[: e - s]
        hit[s:e] = h[: e - s]
    return drafts, hit
