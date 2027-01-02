# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select the train tasks that share their text with a held-out eval task.

The release's splits are document-disjoint by ``source_doc_id``, but a train task can still carry a
large block of text from the same document family as an eval task. The curation decision applies a
one-pass shared-segment filter: split each row's prompt into distinct text segments of at least
``MIN_SEGMENT_CHARS`` characters, and drop a train task when, for any single eval task, the segments
it shares with that train task are at least ``SHARED_SEGMENT_THRESHOLD`` of the eval task's distinct
segments. One pass means coverage is measured against the unfiltered eval split and every dropped
train task is dropped by that same measurement; the filter never re-runs after removals.

The selection is a curation decision about a pinned release, so it is recorded as one pinned
artifact: a JSON report naming the definition, the two input digests, the counts, and the dropped
task ids. ``convert_train`` rejects exactly the listed ids, which records the filter and its counts
in the Stage 3 receipt instead of hiding them inside the converter.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

MIN_SEGMENT_CHARS = 50
"""A text segment shorter than this carries no usable overlap signal."""

SHARED_SEGMENT_THRESHOLD = 0.05
"""Drop a train task when one eval task's shared segment share reaches this value."""

EXCLUSION_REASON = "eval_shared_segment_overlap"
"""Import-rejection reason for a train row the shared-segment filter drops."""

SEGMENT_PATTERN = re.compile(r"\n\s*\n")
"""Segments are blank-line separated paragraphs."""

COVERAGE_THRESHOLDS = (0.05, 0.50, 0.90)
"""Coverage levels reported so the artifact can be compared with the published audit."""


def row_text(messages_json: str) -> str:
    """The row's prompt text: its decoded messages' contents in order, joined by a newline."""
    messages = json.loads(messages_json)
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages_json is not a non-empty list")
    return "\n".join(str(message["content"]) for message in messages)


def segments(text: str) -> frozenset[str]:
    """The distinct text segments of ``text`` that are at least ``MIN_SEGMENT_CHARS`` characters."""
    parts = (part.strip() for part in SEGMENT_PATTERN.split(text))
    return frozenset(part for part in parts if len(part) >= MIN_SEGMENT_CHARS)


def segment_keys(text: str) -> frozenset[bytes]:
    """The distinct segments of ``text`` as fixed-width digests, for set arithmetic at scale."""
    return frozenset(hashlib.blake2b(segment.encode(), digest_size=8).digest() for segment in segments(text))


def shared_segment_counts(train_sets: Sequence[frozenset[bytes]], eval_sets: Sequence[frozenset[bytes]]) -> np.ndarray:
    """Distinct segments shared by each train task and each eval task, shaped ``train x eval``."""
    vocabulary = {segment: index for index, segment in enumerate(sorted(set().union(*train_sets, *eval_sets)))}
    eval_postings: list[list[int]] = [[] for _ in range(len(vocabulary))]
    for index, eval_set in enumerate(eval_sets):
        for segment in eval_set:
            eval_postings[vocabulary[segment]].append(index)
    counts = np.zeros((len(train_sets), len(eval_sets)), dtype=np.int32)
    for index, train_set in enumerate(train_sets):
        row = counts[index]
        for segment in train_set:
            postings = eval_postings[vocabulary[segment]]
            if postings:
                row[postings] += 1
    return counts


def _coverage(counts: np.ndarray, eval_sizes: np.ndarray) -> np.ndarray:
    """Shared segments as a share of the eval task's own distinct segments, shaped ``train x eval``."""
    return counts / np.maximum(eval_sizes, 1)[None, :]


def _union_coverages(
    retained_train: Sequence[frozenset[bytes]], eval_sets: Sequence[frozenset[bytes]]
) -> tuple[dict[str, int], float]:
    """Per-threshold counts of eval tasks by their coverage from the union of retained train tasks."""
    pool = frozenset().union(*retained_train) if retained_train else frozenset()
    shares = np.array([len(eval_set & pool) / max(len(eval_set), 1) for eval_set in eval_sets])
    return (
        {f"{threshold:.2f}": int((shares >= threshold).sum()) for threshold in COVERAGE_THRESHOLDS},
        float(shares.max()) if shares.size else 0.0,
    )


@dataclass(frozen=True)
class OverlapReport:
    """The dropped train task ids and the counts that describe the filter's effect."""

    dropped_train_task_ids: tuple[str, ...]
    train_rows: int
    eval_rows: int
    eval_tasks_with_a_train_task_at_or_above: dict[str, int]
    max_train_share: float
    eval_tasks_with_union_coverage_at_or_above: dict[str, int]
    max_union_share: float

    @property
    def train_dropped(self) -> int:
        return len(self.dropped_train_task_ids)

    @property
    def train_retained(self) -> int:
        return self.train_rows - self.train_dropped

    def as_json(self, *, train_uri: str, train_sha256: str, eval_uri: str, eval_sha256: str) -> dict[str, object]:
        """The pinned artifact recording the definition, inputs, and result."""
        return {
            "definition": {
                "name": EXCLUSION_REASON,
                "text": "every message content of the row, joined by a newline",
                "segmentation": f"blank-line separated paragraphs of at least {MIN_SEGMENT_CHARS} characters",
                "comparison": "distinct segments shared by one train task and one eval task",
                "threshold": SHARED_SEGMENT_THRESHOLD,
                "rule": (
                    "drop a train task when, for any single eval task, the segments it shares with that "
                    f"train task are at least {SHARED_SEGMENT_THRESHOLD:.0%} of the eval task's distinct segments"
                ),
                "passes": 1,
            },
            "inputs": {
                "train_uri": train_uri,
                "train_sha256": train_sha256,
                "eval_uri": eval_uri,
                "eval_sha256": eval_sha256,
            },
            "counts": {
                "train_rows": self.train_rows,
                "train_dropped": self.train_dropped,
                "train_retained": self.train_retained,
                "eval_rows": self.eval_rows,
                "max_train_share": self.max_train_share,
                "eval_tasks_with_a_train_task_at_or_above": self.eval_tasks_with_a_train_task_at_or_above,
                "max_union_share": self.max_union_share,
                "eval_tasks_with_union_coverage_at_or_above": self.eval_tasks_with_union_coverage_at_or_above,
            },
            "dropped_train_task_ids": list(self.dropped_train_task_ids),
        }


def select(train_rows: Sequence[tuple[str, str]], eval_texts: Sequence[str]) -> OverlapReport:
    """Apply the one-pass shared-segment filter to ``train_rows`` against the eval split."""
    train_sets = [segment_keys(text) for _, text in train_rows]
    eval_sets = [segment_keys(text) for text in eval_texts]
    counts = shared_segment_counts(train_sets, eval_sets)
    coverage = _coverage(counts, np.array([len(items) for items in eval_sets]))
    per_train = coverage.max(axis=1)
    per_eval = coverage.max(axis=0)
    dropped = tuple(
        sorted(
            task_id
            for (task_id, _), share in zip(train_rows, per_train, strict=True)
            if share >= SHARED_SEGMENT_THRESHOLD
        )
    )
    dropped_set = set(dropped)
    retained_sets = [
        items for (task_id, _), items in zip(train_rows, train_sets, strict=True) if task_id not in dropped_set
    ]
    union_counts, max_union_share = _union_coverages(retained_sets, eval_sets)
    return OverlapReport(
        dropped_train_task_ids=dropped,
        train_rows=len(train_rows),
        eval_rows=len(eval_texts),
        eval_tasks_with_a_train_task_at_or_above={
            f"{threshold:.2f}": int((per_eval >= threshold).sum()) for threshold in COVERAGE_THRESHOLDS
        },
        max_train_share=float(per_train.max()) if per_train.size else 0.0,
        eval_tasks_with_union_coverage_at_or_above=union_counts,
        max_union_share=max_union_share,
    )


def read_pinned_bytes(uri: str, expected_sha256: str) -> bytes:
    """Read one pinned object, refusing it when its digest is not the declared pin."""
    payload = StoragePath(uri).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{uri}: sha256 {actual} does not match the declared {expected_sha256}")
    return payload


def read_rows(uri: str, expected_sha256: str) -> tuple[list[str], list[str]]:
    """Read one pinned parquet file's ids and prompt texts."""
    table = pq.read_table(io.BytesIO(read_pinned_bytes(uri, expected_sha256)), columns=["task_id", "messages_json"])
    ids = table.column("task_id").to_pylist()
    texts = [row_text(value) for value in table.column("messages_json").to_pylist()]
    return ids, texts


def write_report(
    *,
    train_uri: str,
    train_sha256: str,
    eval_uri: str,
    eval_sha256: str,
    out_uri: str,
) -> tuple[dict[str, object], str]:
    """Compute the filter over the two pinned files and upload its report; return it with its digest."""
    train_ids, train_texts = read_rows(train_uri, train_sha256)
    _, eval_texts = read_rows(eval_uri, eval_sha256)
    result = select(list(zip(train_ids, train_texts, strict=True)), eval_texts)
    payload = json.dumps(
        result.as_json(train_uri=train_uri, train_sha256=train_sha256, eval_uri=eval_uri, eval_sha256=eval_sha256),
        indent=1,
        sort_keys=True,
    ).encode()
    StoragePath(out_uri).write_bytes(payload)
    return json.loads(payload), hashlib.sha256(payload).hexdigest()
