# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the lc-ordinality train/eval shared-segment overlap filter."""

import json

import pytest

from experiments.post_training.task_curation.datasets.lc_ordinality.overlap_filter import (
    COVERAGE_THRESHOLDS,
    MIN_SEGMENT_CHARS,
    OverlapFilter,
    row_text,
    segments,
    select,
)

PARAGRAPH = 60


def paragraph(label: str) -> str:
    """A distinct paragraph long enough to count as a segment."""
    return (label * (PARAGRAPH // len(label) + 1))[:PARAGRAPH]


def document(*labels: str) -> str:
    return "\n\n".join(paragraph(label) for label in labels)


def test_segments_keeps_only_distinct_paragraphs_of_the_minimum_length():
    text = document("a", "b") + "\n\n" + "short"

    assert segments(text) == frozenset({paragraph("a"), paragraph("b")})
    assert segments(document("a", "a")) == frozenset({paragraph("a")})
    assert segments("x" * (MIN_SEGMENT_CHARS - 1)) == frozenset()
    assert segments("x" * MIN_SEGMENT_CHARS) == frozenset({"x" * MIN_SEGMENT_CHARS})


def test_row_text_reads_every_message_content():
    messages = [{"role": "user", "content": "first"}, {"role": "user", "content": "second"}]

    assert row_text(messages) == "first\nsecond"
    assert row_text(json.dumps(messages)) == "first\nsecond"
    with pytest.raises(ValueError):
        row_text("[]")


def test_a_train_task_at_the_five_percent_boundary_is_dropped():
    eval_text = document(*"abcdefghijklmnopqrst")  # 20 segments, one segment is 5%
    assert len(segments(eval_text)) == 20

    result = select([("shared", eval_text), ("distinct", document(*"uvwxyz"))], [eval_text])

    assert isinstance(result, OverlapFilter)
    assert result.dropped_train_task_ids == ("shared",)
    assert result.train_dropped == 1
    assert result.train_retained == 1
    assert result.eval_rows == 1
    assert result.max_train_share == pytest.approx(1.0)
    assert result.eval_tasks_with_a_train_task_at_or_above["0.05"] == 1
    assert result.eval_tasks_with_union_coverage_at_or_above["0.05"] == 0


def test_a_train_task_below_the_boundary_is_kept():
    eval_text = document(*"abcdefghijklmnopqrstuvwxy")  # 25 segments, one segment is 4%
    train_text = document("a")

    result = select([("below", train_text)], [eval_text])

    assert result.dropped_train_task_ids == ()
    assert result.train_retained == 1
    assert result.max_train_share == pytest.approx(1 / 25)
    assert result.eval_tasks_with_a_train_task_at_or_above["0.05"] == 0


def test_the_pass_measures_against_the_unfiltered_eval_split():
    eval_text = document(*"abcdefghijklmnopqrst")
    train_rows = [("first", document("a")), ("second", document("b")), ("third", document("z"))]

    result = select(train_rows, [eval_text])

    assert result.dropped_train_task_ids == ("first", "second")
    assert result.eval_rows == 1
    assert result.train_dropped == 2


def test_the_report_records_the_definition_inputs_counts_and_dropped_ids():
    eval_text = document(*"abcdefghijklmnopqrst")
    result = select([("shared", eval_text), ("distinct", document("z"))], [eval_text])

    report = result.as_json(
        train_uri="s3://bucket/train.parquet",
        train_sha256="t" * 64,
        eval_uri="s3://bucket/eval.parquet",
        eval_sha256="e" * 64,
    )

    assert report["definition"]["passes"] == 1
    assert report["definition"]["threshold"] == 0.05
    assert MIN_SEGMENT_CHARS == 50
    assert report["inputs"] == {
        "train_uri": "s3://bucket/train.parquet",
        "train_sha256": "t" * 64,
        "eval_uri": "s3://bucket/eval.parquet",
        "eval_sha256": "e" * 64,
    }
    assert report["counts"]["train_rows"] == 2
    assert report["counts"]["train_dropped"] == 1
    assert report["counts"]["train_retained"] == 1
    assert report["counts"]["eval_rows"] == 1
    assert set(report["counts"]["eval_tasks_with_a_train_task_at_or_above"]) == {
        f"{threshold:.2f}" for threshold in COVERAGE_THRESHOLDS
    }
    assert report["dropped_train_task_ids"] == ["shared"]
