# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audited POLARIS source defects are rejected through staged recipe inputs."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.polaris import tasks
from experiments.post_training.task_curation.datasets.polaris.drop_filter import AUDIT_FILENAME, AUDIT_INPUT


def raw_row(index: int) -> RawRow:
    return RawRow(
        id=f"polaris-{index}",
        source=Source(
            dataset="POLARIS-Project/Polaris-Dataset-53K",
            revision=tasks.REVISION,
            row=f"{tasks.SOURCE_FILENAME}:{index}",
            importer_revision="fixture",
        ),
        data={"problem": "Compute 2 + 2.", "answer": "4", "difficulty": 0.5},
    )


@pytest.fixture
def context(tmp_path):
    pq.write_table(
        pa.table(
            {
                "locator": [raw_row(15137).source.row, raw_row(39087).source.row],
                "label": ["MULTI_PARTIAL_KEY", "MISSING_FIGURE"],
                "rationale": ["Only part (5) has a reference", "The diagram is omitted"],
            }
        ),
        tmp_path / AUDIT_FILENAME,
    )
    return ConversionContext(inputs={AUDIT_INPUT: StoragePath(tmp_path)}, grader_environment=None)


@pytest.mark.parametrize(
    "index,reason,detail",
    [
        (15137, "multipart_prompt_single_reference", "Only part (5) has a reference"),
        (39087, "missing_figure", "The diagram is omitted"),
        (4342, "invalid_reference", "The control audit verified this reference as wrong"),
        (1580, "multipart_prompt_single_reference", "One scalar reference cannot grade every part of this prompt"),
    ],
)
def test_conversion_rejects_audited_rows_with_the_recorded_reason(context, index, reason, detail):
    result = tasks.convert(raw_row(index), context)
    assert isinstance(result, ImportRejection)
    assert (result.reason, result.detail) == (reason, detail)


def test_conversion_keeps_a_row_outside_both_audits(context):
    row = raw_row(12026)
    result = tasks.convert(row, context)
    assert isinstance(result, TaskSpec)
    assert result.source == row.source
    assert result.context.events[0].content == row.data["problem"]


def test_conversion_refuses_a_non_drop_classification(tmp_path):
    row = raw_row(12026)
    pq.write_table(
        pa.table({"locator": [row.source.row], "label": ["SINGLE"], "rationale": ["Retain"]}),
        tmp_path / AUDIT_FILENAME,
    )
    context = ConversionContext(inputs={AUDIT_INPUT: StoragePath(tmp_path)}, grader_environment=None)
    with pytest.raises(ValueError):
        tasks.convert(row, context)
