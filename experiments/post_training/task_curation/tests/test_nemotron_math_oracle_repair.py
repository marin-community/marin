# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The nemotron-math-oracle-v2 repair binding over its pinned TaskTrove upstream."""

import pytest
from huggingface_hub import hf_hub_download
from pyarrow.parquet import read_table
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow
from taskcompendium.runtime.resources import has_oracle_solution

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.math import MATH_CONTROLS, math_golden
from experiments.post_training.task_curation.datasets.tasktrove.nemotron_math_oracle_repair import (
    EXPECTED_REJECTIONS,
    INGEST_CONVERTER,
    convert,
)
from experiments.post_training.task_curation.tests.conversion import FIXTURE_GRADER_ENVIRONMENT

REPO = "open-thoughts/TaskTrove"
REVISION = "02923004846e4e73862c20962f823a6d05100e7a"


@pytest.fixture(scope="module")
def pinned_row() -> RawRow:
    """One real row from the pinned upstream parquet, network-loaded once.

    The row carries the archived ``task_binary`` package the family conversion
    unpacks, so the test exercises the true payload the pin names.
    """
    path = hf_hub_download(
        REPO,
        "SankalpKJ__nemotron-math-oracle-filtered-v2/tasks.parquet",
        revision=REVISION,
        repo_type="dataset",
    )
    row = read_table(path).slice(0, 1).to_pylist()[0]
    return RawRow(
        "nemotron-math-oracle-row-0",
        Source(dataset=REPO, revision=REVISION, row="0", importer_revision=REVISION),
        {"path": row["path"], "task_binary": row["task_binary"]},
    )


def test_binding_declares_the_reviewed_census_and_the_math_family_controls():
    """The population is oracle-bearing: the binding must carry the math family's
    golden controls, and the declared rejections are the reviewed census the
    repair conversion must reproduce exactly."""
    assert INGEST_CONVERTER.controls is MATH_CONTROLS
    assert INGEST_CONVERTER.controls.golden is math_golden
    assert INGEST_CONVERTER.grader is GRADER_PACKAGES
    assert EXPECTED_REJECTIONS == {"unsupported:unparsable_reference": 353}


@pytest.mark.data_integration
def test_binding_converts_a_pinned_row_through_the_family_conversion(pinned_row) -> None:
    result = INGEST_CONVERTER.convert(pinned_row, ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT))
    task = result.task
    assert task.id == "nemotron-math-oracle-row-0"
    assert task.source.dataset == REPO
    assert task.source.revision == REVISION
    if has_oracle_solution(task):
        submission = math_golden(task)
        assert submission is not None, "an oracle-bearing task must yield a reference control"


@pytest.mark.data_integration
def test_a_family_rejection_propagates_instead_of_crashing(pinned_row, monkeypatch) -> None:
    """A row the family converter rules out is a recorded rejection, not a crash:
    the binding must propagate the rejection unchanged."""
    rejection = ImportRejection(
        kind=ImportFailureKind.SOURCE_DEFECT, reason="reviewed_defect", detail="fixture rejection"
    )

    class RejectingConverter:
        def __init__(self, *args):
            pass

        def __call__(self, row, context):
            return rejection

    monkeypatch.setattr(
        "experiments.post_training.task_curation.datasets.tasktrove.nemotron_math_oracle_repair.TaskTroveConverter",
        RejectingConverter,
    )

    assert convert(pinned_row, ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT)) is rejection
