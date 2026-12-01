# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned taco built-image cohort by retargeting the row identity.

The cohort's rows are the published lowered envelopes: each carries a full TaskSpec
whose ``script`` grader environment is already a digest-pinned ghcr image — the
image is portable and no recorded package lock needs rebinding — so the repair is
identity-only: unwrap the envelope into its canonical repair row and retarget the
row identity to the derived id and source. The published cohort is the post-review
population, so the repair is the canonical-row surface with zero rejections,
keeping the unresolved-failure gate fully closed. Every task carries its own
``solution/solve.sh`` oracle, so the controls stage runs the campaign's
solve-script golden control per task.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SPEC_COLUMN,
    RowConverterBinding,
    canonical_envelope_row,
    retarget_row_identity,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned envelope row: unwrap it and retarget the row identity."""
    canonical = canonical_envelope_row(row)
    original = TaskSpec.model_validate_json(canonical.data[TASK_SPEC_COLUMN])
    if not isinstance(original.grader, ScriptGrader):
        raise ValueError("taco repair requires the shipped script grader")
    repaired, changes = retarget_row_identity(original, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    # The digest-pinned grader image is the release's own build; no environment is
    # rebuilt for the identity-only repair.
    grader=None,
    controls=EXECUTABLE_CONTROLS,
)
