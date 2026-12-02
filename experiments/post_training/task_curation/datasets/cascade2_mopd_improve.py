# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Improve-convert the Cascade-2 MOPD candidate release (ruled-row exclusion, #12714).

The 2026-12-02 coordinator ruling carries the dq-audit-4 finding into the improve flow: the
served pin's 3,698 rows drop the 3 census-flagged ill-posed and contaminated reference rows
(unbounded arithmetic minimum, problem-numbering artifact prefix, mangled exponent), and every
surviving row keeps its served bytes. The candidate release
(``open-athena/nemotron-nemotron-cascade-2-rl-data-mopd-d9411399-improved-20261202-v1``) carries
the surviving rows; this module converts every staged release row verbatim and claims nothing —
a pure ruled-row exclusion whose ``ruled-row-exclusion`` claim list is empty because the ruled
rows drop and no surviving row changes.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SHA256_COLUMN,
    TASK_SPEC_COLUMN,
    RowConverterBinding,
    retarget_row_identity,
)

REPOSITORY = "open-athena/nemotron-nemotron-cascade-2-rl-data-mopd-d9411399-improved-20261202-v1"
REVISION = "9ea8c354fa278566a3167b16fc260561bf91b77b"


def _select(row: RawRow, context: ConversionContext) -> bool:
    """Select every staged release row: the conservation diff partitions the full population."""
    return True


def _convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One staged release row through verbatim conversion at the pipeline's identity."""
    serialized = row.data[TASK_SPEC_COLUMN]
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    recorded = row.data[TASK_SHA256_COLUMN]
    if digest != recorded:
        raise ValueError(f"the staged row {row.data['id']} differs from its recorded content hash {recorded}")
    task = TaskSpec.model_validate_json(serialized)
    if task.id != row.data["id"]:
        raise ValueError(f"the staged row's id differs from its TaskSpec: {row.data['id']} vs {task.id}")
    normalized, _changes = retarget_row_identity(task, row)
    return NormalizedTask(normalized, _changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=_convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(),
    select=_select,
)

IMPROVE_ROW_CLAIMS = {
    "ruled-row-exclusion": [],
}
"""A pure ruled-row exclusion claims nothing: the ruled rows drop and no survivor changes."""
