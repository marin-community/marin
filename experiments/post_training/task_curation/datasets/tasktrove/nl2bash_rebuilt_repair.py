# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned nl2bash rebuilt cohort with the campaign's own controls.

The rebuilt cohort's rows are the published lowered envelopes: each carries a full
TaskSpec (a ``verifyit`` hidden-pytest grader whose environment freezes a recorded
package lock that image backends refuse) beside its machine shapes. The repair
unwraps the envelope into its canonical repair row, rebinds the grader environment
to the campaign's own ``GRADER_PACKAGES`` as built in-region, and retargets the row
identity. Unlike the other rebuilt releases this pin still carries its parent's
four reviewed source defects, so the repair re-derives them at conversion — each
defect row returns its recorded rejection — and the binding declares that census:
four ``source_defect:reviewed_defect`` rejections exactly. Every other task
carries its own ``solution/solve.sh`` oracle, so the controls stage runs the
campaign's solve-script golden control per task.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
from experiments.post_training.task_curation.datasets.tasktrove.source_defects import SOURCE_DEFECTS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    canonical_envelope_row,
    repair_canonical_row,
)

CONFIG = "DCAgent2__nl2bash-tasks-cleaned-oracle-v2"
REVIEWED_DEFECT_CENSUS = {"source_defect:reviewed_defect": sum(1 for (config, _) in SOURCE_DEFECTS if config == CONFIG)}


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """One pinned envelope row: retain a reviewed defect, else unwrap and repair."""
    reason = SOURCE_DEFECTS.get((CONFIG, row.data["path"]))
    if reason is not None:
        return ImportRejection(kind=ImportFailureKind.SOURCE_DEFECT, reason="reviewed_defect", detail=reason)
    repaired, changes = repair_canonical_row(canonical_envelope_row(row), context, grader_type=VerifyitGrader)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=EXECUTABLE_CONTROLS,
    expected_rejections=REVIEWED_DEFECT_CENSUS,
)
