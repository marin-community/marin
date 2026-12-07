# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert the archived multiturn judge cohort onto the verifyit checklist rubric.

The multiturnchat cohort's rows are the archived conversion's own TaskSpecs (path,
task_spec, task_sha256): each embeds the original TaskTrove verifier package (the judge
configuration, the semantic criteria and the multiturn transcript) and a NoGrader
placeholder whose prompt delivers to ``/app/response.txt``. The row converter verifies
each row against its recorded content hash and re-declares the task through the
maintained multiturn judge repair — the assistant-response delivery, the verifyit
checklist rubric over the archived criteria, and the substitute judge grading in the
conversion's grading environment. A row whose package or prompt cannot support the
repair exactly is a typed rejection; nothing is silently rewritten.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.multiturn_judge import multiturn_checklist_task
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SHA256_COLUMN,
    TASK_SPEC_COLUMN,
    RowConverterBinding,
    retarget_row_identity,
)

LOCATOR_COLUMN = "path"


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Repair-convert one archived multiturn judge row onto the verifyit checklist rubric."""
    serialized = row.data.get(TASK_SPEC_COLUMN)
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get(LOCATOR_COLUMN)!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    recorded = row.data.get(TASK_SHA256_COLUMN)
    if digest != recorded:
        raise ValueError(f"row {row.data[LOCATOR_COLUMN]!r} differs from its recorded content hash {recorded}")
    original = TaskSpec.model_validate_json(serialized)
    repaired = multiturn_checklist_task(original, environment=required_grader_environment(context))
    if isinstance(repaired, ImportRejection):
        return repaired
    task, changes = retarget_row_identity(repaired.task if isinstance(repaired, NormalizedTask) else repaired, row)
    return NormalizedTask(task, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    # The re-declared graders are sandboxed verifyit machines: the pipeline builds the
    # grader packages' image and the placement requires the source to name it.
    grader=GRADER_PACKAGES,
    controls=Controls(),
)
