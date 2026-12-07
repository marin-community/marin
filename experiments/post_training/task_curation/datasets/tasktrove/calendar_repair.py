# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned calendar-v3 oracle-filtered conversion with the family's controls.

The declaration pins the oracle-filtered canonical conversion (5,673 script-grader
rows). The rows carry the family's executable graders and their own recorded
environments, so the repair verifies each row's content hash and retargets the
identity — the same convert the sibling nemotron-gym repairs use — and the binding
declares the calendar family's golden controls: an oracle-bearing task runs the
archived ``solve.sh``, otherwise the witness schedule reply (the controls the
conversion's own recipe declares, which the bare sibling binding omits).
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.calendar import calendar_golden
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

TASK_SPEC_COLUMN = "task_spec"
TASK_SHA256_COLUMN = "task_sha256"
LOCATOR_COLUMN = "path"


def convert(row: RawRow, _context=None) -> NormalizedTask:
    """One canonical calendar row: verify its hash, refuse a placeholder grader, retarget identity."""
    serialized = row.data[TASK_SPEC_COLUMN]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get(LOCATOR_COLUMN)!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    recorded = row.data[TASK_SHA256_COLUMN]
    if digest != recorded:
        raise ValueError(f"row {row.data[LOCATOR_COLUMN]!r} differs from its recorded content hash {recorded}")
    original = TaskSpec.model_validate_json(serialized)
    if isinstance(original.grader, NoGrader):
        raise ValueError(f"taskspec repair requires an executable grader: {original.id}")
    repaired, changes = retarget_row_identity(original, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=calendar_golden),
)
