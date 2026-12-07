# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify pinned harbor-cohort TaskSpec releases without inventing grader changes.

The Atlas taskspec re-pin releases (protocol ``harbor-cohort-taskspec-v1``) publish the
converted executable TaskSpec population of a native Harbor cohort. The repair keeps
every task contract byte-identical: it verifies each row against its recorded content
hash, requires the executable grader the conversion produced, and records the ingestion
identity change (the derived row id and locator replace the release's original task id
and source). These populations carry no oracle resources and the conversion derives no
golden reference, so the controls stage runs the documented no-oracle control per task
and static retention records the population's No Oracle filtration.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

TASK_SPEC_COLUMN = "task_spec"
TASK_SHA256_COLUMN = "task_sha256"
LOCATOR_COLUMN = "path"


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask:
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
    # No oracle resources and no derived reference: the controls stage runs the
    # documented no-oracle control and static retention records the filtration.
    controls=Controls(),
)
