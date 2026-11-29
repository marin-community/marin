# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned CodeContests TaskSpecs without inventing grader changes.

The exclusion claim calls for QA of the existing converter-v4 output. The repair
replays the campaign's own conversion over its pinned TaskTrove upstream, keeps
every task contract, and records the ingestion identity change. The environment's
dependency pins are owned by the image bake, and the executable grader is the
campaign conversion's own product.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter
from experiments.post_training.task_curation.datasets.tasktrove.code import (
    EXECUTABLE_CONTROLS,
    convert_code_contests_task,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import unpack_task_binary
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

CODE_CONTESTS_CONFIG = "DCAgent__code-contests-noblock"


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """One pinned TaskTrove row through the campaign's own converter-v4 conversion."""
    decoded = unpack_task_binary(dict(row.data), context)
    parent = TaskTroveConverter(CODE_CONTESTS_CONFIG, convert_code_contests_task)(
        RawRow(row.id, row.source, decoded), context
    )
    if isinstance(parent, ImportRejection):
        return parent
    task = parent.task if isinstance(parent, NormalizedTask) else parent
    repaired, changes = retarget_row_identity(task, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=EXECUTABLE_CONTROLS,
)
