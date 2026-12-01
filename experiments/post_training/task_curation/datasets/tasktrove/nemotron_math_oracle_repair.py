# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The nemotron-math-oracle-v2 repair binding over its pinned TaskTrove upstream.

The source declares the licensed TaskTrove upstream as its dataset pin, and its
population is the math family's own conversion of that pin's raw ``task_binary``
rows (the archived packages behind the oracle-filtered reference). The repair
re-derives the population at the pin through the maintained family conversion —
unpack the archived task, run the family's ``convert_tasktrove_math`` converter,
retarget the derived row identity — and declares the math family's golden
controls, so an oracle-bearing task runs its ``solution/solve.sh`` reference
control and a task without one submits its typed expected answer in a box. The
declared rejections are the reviewed census: the 353 rows whose typed reference
math-verify cannot parse.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import unpack_task_binary
from experiments.post_training.task_curation.datasets.tasktrove.math import MATH_CONTROLS, SOURCES
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

CONFIG = "SankalpKJ__nemotron-math-oracle-filtered-v2"
EXPECTED_REJECTIONS = {"unsupported:unparsable_reference": 353}


def _math_source():
    return next(source for source in SOURCES if source.config == CONFIG)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """One raw TaskTrove row through the math family's oracle-filtered conversion.

    The family converter rejects rows its own checks rule out (``ImportRejection``);
    the rejection propagates unchanged — a rejected row is a recorded conversion
    rejection, never a crash.
    """
    decoded = unpack_task_binary(dict(row.data), context)
    converted = TaskTroveConverter(CONFIG, _math_source().convert)(RawRow(row.id, row.source, decoded), context)
    if isinstance(converted, ImportRejection):
        return converted
    task = converted.task if isinstance(converted, NormalizedTask) else converted
    repaired, changes = retarget_row_identity(task, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=MATH_CONTROLS,
    expected_rejections=EXPECTED_REJECTIONS,
)
