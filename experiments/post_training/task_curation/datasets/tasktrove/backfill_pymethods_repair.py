# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pymethods2test-large backfill repair binding over its pinned TaskTrove upstream."""

from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import SourceFormat

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.backfill_repair import (
    convert_backfill_row,
)
from experiments.post_training.task_curation.datasets.tasktrove.python_tests import (
    PYTHON_TESTS_CONTROLS,
    SOURCES,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

_PARENT = SOURCES["pymethods_large"]
INGEST_CONVERTER = RowConverterBinding(
    convert=lambda row, context: convert_backfill_row(_PARENT.config, _PARENT.convert, row, context),
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=PYTHON_TESTS_CONTROLS,
)
