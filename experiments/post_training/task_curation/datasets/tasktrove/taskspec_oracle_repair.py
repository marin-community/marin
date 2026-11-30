# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify pinned harbor-cohort TaskSpec releases whose TaskSpecs carry oracle resources.

The oracle-filter releases publish the converted executable TaskSpec population of a
native Harbor cohort filtered to its oracle-bearing tasks. The repair keeps every task
contract byte-identical — the same sha-verified conversion as the no-oracle taskspec
repair — and binds the task's own ``solution/solve.sh`` oracle as the golden control, so
the backend stage runs the documented reference control per sampled task instead of the
no-oracle control the no-oracle releases document.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import SourceFormat

from experiments.post_training.task_curation.datasets.tasktrove.python_tests import (
    PYTHON_TESTS_CONTROLS,
)
from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import convert
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=PYTHON_TESTS_CONTROLS,
)
