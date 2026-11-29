# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned tasktrove-math QA cohorts with the campaigns' own controls.

The canonical task-spec releases verify each row against its recorded content hash and
keep every task contract; the ingestion identity change is the derived row id and
locator. The drifted re-verification packets failed because their repair bindings
declared no controls, leaving the reply-graded tasks without an oracle delivery
contract: these campaigns' own golden controls (the archived ``solve.sh`` oracle, or
the typed reference in a box) are what the packets must carry, so the binding declares
the campaigns' own ``MATH_CONTROLS``.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import SourceFormat

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.math import MATH_CONTROLS
from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import convert
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=MATH_CONTROLS,
)
