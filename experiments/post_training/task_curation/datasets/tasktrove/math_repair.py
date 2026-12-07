# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned tasktrove-math QA cohorts with the campaigns' own controls.

The canonical task-spec releases verify each row against its recorded content hash and
keep every task contract. The drifted re-verification packets failed because their
repair bindings declared no controls, leaving the reply-graded tasks without an oracle
delivery contract: the binding declares the campaigns' own ``MATH_CONTROLS`` (the
archived ``solve.sh`` oracle, or the typed reference in a box). The frozen grader
environments carry only recorded package locks — the math cohorts' locks even point at
the original QA host's local paths — so the shared repair rebinds each grader
environment to the campaigns' own ``GRADER_PACKAGES`` as built in-region.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.math import MATH_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    repair_canonical_row,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned release row: verify its hash, rebind the grader environment, retarget identity."""
    repaired, changes = repair_canonical_row(row, context, grader_type=VerifyitGrader)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=MATH_CONTROLS,
)
