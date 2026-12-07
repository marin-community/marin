# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned nl2bash repaired cohort with the campaign's own controls.

The repaired cohort's tasks already carry their baked actor image and the campaign's
own ``solution/solve.sh`` oracle, but their verifyit graders freeze a recorded package
lock as the grader environment: image backends (the drift receipts' Daytona control
attempts) refuse it, so the physical oracle/noop pairs never produced two conclusive
graded outcomes. The shared repair verifies each row's recorded hash, rebinds the
grader environment to the campaign's own ``GRADER_PACKAGES`` as built in-region, and
retargets the row identity. The campaign's own ``EXECUTABLE_CONTROLS`` (the archived
``solve.sh`` oracle command) stay declared, so the re-verification packet carries the
oracle delivery contract.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    repair_canonical_row,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned release row: verify its hash, rebind the grader environment, retarget identity."""
    repaired, changes = repair_canonical_row(row, context, grader_type=VerifyitGrader, locator_column="task_id")
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=EXECUTABLE_CONTROLS,
)
