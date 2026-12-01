# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned competitive-coding rebuilt cohort with the campaign's controls.

The retained release publishes canonical ``task_spec``/``task_sha256`` rows — the
13,973-row conversion's exact-duplicate selection (13,969 kept) — each carrying a
``verifyit`` grader whose environment freezes a recorded package lock that image
backends refuse. The repair verifies each row's recorded hash, rebinds the grader
environment to the campaign's own ``COMPILER_GRADER_PACKAGES`` as built in-region,
and retargets the row identity. The pin is the post-review retained population: the
conversion's own reviewed outcomes (1,739 gold-leak refusals and one reviewed
defect) were refused before the release published, so the repair is the
canonical-row surface with zero rejections. The population carries archived
environment oracles rather than ``solution/solve.sh`` scripts, so the controls
stage runs the documented no-oracle control per task and static retention records
the population's No Oracle filtration.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import COMPILER_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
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
    grader=COMPILER_GRADER_PACKAGES,
    controls=EXECUTABLE_CONTROLS,
)
