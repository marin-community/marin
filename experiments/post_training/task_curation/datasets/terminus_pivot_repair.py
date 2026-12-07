# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned Terminal-Pivot oracle release with an executable grader environment.

The frozen reply tasks grade through a script grader whose environment carries only a
recorded package lock — no registry image and no build context — so image backends (the
drift receipts' control attempts, and the Daytona machines the source trains on) refuse
it. The shared repair verifies each row's recorded hash, rebinds the grader environment
to the campaigns' own ``TERMINUS_GRADER_PACKAGES`` as built in-region by the maintained
pipeline (the same declared packages, resolved to a digest-pinned image, so
``lock_satisfied_by_image`` binds on every backend), and retargets the row identity. The
reply tasks' undeclared actor machine stays as shipped — the original oracle runs in the
grader's own workspace — and the campaigns' own golden controls (the reference-answer
oracle command) stay declared, so the re-verification packet carries the oracle delivery
contract the drifted bindings lacked.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import ScriptGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import TERMINUS_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.terminus_pivot import CONTROLS as TERMINUS_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    repair_canonical_row,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned release row: verify its hash, rebind the grader environment, retarget identity."""
    repaired, changes = repair_canonical_row(row, context, grader_type=ScriptGrader)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=TERMINUS_GRADER_PACKAGES,
    controls=TERMINUS_CONTROLS,
)
