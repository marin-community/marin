# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned ARC-AGI python-inductive TaskTrove upstream at its declared pin.

The sealed census excluded the source on its 2026-11-16 static audit: every task read
``task_spec_shared_executor_required`` and ``grading_environment_mismatch`` because the
census-day grading-environment classifier treated a ``ScriptGrader`` with
``answer_path=None`` and declared output paths as an opaque workspace (SHARED) verifier.
That clause is gone (narrowed to native verifiers): the same published specs now assess
``separate``/``matched`` with zero static blockers, and the Daytona ``host_image_required``
claim describes the retained publication's packages-lock actor environment, not the
campaign conversion. The repair replays the campaign's own conversion over the pinned
TaskTrove upstream — the NVARC scorer, its golden transform control and the grader
packages stay exactly the campaign's declarations — and records the ingestion identity
change, so the exclusion's stale census evidence is re-measured under current code.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.arc.arc import (
    TASKTROVE_CONTROLS,
    convert_tasktrove_inductive,
)
from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import unpack_task_binary
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """One pinned TaskTrove row through the campaign's own ARC-AGI inductive conversion."""
    decoded = unpack_task_binary(dict(row.data), context)
    parent = convert_tasktrove_inductive(RawRow(row.id, row.source, decoded), context)
    if isinstance(parent, ImportRejection):
        return parent
    task = parent.task if isinstance(parent, NormalizedTask) else parent
    repaired, identity = retarget_row_identity(task, row)
    return NormalizedTask(repaired, identity)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=TASKTROVE_CONTROLS,
)
