# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned e2egit-v2 rebuilt cohort with the campaign's own controls.

The rebuilt cohort's rows are the published lowered envelopes: each carries a full
TaskSpec (a ``verifyit`` hidden-pytest grader whose environment freezes a recorded
package lock that image backends refuse) beside its machine shapes. The repair
unwraps the envelope through the pipeline's own cohort-carrier reader, rebinds the
grader environment to the campaign's own ``GRADER_PACKAGES`` as built in-region, and
retargets the row identity. The published cohort is already the post-review
population — the ten manually inspected source defects recorded in
``source_defects.py`` (restated in the pin's ``rejections.json``) were removed before
this release published — so the repair is the canonical-row surface with zero
rejections, keeping the unresolved-failure gate fully closed. The population carries
no executable oracle (the archived package files ride in the oracle resources as
evidence, not ``solution/solve.sh``), so the controls stage runs the documented
no-oracle control per task and static retention records the population's No Oracle
filtration.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow
from taskcompendium.pipeline.task_format import cohort_row_task

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.python_tests import PYTHON_TESTS_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    repair_canonical_row,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned envelope row: unwrap the published task, verify its recorded hash,
    rebind the grader environment, retarget identity."""
    task = cohort_row_task(row.data)
    if task is None:
        raise ValueError(f"row {row.data.get('path', '?')!r} carries no parsable TaskSpec")
    serialized = task.model_dump_json()
    inner = RawRow(
        row.id,
        row.source,
        {
            "path": row.data["path"],
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )
    repaired, changes = repair_canonical_row(inner, context, grader_type=VerifyitGrader)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=PYTHON_TESTS_CONTROLS,
)
