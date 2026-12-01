# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned curriculum-easy rebuilt cohort with the campaign's own controls.

The rebuilt cohort's rows are the published lowered envelopes: each carries a full
TaskSpec (a ``verifyit`` hidden-pytest grader whose environment freezes a recorded
package lock that image backends refuse) beside its machine shapes. The repair
unwraps the envelope into its canonical repair row, rebinds the grader environment
to the campaign's own ``GRADER_PACKAGES`` as built in-region, and retargets the row
identity. The published cohort is already the post-review population — the reviewed
source defects recorded in ``source_defects.py`` were removed before this release
published — so the repair is the canonical-row surface with zero rejections,
keeping the unresolved-failure gate fully closed. The population carries no
executable oracle, so the controls stage runs the documented no-oracle control per
task and static retention records the population's No Oracle filtration.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.python_tests import PYTHON_TESTS_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    canonical_envelope_row,
    repair_canonical_row,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned envelope row: unwrap it, rebind the grader environment, retarget identity."""
    repaired, changes = repair_canonical_row(canonical_envelope_row(row), context, grader_type=VerifyitGrader)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=GRADER_PACKAGES,
    controls=PYTHON_TESTS_CONTROLS,
)
