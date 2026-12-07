# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the identity-repaired identity-following-v4 release at its sealed pin.

The repaired release (rule identity-repair-20261123-v2) already carries the full
population as canonical TaskSpecs — every row embeds the repaired identity
contract: the prompt, the rubric and the archived judge configuration attribute
Marin to Stanford and Open Athena, never NVIDIA. The rows are judge-graded
(VerifyitGrader whose verifier is the archived judge spec) with no oracle
solutions anywhere in the population, so the grader's fail-closed proof is the
noop (empty-submission) control the backend runs through the served judge
substitute — no golden control exists to declare, and none is required. The
repair verifies each row's recorded content hash and retargets the derived row
identity onto the pinned Atlas input, the same binding the sibling nemotron-gym
repairs use.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SHA256_COLUMN,
    TASK_SPEC_COLUMN,
    RowConverterBinding,
    retarget_row_identity,
)

LOCATOR_COLUMN = "path"


def convert(row: RawRow, _context=None) -> NormalizedTask:
    """One identity-repaired row: verify its hash, refuse a placeholder grader, retarget identity."""
    serialized = row.data[TASK_SPEC_COLUMN]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get(LOCATOR_COLUMN)!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    recorded = row.data[TASK_SHA256_COLUMN]
    if digest != recorded:
        raise ValueError(f"row {row.data[LOCATOR_COLUMN]!r} differs from its recorded content hash {recorded}")
    original = TaskSpec.model_validate_json(serialized)
    if isinstance(original.grader, NoGrader):
        raise ValueError(f"taskspec repair requires an executable grader: {original.id}")
    repaired, changes = retarget_row_identity(original, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    # Every row grades through the archived judge spec; the population carries no
    # oracle solutions, so the fail-closed proof is the noop control the backend
    # runs through the served judge connection (the static-retention ruling).
    controls=Controls(),
)
