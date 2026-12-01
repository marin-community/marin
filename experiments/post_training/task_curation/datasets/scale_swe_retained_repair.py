# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the admitted-then-re-excluded Scale-SWE retained pin after the census-safety re-derivation.

The retained release is the repair-qualified population itself: the repair landed
its measured qualification (4c424ce53f) whose sealed declaration then derived
``Excluded`` from the static Daytona census — the census path counts declared
snapshot identities against the 10-snapshot budget (1,929 of 1,929 machine
slots, ``too_many_snapshots`` + ``unbuilt_image``), while the Daytona EVAL
account's declarative builds ran the same cohort's contexts through the
acceptance controls without named snapshots. The coordinator's 2026-12-01
snapshot-census ruling (a3b3285d2ef8): the controls-proven declarative
baked-image path governs, a snapshot budget is never an Excluded reason, and
the census classifies safe-with-zero-snapshots when the config names a passing
acceptance run. The readmission binds that run as the config's
``acceptance_evidence``, so the census classifies safe and the landing's sealed
admission retires the backend claim.

This converter keeps the retained population's contracts: each row verifies
against its recorded content hash, requires the executable grader the repair
qualification verified, and retargets the derived row identity onto the pinned
Atlas input. Every other field is byte-identical to the retained row — the
declared build contexts ride unchanged (the acceptance run builds and executes
them declaratively) and the conversion claims no new contract. The golden
control is the source's ``solution/solve.sh`` oracle, the same arm the repair's
backend-oracle stage ran; the noop control proves the grader fails closed.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

TASK_SPEC_COLUMN = "task_spec"
TASK_SHA256_COLUMN = "task_sha256"
LOCATOR_COLUMN = "path"


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask:
    serialized = row.data[TASK_SPEC_COLUMN]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get(LOCATOR_COLUMN)!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    recorded = row.data[TASK_SHA256_COLUMN]
    if digest != recorded:
        raise ValueError(f"row {row.data[LOCATOR_COLUMN]!r} differs from its recorded content hash {recorded}")
    original = TaskSpec.model_validate_json(serialized)
    if isinstance(original.grader, NoGrader):
        raise ValueError(f"the retained repair requires an executable grader: {original.id}")
    repaired, changes = retarget_row_identity(original, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
)
