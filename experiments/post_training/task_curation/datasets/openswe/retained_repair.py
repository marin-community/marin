# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the admitted openswe_oss retained pin after the census-safety re-derivation.

The retained release is the admitted population itself: the corpus oracle
qualification's keep partition with its repaired graders, published by the
maintained repair whose measured qualification admitted the source (4cfe312e12).
The 2026-11-30 census-safety gate (95e4ffe65e) re-derived the source Excluded
from that census's backend measurement — the census path refuses unresolved
Docker build contexts, while the Daytona EVAL account's declarative builds ran
the same rows' per-task Dockerfiles (rulings 3bea588213, e65951cb07). The
readmission binds a passing declarative acceptance run as the config's
``acceptance_evidence``, so the census classifies safe-with-zero-snapshots and
the landing's sealed admission retires the backend claim.

This converter keeps the admitted population's contracts: each row verifies
against its recorded content hash, requires the executable grader the corpus
qualification verified, and retargets the derived row identity onto the pinned
Atlas input. Every other field is byte-identical to the retained row — the
conversion claims no new contract. The golden control is the reference solution
the gate's own oracle arm ran; the noop control proves the grader fails closed.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, OracleCommand, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

TASK_SPEC_COLUMN = "task_spec"
TASK_SHA256_COLUMN = "task_sha256"
LOCATOR_COLUMN = "path"

GOLDEN_COMMAND = "bash /solution/solve.sh"
"""The oracle arm the corpus qualification's gate ran on every qualified row."""


def golden(task: TaskSpec) -> OracleCommand:
    """The oracle control: the reference solution the gate's own oracle arm ran."""
    return OracleCommand(GOLDEN_COMMAND)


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
    controls=Controls(golden=golden),
)
