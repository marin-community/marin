# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned repaired OpenSWE TaskSpecs through the maintained repair flow.

The declaration's pinned release (taskspec-20261127b) carries the repaired graders;
the full-corpus oracle qualification (coordinator ruling 2026-11-28) decided every
population row's fate through the gate's own one-arm machinery. This converter
retains the qualified rows' task and grader contracts, refuses the gate-excluded
rows with the gate's own typed reason, and fails closed on any row the corpus run
never covered — only oracle-qualified rows admit.
"""

from functools import lru_cache

from finestore.rl.curation import TaskFormat
from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportFailureKind,
    ImportRejection,
    NormalizationChange,
    NormalizedTask,
    OracleCommand,
    RawRow,
)

from experiments.post_training.task_curation.datasets.openswe.release import load_gate_evidence
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

GATE_ROOT = "s3://marin-us-east-02a/marin/rl-data/inputs/openswe/corpus-qualification-20261128-v2/combined"
ID_PREFIX = "openswe-"


@lru_cache(maxsize=1)
def _gate():
    configure_coreweave_s3()
    return load_gate_evidence(GATE_ROOT)


def instance_id(row: RawRow, original: TaskSpec) -> str:
    """The corpus run's row key: the release's path column, the TaskSpec's source row, then the id suffix."""
    path = row.data.get("path")
    if isinstance(path, str) and path:
        return path
    if original.source.row:
        return original.source.row
    if original.id.startswith(ID_PREFIX):
        return original.id[len(ID_PREFIX) :]
    raise ValueError(f"cannot recover the corpus row key for task {original.id}")


def _rejection(reason: str, detail: str) -> ImportRejection:
    # The gate's verdicts are demonstrated source defects: the row's environment
    # failed to build or its grader failed its own oracle under measurement.
    return ImportRejection(kind=ImportFailureKind.SOURCE_DEFECT, reason=reason, detail=detail)


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    key = instance_id(row, original)
    gate = _gate()
    record = gate.excluded.get(key)
    if record is not None:
        reason = record.get("exclusion_reason") or "untyped"
        return _rejection(
            f"fidelity_gate_{reason}",
            f"the corpus oracle qualification excluded this row: {record.get('exclusion_detail') or reason}",
        )
    if key not in gate.qualified:
        return _rejection(
            "fidelity_gate_unsampled",
            "the corpus oracle qualification produced no verdict for this row; only oracle-qualified rows admit",
        )
    repaired = original.model_copy(update={"id": row.id, "source": row.source})
    changes = tuple(
        NormalizationChange(
            field=name,
            reason="Requalification at the pinned Atlas input through the maintained repair workflow",
            original=before,
            replacement=after,
        )
        for name, before, after in (
            ("id", original.id, repaired.id),
            ("source", original.source.model_dump_json(), repaired.source.model_dump_json()),
        )
        if before != after
    )
    return NormalizedTask(repaired, changes)


def golden(task: TaskSpec) -> OracleCommand:
    """The oracle control: the reference solution the gate's own oracle arm ran."""
    return OracleCommand("bash /solution/solve.sh")


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=golden),
)
