# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The reviewed converter module supplies format and grader-environment policy."""

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol, cast

from finestore.rl.curation import TaskFormat
from taskcompendium.models import ScriptGrader, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, Converter, NormalizationChange, RawRow
from taskcompendium.pipeline.task_format import cohort_row_task

from experiments.post_training.task_curation.environment import Environment

TASK_SPEC_COLUMN = "task_spec"
TASK_SHA256_COLUMN = "task_sha256"

GRADER_REPAIR_REASON = (
    "The frozen grader environment carries only a recorded package lock; rebind the campaigns' own "
    "grader packages as the pipeline's built in-region image"
)


@dataclass(frozen=True)
class RowConverterBinding:
    convert: Converter
    source_format: SourceFormat
    task_format: TaskFormat
    grader: Environment | None
    controls: Controls
    select: Callable[[Any, ConversionContext], bool] | None = None
    """The source's population filter, applied to staged rows before conversion.

    Recipe sources select rows (a NuminaMath row must be a human-written statement and
    proof); the flow runs the same filter the recipe's select would, so unselected rows
    never enter the conversion census.
    """
    expected_rejections: Mapping[str, int] | None = None
    """The population-deriving repair's reviewed rejection census, or None.

    A repair that re-derives its population through a family converter inherits the
    family's own reviewed rejection set (rows the family rules out at conversion, the
    same checks admission runs). The declared census names each expected
    ``{kind}:{reason}`` key with its exact count; the repair conversion must reproduce
    it exactly — a missing key, a novel key or a different count refuses the stage.
    Fresh ingests and canonical-row repairs (no family rejection surface) leave this
    None, keeping the unresolved-failure gate fully closed.
    """


class ConverterModule(Protocol):
    INGEST_CONVERTER: RowConverterBinding


def load_converter(module: str) -> RowConverterBinding:
    """Load the explicit maintained binding; missing bindings have no fallback."""
    return cast(ConverterModule, import_module(module)).INGEST_CONVERTER


IDENTITY_REASON = "Requalification at the pinned Atlas input through the maintained repair workflow"


def retarget_row_identity(
    task: TaskSpec, row: RawRow, reason: str = IDENTITY_REASON
) -> tuple[TaskSpec, tuple[NormalizationChange, ...]]:
    """Bind the row's derived identity, recording every field the repair changed.

    A repair conversion retains the task's contracts; the derived row id and locator
    replace the published release's original task id and source as the ingestion
    identity, and each change is recorded on the normalized task.
    """
    repaired = task.model_copy(update={"id": row.id, "source": row.source})
    changes = tuple(
        NormalizationChange(field=name, reason=reason, original=before, replacement=after)
        for name, before, after in (
            ("id", task.id, repaired.id),
            ("source", task.source.model_dump_json(), repaired.source.model_dump_json()),
        )
        if before != after
    )
    return repaired, changes


def repair_canonical_row(
    row: RawRow,
    context: ConversionContext,
    *,
    grader_type: type[ScriptGrader] | type[VerifyitGrader],
    locator_column: str = "path",
) -> tuple[TaskSpec, tuple[NormalizationChange, ...]]:
    """One canonical task-spec release row for a grader-environment repair.

    The row's serialized TaskSpec verifies against its recorded content hash; the frozen
    grader environment — a recorded package lock that image backends refuse and that
    in-region workers often cannot read — rebinds to the pipeline's built grader image
    (the campaigns' own declared packages), and the derived row identity replaces the
    release's original task id and source.
    """
    serialized = row.data[TASK_SPEC_COLUMN]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get(locator_column)!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    recorded = row.data[TASK_SHA256_COLUMN]
    if digest != recorded:
        raise ValueError(f"row {row.data[locator_column]!r} differs from its recorded content hash {recorded}")
    original = TaskSpec.model_validate_json(serialized)
    grader = original.grader
    if not isinstance(grader, grader_type) or grader.environment is None:
        raise ValueError(f"{grader_type.__name__} repair requires the shipped grader and its environment")
    environment = required_grader_environment(context)
    repaired_task = original.model_copy(update={"grader": grader.model_copy(update={"environment": environment})})
    repaired, identity = retarget_row_identity(repaired_task, row)
    changes = (
        *identity,
        NormalizationChange(
            field="grader.environment",
            reason=GRADER_REPAIR_REASON,
            original=grader.environment.model_dump_json(),
            replacement=environment.model_dump_json(),
        ),
    )
    return repaired, changes


def canonical_envelope_row(row: RawRow) -> RawRow:
    """Unwrap one cohort-carrier envelope row into its canonical repair row.

    The lowered-envelope releases publish each task inside the cohort carrier's
    ``lowered_task_spec`` document; the canonical repair path reads the standard
    ``task_spec``/``task_sha256`` columns. The unwrapped task re-serializes and its
    digest re-records, so the repair's hash verification covers exactly the bytes
    the release published.
    """
    task = cohort_row_task(row.data)
    if task is None:
        raise ValueError(f"envelope row {row.data.get('path', '?')!r} carries no parsable TaskSpec")
    serialized = task.model_dump_json()
    return RawRow(
        row.id,
        row.source,
        {
            "path": row.data["path"],
            TASK_SPEC_COLUMN: serialized,
            TASK_SHA256_COLUMN: hashlib.sha256(serialized.encode()).hexdigest(),
        },
    )
