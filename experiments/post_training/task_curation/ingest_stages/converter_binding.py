# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The reviewed converter module supplies format and grader-environment policy."""

from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import Controls, Converter, NormalizationChange, RawRow

from experiments.post_training.task_curation.environment import Environment


@dataclass(frozen=True)
class RowConverterBinding:
    convert: Converter
    source_format: SourceFormat
    task_format: TaskFormat
    grader: Environment | None
    controls: Controls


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
