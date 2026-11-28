# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The requirement-backfill repair converters over their pinned TaskTrove upstream.

The two ``@backfilled-20261122`` variants declare the licensed TaskTrove upstream as
their dataset pin, and their population is the parent recipe's executable TaskSpecs
with the static requirement rules applied (policy revision ``harbor-v2-r3``, rule
revision 2). The repair re-derives that population at the pin through the maintained
parent conversion and the maintained backfill rules: decode the archived task, run
the parent's row converter, apply ``backfill_task``, and record every requirement
field the rules changed. The parent's own controls ride along, so an oracle-bearing
task runs the strict reference control through its ``solution/solve.sh``.
"""

from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import (
    Converter,
    ImportRejection,
    NormalizationChange,
    NormalizedTask,
    RawRow,
)
from taskcompendium.pipeline.requirements import BackfillPolicy, backfill_task

from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import unpack_task_binary
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    retarget_row_identity,
)

BACKFILL_POLICY = BackfillPolicy("harbor-v2-r3")
BACKFILL_REASON = "Requirement backfill harbor-v2-r3 (rule revision 2) at the pinned Atlas input"


def convert_backfill_row(
    config: str, convert: Converter, row: RawRow, context: ConversionContext
) -> NormalizedTask | ImportRejection:
    """One raw TaskTrove row through the parent conversion and the requirement backfill."""
    decoded = unpack_task_binary(dict(row.data), context)
    parent = TaskTroveConverter(config, convert)(RawRow(row.id, row.source, decoded), context)
    if isinstance(parent, ImportRejection):
        return parent
    task = parent.task if isinstance(parent, NormalizedTask) else parent
    result = backfill_task(task, BACKFILL_POLICY)
    repaired, _identity = retarget_row_identity(result.task, row)
    return NormalizedTask(repaired, _backfill_changes(task, repaired))


def _backfill_changes(before: TaskSpec, after: TaskSpec) -> tuple[NormalizationChange, ...]:
    """Record each requirement field the static rules changed, else nothing."""
    old_requirements, new_requirements = before.environment_requirements, after.environment_requirements
    old_labels, new_labels = before.labels, after.labels
    changes = []
    if old_requirements != new_requirements:
        added = sorted(set(new_requirements.capabilities) - set(old_requirements.capabilities))
        changes.append(
            NormalizationChange(
                field="environment_requirements",
                reason=BACKFILL_REASON,
                original="capabilities: " + ", ".join(sorted(old_requirements.capabilities)),
                replacement="capabilities: " + ", ".join(sorted(new_requirements.capabilities)) + f" (added {added})",
            )
        )
    if set(new_labels) - set(old_labels):
        changes.append(
            NormalizationChange(
                field="labels",
                reason=BACKFILL_REASON,
                original="labels: " + repr({key: old_labels.get(key) for key in sorted(new_labels)}),
                replacement="labels: " + repr({key: new_labels[key] for key in sorted(new_labels)}),
            )
        )
    return tuple(changes)
