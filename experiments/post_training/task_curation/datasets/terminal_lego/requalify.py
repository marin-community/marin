# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the repaired Terminal-Lego (Lego-X) pin's changed-bytes rows through the graph's own controls.

The requalification's defect (``changed-bytes-controls``) scopes the population to the
pinned release's ``heredoc_repaired`` rows — the rows whose bytes changed in the repair
and whose outcomes verify only through fresh oracle/noop control pairs. This module
carries those rows' ids as pinned constants (the release is immutable; the test suite
asserts the constants against the pinned ``identity-inventory.jsonl``), selects exactly
those rows from the staged release, and keeps every task contract verbatim: the pinned
images, graders and oracle files are the release's own. The golden control runs the
task's ``solution/solve.sh`` through the maintained ``OracleCommand`` machinery; the
noop tier is the graph's empty-submission control.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

REPOSITORY = "open-athena/terminal-lego-root-delivery-qualified-20261122-b-repaired-20261127-v4"
REVISION = "a627d7a161f4510429476311388457b6c752969f"

HEREDOC_REPAIRED_IDS = frozenset(
    {
        "lego-x-terminal-lego-15k-f45b137f66821ef8b4e31c4c56229a447300d3fb84c129a6266589be27005c3d",
        "lego-x-terminal-lego-15k-fdd4f8f82f93718e2a22584062ed3bcbfe29d25a0bc1d9dc55bd7434435a5911",
        "lego-x-terminal-lego-15k-febffa7a3d56326f991a7d0cbb86b7135bdd5721cf07da24b4f073507bd04fb7",
    }
)


def _select(row: RawRow, context: ConversionContext) -> bool:
    """Select exactly the pinned release's changed-bytes rows."""
    return row.id in HEREDOC_REPAIRED_IDS


def _convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned TaskSpec row through verbatim requalification."""
    task = TaskSpec.model_validate_json(row.data["task_spec"])
    if task.id != row.id:
        raise ValueError(f"the staged row's id differs from its TaskSpec: {row.id} vs {task.id}")
    normalized, changes = retarget_row_identity(task, row)
    return NormalizedTask(normalized, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=_convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
    select=_select,
)
