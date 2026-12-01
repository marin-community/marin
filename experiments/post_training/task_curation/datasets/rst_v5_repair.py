# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert the retained RST release (the second-order repair).

The first repair landed its retained release (coordinator rulings ``cce1a071``
for the route, 2026-12-01 for the second-order continuation): every actor and
grader environment is pinned to its v5 manifest-list image digest, the heredoc
lineage receipts ride the rows, and the ruled port-3000 rows left at that
release's publication as typed plan drops. Its sealed census measured the
declared registry identities plain, so the source derives Excluded with a
``no-supported-backend`` claim; the classification machinery (ruling 2026-11-30
option a, ruling 2026-11-25 13:00 EST) now classifies the retained census
through the passing acceptance run.

This converter stages the retained release itself: every row is already
digest-pinned, so the conversion passes the row's bytes through unchanged and
retargets only the derived identity (the id hashes the converting tip). A
docker_build row is not this release's input and refuses; a row with neither
pin refuses; the census measures the declared registry identities and the
acceptance-evidence classification supersedes them.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One retained row through unchanged, its derived identity retargeted."""
    task = TaskSpec.model_validate_json(row.data["task_spec"])
    if task.id != row.data["id"]:
        raise ValueError(f"the staged row's id differs from its TaskSpec: {row.data['id']} vs {task.id}")
    environment = task.environment_requirements
    grader = task.grader
    grader_environment = grader.environment if isinstance(grader, ScriptGrader) else None
    if environment.docker_build is not None or (
        grader_environment is not None and grader_environment.docker_build is not None
    ):
        raise ValueError(
            f"the retained row {task.id} declares a docker build context: the second-order repair "
            "stages the digest-pinned release, not a build-context release"
        )
    if environment.docker_image is None or (grader_environment is not None and grader_environment.docker_image is None):
        raise ValueError(
            f"the retained row {task.id} carries no registry image pin on an environment: the "
            "second-order repair stages the digest-pinned release"
        )
    repaired, changes = retarget_row_identity(task, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
)
