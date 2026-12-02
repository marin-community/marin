# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove shell tasks graded against captures from the pinned actor image."""

from dataclasses import replace
from functools import partial
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from pydantic import ValidationError
from taskcompendium.pipeline.inputs import ConversionContext, required_grader_environment
from taskcompendium.pipeline.models import (
    Controls,
    ImportFailureKind,
    ImportRejection,
    IntendedUse,
    NormalizedTask,
    RawRow,
)

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter, tasktrove_source
from experiments.post_training.task_curation.datasets.tasktrove.code import ANSWERABILITY_CRITERIA
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    DOCKERFILE,
    archive_requirements,
    archive_resource,
    unpack_task_binary,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import (
    solve_script,
    tasktrove_archive_task,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.nl2bash import (
    OUTPUT_PATH,
    REFERENCE_COLUMN,
    RuntimeReference,
    convert_nl2bash,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, process_rows
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

CONFIG = "DCAgent2__nl2bash-tasks-cleaned-oracle-v2"

NL2BASH_RUBRIC = f"""
{ANSWERABILITY_CRITERIA}
The public seed script must recreate the command's inputs. Flag unavailable tools or inputs.

Check whether the oracle follows the public request and whether all required changes to files are graded.
The capture comparison ignores record order, preserves their multiplicities and requires the declared file contents.

Try a literal minimal solution to the public request. A reference that requires unstated output is a mismatch.
"""


def decode_nl2bash_row(row: dict[str, Any], context: ConversionContext) -> dict[str, Any]:
    """Decode the unmodified source archive and keep its private qualification record."""
    return {**unpack_task_binary(row, context), REFERENCE_COLUMN: row.get(REFERENCE_COLUMN)}


def _convert_archive(
    row: RawRow, context: ConversionContext, *, reference: RuntimeReference
) -> NormalizedTask | ImportRejection:
    return tasktrove_archive_task(
        row,
        convert=partial(convert_nl2bash, path=row.data["path"], reference=reference),
        environment=archive_requirements(row.data),
        grader_environment=required_grader_environment(context),
        output_paths=(OUTPUT_PATH, *sorted(reference.file_sha256)),
    )


def convert_nl2bash_task(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Require a fresh reference tied to this archive and bind its actor image."""
    raw_reference = row.data.get(REFERENCE_COLUMN)
    if raw_reference is None:
        return ImportRejection(
            kind=ImportFailureKind.SOURCE_DEFECT,
            reason="missing_runtime_reference",
            detail="No qualified capture for this archive",
        )
    try:
        reference = RuntimeReference.model_validate_json(raw_reference)
    except ValidationError:
        return ImportRejection(
            kind=ImportFailureKind.SOURCE_DEFECT, reason="invalid_runtime_reference", detail="Invalid capture record"
        )
    if reference.archive_sha256 != row.data["archive_sha256"]:
        return ImportRejection(
            kind=ImportFailureKind.SOURCE_DEFECT,
            reason="invalid_runtime_reference",
            detail="The capture was generated from a different archive",
        )
    converted = TaskTroveConverter(CONFIG, partial(_convert_archive, reference=reference))(row, context)
    if isinstance(converted, ImportRejection):
        return converted
    assert isinstance(converted, NormalizedTask)
    task = converted.task
    worker = tuple(
        archive_resource(row.data, resource.path).model_copy(update={"mtime_ns": None})
        for resource in task.resources.worker
    )
    # Harbor treats a private source Dockerfile as a request to rebuild the actor.
    oracle = tuple(resource for resource in task.resources.oracle if resource.path != DOCKERFILE)
    # The qualification image has the archive's setup commands baked in.
    environment = task.environment_requirements.model_copy(
        update={"docker_image": reference.image, "setup_commands": ()}
    )
    return replace(
        converted,
        task=task.model_copy(
            update={
                "environment_requirements": environment,
                "resources": task.resources.model_copy(update={"worker": worker, "oracle": oracle}),
            }
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=CONFIG,
                upstream_name="DCAgent2/nl2bash-tasks-cleaned-oracle-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="shell-cmd",
                tags=("agentic", "multi-turn", "language:bash", EXCLUDED_TAG),
                notes="The upstream release lacks runtime references. Convert a qualified replacement to admit tasks.",
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name="tasktrove-nl2bash",
                source=replace(tasktrove_source(CONFIG), decode=decode_nl2bash_row),
                convert=convert_nl2bash_task,
                version="4",
                intended_use=IntendedUse.TRAIN,
                rubric=NL2BASH_RUBRIC,
                controls=Controls(golden=solve_script),
                grader=GRADER_PACKAGES,
            ),
        )
    ]
