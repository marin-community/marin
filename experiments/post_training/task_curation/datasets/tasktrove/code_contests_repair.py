# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned CodeContests TaskSpecs without inventing grader changes.

The exclusion claim calls for QA of the existing converter-v4 output. The repair
retains every task contract and records the ingestion identity change. Actual
backend/oracle qualification must still verify the environment's dependency pins.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, OracleCommand, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask:
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    if isinstance(original.grader, NoGrader):
        raise ValueError("CodeContests repair requires an executable grader")
    environments = (original.environment_requirements, original.grader.environment)
    for environment in environments:
        if environment is not None and any(
            "pip" in command and "--require-hashes" not in command for command in environment.setup_commands
        ):
            raise ValueError("CodeContests repair requires hashed dependency locks before oracle qualification")
    repaired, changes = retarget_row_identity(original, row)
    return NormalizedTask(repaired, changes)


def golden(task: TaskSpec) -> OracleCommand | None:
    if any(resource.path == "solution/solve.sh" for resource in task.resources.oracle):
        return OracleCommand("bash /solution/solve.sh")
    return None


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=golden),
)
