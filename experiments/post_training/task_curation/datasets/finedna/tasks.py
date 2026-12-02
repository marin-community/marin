# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Callable, Mapping
from typing import Any

from finestore.rl.curation import TaskFormat
from taskcompendium.convert.script_grader import script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import TaskResource, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, Converter, RawRow, Reply
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.evalchemy.environments import BASIC_GRADER
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding


def graded_task(
    row: RawRow, context: ConversionContext, scorer: tuple[TaskResource, ...], reference: Mapping[str, Any]
) -> TaskSpec:
    """Package the conversation and its private scoring inputs."""
    events = tuple(TextMessage.model_validate(turn) for turn in row.data["prompt"])
    package = script_package(
        scorer,
        reference,
        environment=required_grader_environment(context),
        timeout=10.0,
        answer_path=DEFAULT_OUTPUT,
    )
    return conversation_task(row, events=events, package=package)


def grader_reference(task: TaskSpec) -> dict[str, Any]:
    contract = next(resource for resource in task.resources.verifier if resource.path == "config.json")
    return json.loads(resource_bytes(contract))


def reference_answer(task: TaskSpec) -> str:
    return grader_reference(task)["answer_text"]


def source_binding(
    group: str,
    convert: Converter,
    golden: Callable[[TaskSpec], Reply] | None = None,
    *,
    grader: Environment = BASIC_GRADER,
) -> RowConverterBinding:
    """Select one release group and grade its tasks in the declared script environment."""
    return RowConverterBinding(
        convert=convert,
        source_format=SourceFormat.PARQUET,
        task_format=TaskFormat.TASKSPEC,
        grader=grader,
        controls=Controls(golden=golden),
        select=lambda data, context: data["task_group"] == group,
    )
