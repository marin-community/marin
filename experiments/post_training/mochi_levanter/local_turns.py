# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Training-only ShellSim file lookups paired with single-turn Snowball controls."""

import hashlib
import random
from collections.abc import Iterable, Iterator
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.strata import TaskStrata
from marin.execution.lazy import OUT, ArtifactStep, apply
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.validation import task_machine_reason
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    PlainText,
    ResourceGroups,
    ShellToolBinding,
    Source,
    TaskSpec,
    TextMessage,
    grades_in_process,
)
from taskcompendium.pipeline.sampling import seeded_order, seeded_sample
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import ExactSpec

from experiments.post_training.rl_compose import selection_artifact
from experiments.post_training.task_curation.datasets.protocol_probes import (
    COMMAND_TOOL,
    PROBE_DATASET,
    TASK_ENVIRONMENT,
)
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    _panel_keys,
    _parquet_rows,
)
from experiments.post_training.task_sets import task_set_ref

_DATASET = "mochi-training-file-lookup"
_FIELDS = ("amber", "indigo", "sage", "coral")
_CODE_LENGTHS = (4, 6, 8, 10, 12)
_TASKS_PER_FAMILY = 512
_SEED = 20261213


def lookup_task(index: int) -> TaskSpec:
    """Read the order and record files, then extract a code in the requested order."""
    task_id = f"{_DATASET}-pick-{index:04d}"
    digest = hashlib.sha256(task_id.encode()).hexdigest()
    pointer = f"orders/{index:04d}.txt"
    record = f"records/{digest[:12]}.txt"
    fields = {name: digest[start : start + 12] for name, start in zip(_FIELDS, range(12, 60, 12), strict=True)}
    target = _FIELDS[index % len(_FIELDS)]
    # Direct field copies saturate the group reward. Vary the number of requested characters
    # while preserving the same two tool calls and deterministic exact-match grading.
    size = _CODE_LENGTHS[index % len(_CODE_LENGTHS)]
    value = fields[target]
    positions = random.Random(task_id).sample(range(1, len(value) + 1), size)
    code = "".join(value[p - 1] for p in positions)
    instruction = (
        f"Find the {target} code for order {index:04d}. First use run_command to read /{pointer} with cat. "
        "It contains the path to the order record. Then use run_command again to read that file. "
        f"Take the characters of the {target} field at positions {', '.join(map(str, positions))}. "
        f"Count from 1 at the leftmost character of the value after the equals sign. "
        f"Join the characters in the listed order. Reply with only the {size}-character code."
    )
    contents = "".join(f"{key}={value}\n" for key, value in fields.items())
    return TaskSpec(
        id=task_id,
        source=Source(dataset=_DATASET, revision="2", row=str(index), importer_revision="2"),
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        tags=("agentic",),
        environment_requirements=TASK_ENVIRONMENT,
        interaction_tools=(COMMAND_TOOL,),
        tool_bindings={COMMAND_TOOL.name: ShellToolBinding(command_parameter="command")},
        resources=ResourceGroups(
            worker=(inline_resource(pointer, f"/{record}\n".encode()), inline_resource(record, contents.encode()))
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec((code,))).grader,
    )


def _training_rows(
    train: Iterable[dict[str, Any]], heldout: Iterable[TaskSpec], *, count: int, seed: int
) -> Iterator[dict[str, Any]]:
    # Apply the same ID, context and normalized user-statement exclusions as the canonical panels.
    excluded = {key for task in heldout for key in _panel_keys(task).exclusion}
    strata = TaskStrata(family="agentic", source=_DATASET, agentic=True, topic="file_lookup")
    for index in range(count):
        task = lookup_task(index)
        keys = _panel_keys(task).exclusion
        if not excluded.isdisjoint(keys):
            raise ValueError(f"Training lookup overlaps a reserved task: {task.id}")
        excluded.update(keys)
        yield {TASK_SPEC_COLUMN: task.model_dump_json(), **strata.model_dump()}

    def controls():
        for row in train:
            task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
            if (
                not row["agentic"]
                and "agentic" not in task.tags
                and task.source.dataset != PROBE_DATASET
                and not task.interaction_tools
                and grades_in_process(task.grader)
                and task_machine_reason(task) is None
                and excluded.isdisjoint(_panel_keys(task).exclusion)
            ):
                yield task.id, row

    population, sample = seeded_sample(controls(), size=count, key=lambda item: seeded_order(item[0], seed))
    if population < count:
        raise ValueError(f"Need {count} single-turn Snowball controls, found {population}")
    for _, row in sample:
        yield {**row, "family": "nonagentic"}


def _prepare(*, snowball: str, evaluation: str, output: str, count: int, seed: int) -> None:
    train = _parquet_rows(StoragePath(snowball) / TRAIN_FILENAME, *TASK_SCHEMA.names)
    heldout = (
        TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
        for panel in (snowball, evaluation)
        for row in _parquet_rows(StoragePath(panel) / FULL_VALIDATION_FILENAME, TASK_SPEC_COLUMN)
    )
    rows = _training_rows(train, heldout, count=count, seed=seed)
    table = pa.Table.from_pylist(list(rows), schema=TASK_SCHEMA)
    destination = StoragePath(output)
    destination.mkdirs()
    with (destination / TRAIN_FILENAME).open("wb") as stream:
        pq.write_table(table, stream)


def local_turns_step(version: str) -> ArtifactStep:
    """Bind the study's mixed workload to the locked training and evaluation task sets."""
    return apply(
        "rl/mochi-levanter/local-turns",
        _prepare,
        version=version,
        snowball=selection_artifact(task_set_ref("snowball-100k")),
        evaluation=selection_artifact(task_set_ref("eval-lite", "eval_lite")),
        output=OUT,
        count=_TASKS_PER_FAMILY,
        seed=_SEED,
    )
