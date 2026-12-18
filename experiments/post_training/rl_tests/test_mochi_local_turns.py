# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import re
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.strata import TaskStrata
from marin.execution.lazy import StepContext
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.test_support import (
    ReplayModel,
    arithmetic_task,
    engine,
    machine_runtime,
    rollout_spec,
    tool_call,
    tool_observations,
)
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend
from taskcompendium.models import ConversationInput, Source, TextMessage
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.mochi_levanter.local_turns import local_turns_step, lookup_task
from experiments.post_training.task_curation.datasets.protocol_probes import PROBE_DATASET, TASK_ENVIRONMENT
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
)
from experiments.post_training.task_sets import task_set_ref


@pytest.mark.parametrize("answer_field,reward", [("indigo", 1.0), ("amber", 0.0), ("copy", 0.0)])
def test_local_lookup_uses_two_shellsim_observations_and_grades_ordered_characters(answer_field, reward):
    task = lookup_task(17)
    pointer, record = task.resources.worker
    path = resource_bytes(pointer).decode().strip()
    contents = resource_bytes(record).decode()
    fields = dict(line.split("=") for line in contents.splitlines())
    prompt = task.context.model_dump_json()
    request = re.search(r"indigo field at positions ([\d, ]+)", prompt)
    assert request
    positions = [int(value) for value in request[1].split(", ")]
    answer = fields["indigo"] if answer_field == "copy" else "".join(fields[answer_field][p - 1] for p in positions)
    assert answer not in prompt
    model = ReplayModel(
        [
            tool_call("run_command", {"command": "cat /orders/0017.txt"}, call_id="order"),
            tool_call("run_command", {"command": f"cat {path}"}, call_id="record"),
            {"role": "assistant", "content": answer},
        ]
    )
    runner = engine(model, {Backend.SHELLSIM: ShellSimMachineFactory()})
    graded = asyncio.run(runner.run_task(rollout_spec(task, machine=machine_runtime())))
    first, second = tool_observations(graded)
    assert first["stdout"].strip() == path
    assert second["stdout"] == contents
    assert graded.grade.reward == reward


def _control(index, *, statement=None, dataset="arithmetic", **kwargs):
    text = statement or f"What is {index} plus {12 - index}?"
    task = arithmetic_task(
        id=f"control-{index}",
        source=Source(dataset=dataset, revision="1", row=str(index), importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=text),)),
        **kwargs,
    )
    return {TASK_SPEC_COLUMN: task.model_dump_json(), **TaskStrata(source=dataset, family="math").model_dump()}


def _write(path, rows):
    with path.open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows, schema=TASK_SCHEMA), stream)


def test_local_turns_step_excludes_heldout_ids_prompts_probes_and_machine_tasks():
    step = local_turns_step("2026.12.13.1")
    root = StoragePath("memory://mochi-training-file-lookup")
    output = step.path(prefix=str(root))
    config = step.build_config(StepContext.for_run(output, str(root), deps=step.deps))
    snowball, evaluation = root / "snowball", root / "evaluation"
    assert config["snowball"].endswith(task_set_ref("snowball-100k").replace("@", "/"))
    assert config["evaluation"].endswith(task_set_ref("eval-lite", "eval_lite").replace("@", "/"))
    config.update(snowball=str(snowball), evaluation=str(evaluation))
    _write(snowball / FULL_VALIDATION_FILENAME, [_control(-1, statement="Other text, identical ID")])
    _write(evaluation / FULL_VALIDATION_FILENAME, [_control(-5, statement="What is  -2  plus 14?")])
    controls = [_control(i) for i in range(512)]
    rows = [
        *controls,
        _control(-1),
        _control(-2),
        _control(-3, dataset=PROBE_DATASET),
        _control(-4, environment_requirements=TASK_ENVIRONMENT),
    ]

    def build(source_rows):
        _write(snowball / TRAIN_FILENAME, source_rows)
        step.run(config)
        with (StoragePath(output) / TRAIN_FILENAME).open("rb") as stream:
            table = pq.ParquetFile(stream).read()
        assert table.schema == TASK_SCHEMA
        return table.to_pylist()

    packed = build(rows)
    assert packed == build(rows[::-1])
    assert Counter(row["family"] for row in packed) == {"agentic": 512, "nonagentic": 512}
    assert len({json.loads(row[TASK_SPEC_COLUMN])["id"] for row in packed}) == 1024
    assert {row[TASK_SPEC_COLUMN] for row in packed if not row["agentic"]} == {row[TASK_SPEC_COLUMN] for row in controls}
