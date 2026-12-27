# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage and grade Litmus rows through their declaration, for the Litmus tests."""

from pathlib import Path

from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.grade import grade
from verifyit.spec import LitmusSpec

from experiments.post_training.task_curation.datasets.litmus.tasks import convert


def litmus_row(extraction: dict) -> RawRow:
    data = {
        "agent_ref": {"name": "litmus_agent_agent"},
        "responses_create_params": {"input": [{"role": "user", "content": "Report the measured value as [[value]]."}]},
        "question_family": "tier1_rdkit",
        "question_license": "OpenMDW-1.1",
        **extraction,
        "expected_answer": 5.0,
        "answer_type": "float",
        "match": {"rule": "abs_window", "abs_tol": 0.2},
    }
    return RawRow("test-row", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def litmus_context() -> ConversionContext:
    return ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )


def staged_litmus(extraction: dict, tmp_path: Path, *, row: RawRow | None = None) -> tuple[TaskSpec, Path, Path]:
    """Convert one row and stage its verifier resources and workspace below ``tmp_path``."""
    result = convert(row if row is not None else litmus_row(extraction), litmus_context())
    assert isinstance(result, NormalizedTask)
    task = result.task
    tests = tmp_path / "tests"
    tests.mkdir()
    for resource in task.resources.verifier:
        target = tests / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(resource_bytes(resource))
    workspace = tmp_path / "app"
    workspace.mkdir()
    return task, tests, workspace


def graded_reward(task: TaskSpec, tests: Path, workspace: Path, answer: str) -> float:
    (workspace / "answer.txt").write_text(answer)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, LitmusSpec)
    assert isinstance(task.grader, VerifyitGrader)
    return grade(spec, tests, workspace).reward
