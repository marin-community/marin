# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.grade import grade
from verifyit.spec import LitmusSpec

from experiments.post_training.task_curation.datasets.litmus.tasks import convert, golden


def litmus_row(extraction: dict) -> RawRow:
    data = {
        "agent_ref": {"name": "litmus_agent_agent"},
        "responses_create_params": {"input": [{"role": "user", "content": "Report the measured value as [[value]]."}]},
        "question_family": "tier5_admet_direct",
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


def staged_litmus(extraction: dict, tmp_path: Path) -> tuple[TaskSpec, Path, Path]:
    """Convert one row and stage its verifier resources and workspace below ``tmp_path``."""
    result = convert(litmus_row(extraction), litmus_context())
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


def test_litmus_scores_the_last_formatted_answer_with_the_rows_tolerance(tmp_path: Path):
    task, tests, workspace = staged_litmus({"output_regex": r"\[\[([-\d.]+)\]\]"}, tmp_path)
    assert graded_reward(task, tests, workspace, "[[0]] corrected to [[5.1]]") == 1.0
    assert graded_reward(task, tests, workspace, "[[5.1]] corrected to [[0]]") == 0.0
    assert graded_reward(task, tests, workspace, "5.0") == 0.0
    reply = golden(task)
    assert reply.event.content == "[[5.0]]"
    assert graded_reward(task, tests, workspace, reply.event.content) == 1.0


@pytest.mark.parametrize(
    ("extraction", "expected_text"),
    [
        ({"answer_format": "fmt_13"}, "<5.0>"),
        ({"answer_format": "fmt_15"}, "<final_answer>5.0</final_answer>"),
        ({"output_regex": r"<?Answer:\s*\*{0,2}([-\d.]+)"}, "(Answer: 5.0)"),
    ],
)
def test_litmus_golden_renders_only_the_wrapper_its_contract_reads(extraction: dict, expected_text: str, tmp_path: Path):
    task, tests, workspace = staged_litmus(extraction, tmp_path)
    reply = golden(task)
    assert reply.event.content == expected_text
    assert graded_reward(task, tests, workspace, reply.event.content) == 1.0


def test_litmus_stages_only_the_row_contract_as_verifier_resources(tmp_path: Path):
    task, tests, _ = staged_litmus({"output_regex": r"\[\[([-\d.]+)\]\]"}, tmp_path)
    assert [resource.path for resource in task.resources.verifier] == ["contract.json"]
    assert (tests / "contract.json").is_file()
    assert not (tests / "scorers").exists()
