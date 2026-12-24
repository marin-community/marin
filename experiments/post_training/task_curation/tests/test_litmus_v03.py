# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.grade import grade
from verifyit.spec import LitmusSpec

from experiments.post_training.task_curation.datasets.litmus.tasks import convert, golden
from experiments.post_training.task_curation.datasets.litmus_v03 import v03_row


def _row(task_config: dict, **overrides) -> RawRow:
    data = v03_row(
        {
            "uuid": "0eda31b3a6ea5259a85c49189fb2cbbc",
            "messages": [
                {
                    "role": "user",
                    "content": "Report the QED of this molecule as plain <Answer: value>.\n\nCCO\n",
                }
            ],
            "question_license": "CC-BY-SA-4.0",
            "question_family": "tier2_rdkit",
            "property": "qed",
            "method": "direct",
            "expected_answer": "0.5282712",
            "answer_type": "float",
            "metadata": '{"sources": [{"dataset": "chembl"}]}',
            "task_config": task_config,
            **overrides,
        }
    )
    return RawRow("test-row", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _context() -> ConversionContext:
    return ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )


def test_v03_row_flattens_task_config_into_the_nemo_request():
    row = v03_row(
        {
            "messages": [{"role": "user", "content": "question"}],
            "question_family": "tier2_rdkit",
            "task_config": '{"output_regex": "([-0-9.]+)", "match": {"rule": "abs_window", "abs_tol": 0.02}}',
        }
    )
    assert row["agent_ref"] == {"name": "litmus_agent_agent"}
    assert row["responses_create_params"]["input"] == [{"role": "user", "content": "question"}]
    assert row["output_regex"] == "([-0-9.]+)"
    assert row["match"]["abs_tol"] == 0.02


def test_v03_computed_row_grades_through_the_pinned_litmus_scorer(tmp_path: Path):
    row = _row({"output_regex": r"<Answer:\s*([-0-9.]+)>", "match": {"rule": "abs_window", "abs_tol": 0.02}})
    result = convert(row, _context())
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
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, LitmusSpec) and isinstance(task.grader, VerifyitGrader)

    def reward(reply: str) -> float:
        (workspace / "answer.txt").write_text(reply)
        return grade(spec, tests, workspace).reward

    assert reward(golden(task).event.content) == 1.0
    assert reward("<Answer: 0.60>") == 0.0
    assert reward("") == 0.0


@pytest.mark.parametrize(
    ("family", "answer_type", "match"),
    [
        ("tier7_synclaw", "string", None),
        ("tier1_rdkit", "bool", {"rule": "bool_eq"}),
        ("tier2_rdkit", "float", None),
        ("tier2_rdkit", "float", {"rule": "abs_window", "abs_tol": 0.001}),
    ],
)
def test_v03_rejects_unsupported_or_unreliable_rows(family: str, answer_type: str, match: dict | None):
    row = _row(
        {"output_regex": r"<Answer:\s*(.+?)>", **({"match": match} if match is not None else {})},
        question_family=family,
        answer_type=answer_type,
        expected_answer="CCO",
    )
    assert isinstance(convert(row, _context()), ImportRejection)
