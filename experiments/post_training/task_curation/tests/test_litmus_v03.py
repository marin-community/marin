# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from taskcompendium.grading_result import Outcome
from taskcompendium.models import Source, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.spec import LitmusSpec

from experiments.post_training.task_curation.datasets.litmus.tasks import convert, golden
from experiments.post_training.task_curation.datasets.litmus_v03 import v03_row
from experiments.post_training.task_curation.tests.conversion import grade_reply
from experiments.post_training.task_curation.tests.litmus_fixtures import (
    converted_litmus,
    graded_reward,
    litmus_context,
)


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


def test_v03_computed_row_grades_through_the_pinned_litmus_scorer():
    extraction = {"output_regex": r"<Answer:\s*([-0-9.]+)>", "match": {"rule": "abs_window", "abs_tol": 0.02}}
    task = converted_litmus(extraction, row=_row(extraction))
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, LitmusSpec) and isinstance(task.grader, VerifyitGrader)
    assert task.grader.placement is None
    assert graded_reward(task, golden(task).event.content) == 1.0
    assert graded_reward(task, "<Answer: 0.60>") == 0.0
    empty = grade_reply(task, "")
    assert (empty.status, empty.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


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
    assert isinstance(convert(row, litmus_context()), ImportRejection)
