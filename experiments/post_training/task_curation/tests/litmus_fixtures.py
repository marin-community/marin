# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage and grade Litmus rows through their declaration, for the Litmus tests."""

from taskcompendium.grading_result import Outcome
from taskcompendium.models import Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import NormalizedTask, RawRow
from verifyit.spec import LitmusSpec

from experiments.post_training.task_curation.datasets.litmus.tasks import convert
from experiments.post_training.task_curation.tests.conversion import grade_reply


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
    return ConversionContext({}, grader_environment=None)


def converted_litmus(extraction: dict, *, row: RawRow | None = None) -> TaskSpec:
    """Convert one Litmus row into an in-process verified task."""
    result = convert(row if row is not None else litmus_row(extraction), litmus_context())
    assert isinstance(result, NormalizedTask)
    return result.task


def graded_reward(task: TaskSpec, answer: str) -> float:
    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.placement is None
    assert isinstance(verifyit_spec(task.grader), LitmusSpec)
    result = grade_reply(task, answer)
    assert result.status == Outcome.GRADED and result.reward is not None
    return result.reward
