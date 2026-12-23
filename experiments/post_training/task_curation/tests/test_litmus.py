# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ConversationTrace,
    GradingAttempt,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import NormalizedTask, RawRow
from taskcompendium.runtime.task_grading import grade_task
from verifyit.spec import LitmusSpec

from experiments.post_training.task_curation.datasets.litmus.tasks import convert, golden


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


def converted_litmus(extraction: dict) -> TaskSpec:
    result = convert(litmus_row(extraction), ConversionContext(inputs={}, grader_environment=None))
    assert isinstance(result, NormalizedTask)
    return result.task


def graded_reward(task: TaskSpec, answer: str) -> float:
    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.placement is None
    assert isinstance(verifyit_spec(task.grader), LitmusSpec)
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=answer)))
    )
    result = grade_task(task, attempt)
    assert result.status == Outcome.GRADED and result.reward is not None
    return result.reward


@pytest.mark.parametrize(
    ("extraction", "expected_text"),
    [
        ({"answer_format": "fmt_13"}, "<5.0>"),
        ({"answer_format": "fmt_15"}, "<final_answer>5.0</final_answer>"),
        ({"output_regex": r"<?Answer:\s*\*{0,2}([-\d.]+)"}, "(Answer: 5.0)"),
    ],
)
def test_litmus_golden_renders_only_the_wrapper_its_contract_reads(extraction: dict, expected_text: str):
    task = converted_litmus(extraction)
    reply = golden(task)
    assert reply.event.content == expected_text
    assert graded_reward(task, reply.event.content) == 1.0
    assert graded_reward(task, "0.0") == 0.0


def test_litmus_includes_only_the_row_contract_in_verifier_resources():
    task = converted_litmus({"output_regex": r"\[\[([-\d.]+)\]\]"})
    assert [resource.path for resource in task.resources.verifier] == ["contract.json"]
