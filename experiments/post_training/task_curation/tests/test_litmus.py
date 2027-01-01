# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.task_curation.datasets.litmus.tasks import golden
from experiments.post_training.task_curation.tests.litmus_fixtures import converted_litmus, graded_reward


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
