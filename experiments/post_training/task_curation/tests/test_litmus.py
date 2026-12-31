# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from experiments.post_training.task_curation.datasets.litmus.tasks import golden
from experiments.post_training.task_curation.tests.litmus_fixtures import graded_reward, staged_litmus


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
