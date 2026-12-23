# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cascade-2 conversion keeps each row's own answer contract and typed rejections."""

import json

import pytest
from taskcompendium.models import StatedFormat, format_conversation
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.cascade.tasks import sources
from experiments.post_training.task_curation.sources import all_sources
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

MCQA_ROW = {
    "agent_ref": {"name": "mcqa_simple_agent"},
    "responses_create_params": {"input": [{"role": "user", "content": "Choose A or B."}], "tools": []},
    "expected_answer": "A",
    "options": [{"A": "one"}, {"B": "two"}],
    "template_metadata": {"output_regex": r"Final: ([AB])"},
}


def test_cascade_mcqa_keeps_the_released_conversation_and_private_regex_contract():
    task = converted_task(sources()[0].config, MCQA_ROW)
    public = format_conversation(task.context.events)
    assert "Choose A or B." in public
    assert "Final:" not in public
    contract = next(resource for resource in task.resources.verifier if resource.path == "contract.json")
    payload = json.loads(resource_bytes(contract))
    assert payload["expected_answer"] == "A"
    assert payload["template_metadata"]["output_regex"] == r"Final: ([AB])"


def test_cascade_declares_every_served_subset_under_its_atlas_id():
    """The module declares the four served Cascade-2 subsets and each reaches the catalog."""
    declared = [source.info.id for source in sources()]
    assert declared == [
        "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL",
        "Nemotron:Nemotron-Cascade-2-RL-data/SWE-RL",
        "Nemotron:Nemotron-Cascade-2-RL-data/MOPD",
        "Nemotron:Nemotron-Cascade-2-RL-data/multi-domain-RL",
    ]
    catalog = all_sources()
    for source_id in declared:
        assert catalog[source_id].pipeline is not None


@pytest.mark.parametrize("subset", [0, 1])
def test_cascade_declares_the_stated_format_each_row_owns(subset):
    """Rows state boxed, JSON-schema, or option-letter demands; nothing is appended."""
    task = converted_task(sources()[subset].config, MCQA_ROW)
    assert task.answer_format == StatedFormat()


@pytest.mark.parametrize(
    ("agent", "reason"),
    [
        ("instruction_following_simple_agent", "grader_package_license_f2"),
        ("swe_agents_train", "swe_workspace_reconstruction_required"),
        ("workplace_assistant_simple_agent", "workplace_live_provider_required"),
    ],
)
def test_missing_source_runtimes_are_not_flattened_into_terminal_answer_tasks(agent, reason):
    row = {
        "agent_ref": {"name": agent},
        "responses_create_params": {"input": [], "metadata": {"instance_id": "synthetic"}},
    }
    result = convert_row(sources()[0].config, row)
    assert isinstance(result, ImportRejection)
    assert result.reason == reason
