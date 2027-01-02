# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cascade-2 conversion keeps each row's own answer contract and typed rejections."""

import json

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, StatedFormat, format_conversation, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.modes.grade_ifeval import grade_ifeval_candidate
from verifyit.spec import Constraint, IfevalSpec

from experiments.post_training.task_curation.datasets.cascade.tasks import (
    IF_RL_SUBSET,
    QC155_IF_RL_DROP_REASON,
    QC155_IF_RL_DROPS,
    convert,
    sources,
)
from experiments.post_training.task_curation.sources import all_sources
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

MCQA_ROW = {
    "agent_ref": {"name": "mcqa_simple_agent"},
    "responses_create_params": {"input": [{"role": "user", "content": "Choose A or B."}], "tools": []},
    "expected_answer": "A",
    "options": [{"A": "one"}, {"B": "two"}],
    "template_metadata": {"output_regex": r"Final: ([AB])"},
}

IF_ROW = {
    "agent_ref": {"type": "responses_api_agents", "name": "instruction_following_simple_agent"},
    "dataset": "nano-v3-RL-instruction_following",
    "id": "0",
    "instruction_id_list": json.dumps(["length_constraints:number_words", "punctuation:no_comma"]),
    "kwargs": json.dumps([{"num_words": 5, "relation": "at least"}, None]),
    "prompt": "Write a short sentence without commas.",
    "responses_create_params": {
        "input": [{"role": "user", "content": "Write a short sentence without commas."}],
        "tools": [],
    },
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


def test_cascade_instruction_following_converts_covered_ids_to_verifyit_ifeval():
    task = converted_task(sources()[0].config, IF_ROW)
    assert task.answer_format == StatedFormat()
    assert "Write a short sentence without commas." in format_conversation(task.context.events)
    assert task.grader.mode == "ifeval"
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, IfevalSpec)
    assert spec.constraints == (
        Constraint("length_constraints:number_words", {"num_words": 5, "relation": "at least"}),
        Constraint("punctuation:no_comma", {}),
    )
    assert grade_ifeval_candidate(spec, "one two three four five").reward == 1.0
    assert grade_ifeval_candidate(spec, "one, two three four five").reward == 0.0


def test_cascade_instruction_following_rejects_unsupported_constraint_ids():
    row = {
        **IF_ROW,
        "instruction_id_list": json.dumps(["made_up:constraint"]),
        "kwargs": json.dumps([{}]),
    }
    result = convert_row(sources()[0].config, row)
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, "ifeval_unsupported_constraint")
    assert "made_up:constraint" in result.detail


def test_a_mixed_subset_row_sharing_a_qc155_id_is_not_dropped():
    """The drop list is evidence about IF-RL, so an id collision in MOPD is not a defect there."""
    context = ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )
    source = Source(dataset="fixture", revision="pin", row="0", importer_revision="1")
    dropped_id = next(iter(QC155_IF_RL_DROP_REASON))
    row = RawRow("row", source, {**IF_ROW, "id": dropped_id})
    if_rl = convert(row, context, subset=IF_RL_SUBSET)
    assert isinstance(if_rl, ImportRejection)
    assert if_rl.reason.startswith("qc155_drop_")
    for subset in ("MOPD", "multi-domain-RL"):
        converted = convert(row, context, subset=subset)
        assert not isinstance(converted, ImportRejection), converted
        assert converted.task.grader.mode == "ifeval"


def test_qc155_if_rl_drops_all_reject_with_their_recorded_defect_class():
    context = ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )
    source = Source(dataset="fixture", revision="pin", row="0", importer_revision="1")
    dropped = 0
    for defect, task_ids in QC155_IF_RL_DROPS.items():
        for task_id in task_ids:
            result = convert(
                RawRow("row", source, {"agent_ref": {"name": "instruction_following_simple_agent"}, "id": task_id}),
                context,
                subset=IF_RL_SUBSET,
            )
            assert isinstance(result, ImportRejection)
            assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, f"qc155_drop_{defect}")
            dropped += 1
    assert dropped == 1202
