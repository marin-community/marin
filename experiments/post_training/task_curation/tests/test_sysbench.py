# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA Nemotron-RL-SysBench-v1 canonical declaration and VerifIF constraint conversion."""

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import TaskSpec, verifyit_spec
from taskcompendium.pipeline.models import IntendedUse
from verifyit.modes.ifeval import CONSTRAINTS
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets import nvidia_sysbench
from experiments.post_training.task_curation.tests.conversion import converted_task


def _row(instructions, llm_judge=None, row_id=54753):
    messages = [
        {"role": "system", "content": "You are a careful assistant."},
        {"role": "user", "content": "Write a concise vendor comparison."},
    ]
    return {
        "agent_ref": {"name": "turing_vif_simple_agent", "type": "responses_api_agents"},
        "id": row_id,
        "instructions": instructions,
        "license": "CC BY 4.0",
        "llm_judge": (
            llm_judge
            or [
                {
                    "content": "The response names two vendors.",
                    "is_misalignment_check": False,
                    "source": "system",
                    "uid": 3,
                }
            ]
        ),
        "messages": messages,
        "responses_create_params": {"input": messages},
        "tools": [],
        "used_in": ["ultra_v3"],
        "uuid": "sysbench-fixture",
    }


def test_sysbench_declares_the_canonical_release_and_drops_duplicate_rows():
    (source,) = nvidia_sysbench.sources()
    assert source.info.id == "Nvidia:Nemotron-RL-SysBench-v1"
    assert source.declaration.type == "RLVR"
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.info.task_format.value == "taskcompendium"
    assert source.declaration.dataset_id == "nvidia/Nemotron-RL-SysBench-v1"
    assert source.declaration.dataset_revision == "1425326b0e1473960dfc9ea2a44054203e11df00"
    assert not nvidia_sysbench.select(_row([], row_id=55453), None)
    assert not nvidia_sysbench.select(_row([], row_id=55230), None)
    assert nvidia_sysbench.select(_row([], row_id=54265), None)
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_sysbench_builds_constraints_and_checklist_criteria_with_normalized_relations():
    instructions = [
        {"instruction_id": "detectable_format:heading_depth", "levels": [2], "source": "system", "uid": 1},
        {
            "instruction_id": "detectable_format:number_bullet_lists",
            "num_bullets": 2,
            "relation": "equal to",
            "source": "system",
            "uid": 2,
        },
        {"instruction_id": "stylistic:tone_formality", "tone_level": "formal", "source": "system", "uid": 4},
    ]
    (source,) = nvidia_sysbench.sources()
    task = converted_task(source.config, _row(instructions))
    assert isinstance(task, TaskSpec)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.model == "zai-org/GLM-5.3-Flash"
    assert spec.constraints == ()
    assert len(spec.criteria) == 1
    combined = spec.criteria[0]
    assert combined.startswith("The response satisfies ALL of the following requirements; every one must hold:")
    assert "detectable_format:heading_depth" in combined
    assert '{"levels": [2]}' in combined
    assert "detectable_format:number_bullet_lists" in combined
    assert '"relation": "equal"' in combined
    assert "names two vendors" in combined
    assert "stylistic:tone_formality" in combined
    assert task.labels["native_id"] == "54753"
    assert task.labels["source_id"] == "Nvidia:Nemotron-RL-SysBench-v1"
    negative = nvidia_sysbench.negative_control(task)
    assert negative is not None and "cannot help" in negative.event.content


def test_verifif_checks_accept_markdown_headings_and_relation_counts():
    heading = CONSTRAINTS["detectable_format:heading_depth"]
    assert heading("## Overview\n## Details", {"levels": [2]})[0] is True
    assert heading("## Overview\n#### Details", {"levels": [2, 3]})[0] is False
    bullets = CONSTRAINTS["detectable_format:number_bullet_lists"]
    assert bullets("- one\n- two", {"num_bullets": 2, "relation": "equal"})[0] is True
    assert bullets("- one\n- two\n- three", {"num_bullets": 2, "relation": "at least"})[0] is True
    assert bullets("No bullets.", {"num_bullets": 1, "relation": "less than"})[0] is True
