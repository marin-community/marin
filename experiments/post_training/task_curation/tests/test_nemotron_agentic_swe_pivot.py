# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1 native next-action declaration."""

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import AnswerType, FinalAction, TaskSpec, verifyit_spec
from taskcompendium.pipeline.models import IntendedUse, NormalizedTask
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets import nemotron_agentic_swe_pivot
from experiments.post_training.task_curation.tests.conversion import convert_row

TOOL = {
    "type": "function",
    "name": "execute_bash",
    "description": "Run a bash command in the workspace.",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string"}, "security_risk": {"type": "string"}},
        "required": ["command"],
    },
}


def _row():
    return {
        "agent_ref": {"name": "single_step_tool_use_with_argument_comparison_swe", "type": "responses_api_agents"},
        "expected_action": {"name": "execute_bash", "arguments": '{"command": "ls"}', "type": "function_call"},
        "info": {"depth": 1, "step": 1, "turn": 1},
        "metadata": {"agent_cls": "codeact", "instance_id": "numpy__numpy-1"},
        "pass_rate": 0.5,
        "pass_rate_passed": 1,
        "pass_rate_total": 2,
        "ref_message": {"role": "assistant", "content": None, "tool_calls": []},
        "ref_patch": None,
        "trajectory_id": 1,
        "responses_create_params": {
            "input": [
                {"type": "message", "role": "system", "content": "You are OpenHands."},
                {"type": "message", "role": "user", "content": "Fix the masked array indexing bug."},
            ],
            "tools": [TOOL],
        },
    }


def test_swe_pivot_declares_the_native_upstream_release():
    (source,) = nemotron_agentic_swe_pivot.sources()
    assert source.info.id == "Nvidia:Nemotron-RL-Agentic-SWE-Pivot-v1"
    assert source.declaration.type == "RLVR"
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.info.task_format.value == "taskcompendium"
    assert source.declaration.dataset_id == "nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1"
    assert source.declaration.dataset_revision == "c08303acb41ec81431cac9a6672782025324917f"
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_swe_pivot_converts_a_native_next_action_over_public_conversation_and_tools():
    (source,) = nemotron_agentic_swe_pivot.sources()
    result = convert_row(source.config, _row())
    assert isinstance(result, NormalizedTask), result
    task = result.task
    assert isinstance(task, TaskSpec)
    assert task.answer_type is AnswerType.NATIVE_ACTION
    assert isinstance(task.answer_format, FinalAction)
    assert task.answer_format.max_calls == 1
    assert [tool.name for tool in task.final_tools] == ["execute_bash"]
    assert task.labels["instance_id"] == "numpy__numpy-1"
    assert task.labels["nemo_agent"] == "single_step_tool_use_with_argument_comparison_swe"
    assert task.tags[:3] == ("rlvr", "agentic", "multi-turn")
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.model == "zai-org/GLM-5.3-Flash"
    assert "Fix the masked array indexing bug." in spec.references[0]
    assert "execute_bash" in spec.references[0]
    assert "expected_action" not in spec.references[0]
