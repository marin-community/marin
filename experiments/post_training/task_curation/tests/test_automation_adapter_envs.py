# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.environment_files import (
    apply_inline_environment_files,
    decode_environment_payload,
    environment_file_resources,
    parse_environment_files,
    with_environment_resources,
    workspace_resource_path,
)
from experiments.post_training.task_curation.scripts.repair_automation_adapter_envs_release import (
    repaired_spec,
    serializer,
    task_slug,
)

IMAGE = "registry.hf.space/harness-hub-apex-office-tools-env@sha256:" + "a" * 64


def _task() -> TaskSpec:
    return TaskSpec(
        id="harness_hub_automation_adapter_envs:tasks/autom-example",
        context=ConversationInput(events=(TextMessage(role="user", content="Use /workspace/inputs/apps.py."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=IMAGE,
            working_directory="/workspace",
            network=NetworkPolicy.ALLOW,
        ),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd=None,
            placement=AgentMachine(),
            answer_path=None,
            timeout=300.0,
            reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        ),
        source=Source(dataset="fixture", revision="pin", row="row", importer_revision="1"),
        resources=ResourceGroups(
            verifier=(
                inline_resource("test.sh", b"#!/bin/sh\necho 0 > /logs/verifier/reward.txt\n"),
                inline_resource("grade.py", b"print(0)\n"),
            )
        ),
    )


def test_inline_environment_files_resolve_under_the_task_working_directory():
    task = apply_inline_environment_files(
        _task(),
        json.dumps(
            {
                "inputs/apps.py": "print('apps')\n",
                "inputs/world.json": '{"deals": []}',
            }
        ),
    )

    worker = {resource.path: resource for resource in task.resources.worker}
    assert sorted(worker) == ["workspace/inputs/apps.py", "workspace/inputs/world.json"]
    assert resource_bytes(worker["workspace/inputs/apps.py"]) == b"print('apps')\n"
    assert resource_bytes(worker["workspace/inputs/world.json"]) == b'{"deals": []}'
    assert worker["workspace/inputs/apps.py"].mode == "0644"
    assert {resource.path for resource in task.resources.verifier} == {"test.sh", "grade.py"}
    restored = TaskSpec.model_validate_json(task.model_dump_json())
    assert restored.resources.worker == task.resources.worker


def test_workspace_paths_keep_absolute_paths_and_require_a_workdir_for_relative_paths():
    assert workspace_resource_path("/workspace/inputs/apps.py", None) == "workspace/inputs/apps.py"
    assert workspace_resource_path("inputs/apps.py", "/workspace") == "workspace/inputs/apps.py"
    assert workspace_resource_path("inputs/apps.py", "/") == "inputs/apps.py"
    with pytest.raises(ValueError, match="needs a working directory"):
        workspace_resource_path("inputs/apps.py", None)


@pytest.mark.parametrize("path", ["../escape.txt", "inputs/../../escape.txt", "", "/"])
def test_environment_paths_cannot_escape_their_root(path):
    with pytest.raises(ValueError):
        workspace_resource_path(path, "/workspace")


def test_environment_files_reject_duplicate_destinations_and_directory_collisions():
    with pytest.raises(ValueError, match="both resolve"):
        environment_file_resources({"/workspace/inputs/a.txt": b"a", "inputs/a.txt": b"b"}, "/workspace")
    with pytest.raises(ValueError, match="collides with directory"):
        environment_file_resources({"inputs": b"a", "inputs/apps.py": b"b"}, "/workspace")


def test_existing_environment_resources_are_idempotent_and_conflicts_raise():
    payload = json.dumps({"inputs/apps.py": "print(1)\n"})
    task = apply_inline_environment_files(_task(), payload)
    again = apply_inline_environment_files(task, payload)
    assert again.resources.worker == task.resources.worker
    assert [resource.path for resource in again.resources.worker] == ["workspace/inputs/apps.py"]
    with pytest.raises(ValueError, match="conflicts"):
        apply_inline_environment_files(task, json.dumps({"inputs/apps.py": "print(2)\n"}))
    first = environment_file_resources({"inputs/a": b"one"}, "/workspace")[0]
    second = first.model_copy(update={"source": first.source.model_copy(update={"content_base64": "dHdv"})})
    with pytest.raises(ValueError, match="Duplicate environment resources"):
        with_environment_resources(_task(), (first, second))


def test_parse_and_decode_environment_file_payloads():
    assert parse_environment_files("") == {}
    assert parse_environment_files(None) == {}
    parsed = parse_environment_files('{"inputs/apps.py": "print(1)\\n"}')
    assert parsed == {"inputs/apps.py": "print(1)\n"}
    assert decode_environment_payload("café", "inputs/note.txt") == "café".encode()
    assert decode_environment_payload("base64:aGVs\nbG8=", "inputs/bin") == b"hello"
    with pytest.raises(ValueError):
        parse_environment_files('{"inputs/apps.py": 1}')
    with pytest.raises(ValueError):
        parse_environment_files("not json")
    with pytest.raises(ValueError, match="base64"):
        decode_environment_payload("base64:not-base64!", "inputs/bin")


def test_repaired_spec_attaches_upstream_files_without_changing_other_fields():
    base = _task().model_dump(mode="json")
    text = json.dumps(base, separators=(",", ":"), ensure_ascii=False)
    serialize = serializer(text)
    files = {"inputs/apps.py": b"print('ok')\n", "inputs/world.json": b'{"deals":[]}'}

    repaired = repaired_spec(text, files, serialize)
    spec = TaskSpec.model_validate_json(repaired)
    worker = {resource.path: resource_bytes(resource) for resource in spec.resources.worker}
    assert worker == {
        "workspace/inputs/apps.py": files["inputs/apps.py"],
        "workspace/inputs/world.json": files["inputs/world.json"],
    }
    assert spec.grader == _task().grader
    assert spec.context == _task().context
    assert spec.environment_requirements == _task().environment_requirements
    assert spec.resources.verifier == _task().resources.verifier

    again = repaired_spec(repaired, files, serialize)
    assert TaskSpec.model_validate_json(again).resources.worker == spec.resources.worker


def test_task_slug_extracts_the_upstream_package_name():
    assert task_slug("harness_hub_automation_adapter_envs:tasks/cm-pay-benchmark-33460-33340") == (
        "cm-pay-benchmark-33460-33340"
    )
    with pytest.raises(ValueError):
        task_slug("another_source:tasks/foo")
