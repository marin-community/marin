# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import tarfile

import httpx
import pytest
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec

from experiments.post_training.task_curation.runtime_repair import relocate_registry_images, substitute_reply_judge
from experiments.post_training.task_curation.tasktrove.harbor_export import archive_bytes

SOURCE = "ghcr.io/marin-community/rl-data-swe-rebench-v2@sha256:" + "a" * 64
DESTINATION = "cr.hf.co/open-athena/rl-data-swe-rebench-v2@sha256:" + "a" * 64


@pytest.mark.parametrize("http_status, expected", [(200, (Outcome.GRADED, 1.0)), (503, (Outcome.INFRA_ERROR, None))])
def test_substituted_reply_judge_preserves_context_and_fails_closed(http_status, expected):
    original_model = "MiniMaxAI/MiniMax-M3-MXFP8"
    substitute_model = "zai-org/GLM-5.3-Flash"
    package = verifyit_package(
        JudgeSpec(
            rubric=RUBRIC_CHECKLIST,
            criteria=("The response is exactly YES.",),
            context="conversation.json",
            model=original_model,
            transport_attempts=1,
        )
    )
    original = task(
        EnvironmentRequirements(),
        ResourceGroups(verifier=(inline_resource("conversation.json", b'[{"role":"user","content":"Reply YES."}]'),)),
    ).model_copy(update={"grader": package.grader})
    migrated = TaskSpec.model_validate_json(
        substitute_reply_judge(original.model_dump_json(), original_model, substitute_model)
    )
    before = original.model_dump(mode="json")
    before["grader"]["parameters"]["model"] = substitute_model
    assert migrated.model_dump(mode="json") == before
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            http_status,
            json={
                "id": "fixture-completion",
                "object": "chat.completion",
                "created": 0,
                "model": substitute_model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "SCORE: 1"}, "finish_reason": "stop"}
                ],
            },
        )

    result = grade_remote_judge_answer(
        migrated,
        GradingAttempt(
            ConversationTrace(events=(*migrated.context.events, TextMessage(role="assistant", content="YES")))
        ),
        JudgeConnection("https://judge.test/v1", "fixture", transport=httpx.MockTransport(respond)),
    )
    assert (result.status, result.reward) == expected, result
    assert requests[0]["model"] == substitute_model
    prompt = requests[0]["messages"][-1]["content"]
    assert '"content":"Reply YES."' in prompt
    assert "The response is exactly YES." in prompt


def task(environment, resources=ResourceGroups(), labels=None):
    return TaskSpec(
        id="retained-task-id",
        context=ConversationInput(events=(TextMessage(role="user", content=f"Document {SOURCE}."),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="frozen package", contract={"timeout": 60}),
        source=Source(dataset="retained-source", revision="fixed", row="1", importer_revision="11"),
        resources=resources,
        labels=labels or {},
    )


def test_relocation_changes_runtime_image_without_rewriting_the_prompt_or_grader():
    original = task(
        EnvironmentRequirements(
            docker_image=SOURCE, required_backend="daytona", command_semantics=CommandSemantics.LINUX_PROCESS
        )
    )
    migrated = TaskSpec.model_validate_json(relocate_registry_images(original.model_dump_json(), {SOURCE: DESTINATION}))
    assert migrated.environment_requirements.docker_image == DESTINATION
    assert migrated == original.model_copy(
        update={
            "environment_requirements": original.environment_requirements.model_copy(
                update={"docker_image": DESTINATION}
            )
        }
    )


def test_relocation_updates_build_and_package_dockerfiles_with_a_matching_archive_digest():
    dockerfile = f"# retained comment\nFROM  {SOURCE} AS base\nRUN printf ready\n".encode()
    resource = inline_resource("environment/Dockerfile", dockerfile)
    build_resource = inline_resource("Dockerfile", dockerfile)
    grader = inline_resource("tests/grade.py", b"print(1)\n")
    original = task(
        EnvironmentRequirements(
            docker_build=DockerBuildContext(files=(build_resource,)),
            required_backend="daytona",
            command_semantics=CommandSemantics.LINUX_PROCESS,
        ),
        ResourceGroups(verifier=(resource, grader)),
        {
            "native_archive_sha256": (
                hashlib.sha256(archive_bytes({resource.path: dockerfile, grader.path: b"print(1)\n"}, {})).hexdigest()
            )
        },
    )
    migrated = TaskSpec.model_validate_json(relocate_registry_images(original.model_dump_json(), {SOURCE: DESTINATION}))
    expected = dockerfile.replace(SOURCE.encode(), DESTINATION.encode())
    assert resource_bytes(migrated.environment_requirements.docker_build.files[0]) == expected
    assert resource_bytes(migrated.resources.verifier[0]) == expected
    assert migrated.resources.verifier[1] == grader
    assert migrated.context == original.context
    assert migrated.grader == original.grader
    assert migrated.id == original.id
    files = {item.path: resource_bytes(item) for item in migrated.resources.verifier}
    archive = archive_bytes(files, {})
    assert migrated.labels["native_archive_sha256"] == hashlib.sha256(archive).hexdigest()
    with tarfile.open(fileobj=io.BytesIO(archive)) as package:
        assert package.extractfile("environment/Dockerfile").read() == expected
        assert package.extractfile("tests/grade.py").read() == b"print(1)\n"
