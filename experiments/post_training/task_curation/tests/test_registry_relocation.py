# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import tarfile

from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.runtime_repair import relocate_registry_images
from experiments.post_training.task_curation.tasktrove.harbor_export import archive_bytes

SOURCE = "ghcr.io/marin-community/rl-data-swe-rebench-v2@sha256:" + "a" * 64
DESTINATION = "cr.hf.co/open-athena/rl-data-swe-rebench-v2@sha256:" + "a" * 64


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
