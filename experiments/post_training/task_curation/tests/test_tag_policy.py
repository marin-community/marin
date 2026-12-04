# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The declaration tag policy strips what the build computes or types elsewhere."""

import base64

from taskcompendium.harbor.adapter import ARCHIVED_SOURCE_CONFIG
from taskcompendium.harbor.native_package import is_native_harbor_task
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    InlineFile,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskResource,
    TaskSpec,
    TextMessage,
)

from experiments.post_training.task_curation.daytona_identity import (
    carries_native_task_config,
    is_delivered_native_task,
)
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin
from experiments.post_training.task_curation.tag_policy import retained_tags

IMAGE = "private/grader@sha256:" + "a" * 64


def resource(path: str) -> TaskResource:
    return TaskResource(
        path=path,
        source=InlineFile(content_base64=base64.b64encode(f"# {path}\n".encode()).decode()),
        mode="644",
    )


def task(grader, verifier: tuple[TaskResource, ...] = ()) -> TaskSpec:
    return TaskSpec(
        id="fixture:native@pin",
        context=ConversationInput(events=(TextMessage(role="user", content="do the work"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(verifier=verifier),
        source=Source(dataset="open-athena/fixture", revision="pin", row="row", importer_revision="1"),
    )


def script_grader() -> ScriptGrader:
    return ScriptGrader(
        argv=("bash", "test.sh"),
        environment=EnvironmentRequirements(docker_image=IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS),
    )


def native_package() -> tuple[TaskResource, ...]:
    """The original Harbor task-directory layout behind a NoGrader."""
    return (
        resource("task.toml"),
        resource("instruction.md"),
        resource("tests/test.sh"),
        resource("environment/Dockerfile"),
    )


def test_shape_tags_are_binder_owned_and_survive_the_strip():
    """The derived-contract binder assigns measured shape tags after construction."""
    assert retained_tags(("agentic", "single-turn", "multi-turn", "reply-only")) == (
        "agentic",
        "single-turn",
        "multi-turn",
        "reply-only",
    )


def test_declarations_strip_dropped_tags_at_construction():
    source = RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.HUGGINGFACEH4,
            upstream_dataset="open-athena/fixture",
            upstream_name="fixture",
            build_path="fixture",
            family="math-answer",
            tags=("rlvr", "license:mit", "gym/aime", "converted", "language:python", "benchmark:AMC23"),
        )
    )
    assert source.info.tags == ("rlvr",)


def test_native_harbor_marker_requires_package_and_delegation():
    """The computed harbor marker is the package layout behind a NoGrader."""
    native = task(NoGrader(reason="package verifier"), native_package())
    assert is_native_harbor_task(native)
    # A script grader takes over grading: the package is no longer native
    assert not is_native_harbor_task(task(script_grader(), native_package()))
    # A NoGrader without the original package layout is a converted or rebuilt task
    assert not is_native_harbor_task(task(NoGrader(reason="oracle holder"), (resource("task.toml"),)))


def test_native_config_carried_by_serialized_rows():
    native = task(NoGrader(reason="package verifier"), native_package())
    assert carries_native_task_config(native.model_dump(mode="json"))
    assert is_delivered_native_task(native.model_dump(mode="json"))
    # MiMo repairs archive the package config under source_archive/.
    repaired = task(
        script_grader(),
        (resource(ARCHIVED_SOURCE_CONFIG),),
    )
    assert carries_native_task_config(repaired.model_dump(mode="json"))
    assert not is_delivered_native_task(repaired.model_dump(mode="json"))
    # cli-gym ships task.toml alongside a script grader.
    cli = task(script_grader(), (resource("task.toml"),))
    assert carries_native_task_config(cli.model_dump(mode="json"))
    assert not is_delivered_native_task(cli.model_dump(mode="json"))
    # A lowered task carries no native configuration anywhere
    lowered = task(script_grader())
    assert not carries_native_task_config(lowered.model_dump(mode="json"))
    assert not is_delivered_native_task(lowered.model_dump(mode="json"))
