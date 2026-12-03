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
from experiments.post_training.task_curation.tag_policy import (
    DROPPED_GRADER_FACT_TAGS,
    DROPPED_HISTORY_TAGS,
    DROPPED_MARKER_TAGS,
    DROPPED_TAG_PREFIXES,
    retained_tags,
)

IMAGE = "private/grader@sha256:" + "a" * 64


def resource(path: str) -> TaskResource:
    return TaskResource(
        path=path,
        source=InlineFile(content_base64=base64.b64encode(f"# {path}\n".encode()).decode()),
        mode="644",
    )


def task(grader, verifier: tuple[TaskResource, ...] = (), tags: tuple[str, ...] = ()) -> TaskSpec:
    return TaskSpec(
        id="fixture:native@pin",
        context=ConversationInput(events=(TextMessage(role="user", content="do the work"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(verifier=verifier),
        tags=tags,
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


def test_intended_use_tags_pass_through():
    intended = ("eval", "train", "rl-training", "rlvr", "alignment", "excluded", "deprecated", "private")
    assert retained_tags((*intended, "benchmark", "generator")) == (*intended, "benchmark", "generator")


def test_every_dropped_class_is_documented_as_a_drop():
    """The strip's public drop sets and the retained vocabulary partition exactly.

    A tag added to a drop set without a keep-list entry would silently vanish
    from declarations; this pins each public drop set to the strip behavior.
    """
    keep = ("eval", "rlvr", "math")
    for tag in DROPPED_HISTORY_TAGS | DROPPED_MARKER_TAGS | DROPPED_GRADER_FACT_TAGS:
        assert retained_tags((tag, *keep)) == keep, tag
    for prefix in DROPPED_TAG_PREFIXES:
        assert retained_tags((prefix + "x", *keep)) == keep, prefix


def test_dropped_classes_never_survive_the_strip():
    dropped = (
        "license:cc-by-4.0",
        "corpus-license:odc-by",
        "gym/aime",
        "source:evalchemy",
        "benchmark:AMC23",
        "task:profile",
        "family:short-answer",
        "language:python",
        "converted",
        "campaign-release",
        "repair-release",
        "remediated",
        "patched",
        "qa-format-repair",
        "backfill-release",
        "repair-candidate",
        "prepared-images",
        "root-delivery",
        "script-fallback",
        "verified",
        "synthetic",
        "harbor",
        "nemotron",
        "judge",
        "llm-judge",
        "rubric",
        "no-reference",
        "reference",
        "checklist",
        "freeform",
    )
    assert retained_tags((*dropped, "rlvr")) == ("rlvr",)


def test_shape_tags_are_binder_owned_and_survive_the_strip():
    """The derived-contract binder assigns measured shape tags after construction."""
    assert retained_tags(("agentic", "single-turn", "multi-turn", "reply-only")) == (
        "agentic",
        "single-turn",
        "multi-turn",
        "reply-only",
    )


def test_domain_search_terms_stay():
    """A search term the build cannot derive is the documented free-text purpose of a tag."""
    assert retained_tags(("math", "code", "lean", "puzzle", "rlvr")) == ("math", "code", "lean", "puzzle", "rlvr")


def test_declarations_strip_dropped_tags_at_construction():
    """A registry or archived copy keeps its bytes; the live declaration binds without the dropped classes."""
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
    """The census prefilter matches stored rows and fresh output without the retired tag."""
    native = task(NoGrader(reason="package verifier"), native_package())
    assert carries_native_task_config(native.model_dump(mode="json"))
    assert is_delivered_native_task(native.model_dump(mode="json"))
    # mimo repair archives the package under source_archive/ behind a script grader
    repaired = task(
        script_grader(),
        (resource(ARCHIVED_SOURCE_CONFIG),),
    )
    assert carries_native_task_config(repaired.model_dump(mode="json"))
    assert not is_delivered_native_task(repaired.model_dump(mode="json"))
    # cli-gym writes its task.toml as a plain verifier resource, but its rows
    # resolve shapes the same way; the flag only routes machine slots when the
    # delivered package is present, which the census re-checks.
    cli = task(script_grader(), (resource("task.toml"),))
    assert carries_native_task_config(cli.model_dump(mode="json"))
    assert not is_delivered_native_task(cli.model_dump(mode="json"))
    # A lowered task carries no native configuration anywhere
    lowered = task(script_grader())
    assert not carries_native_task_config(lowered.model_dump(mode="json"))
    assert not is_delivered_native_task(lowered.model_dump(mode="json"))
