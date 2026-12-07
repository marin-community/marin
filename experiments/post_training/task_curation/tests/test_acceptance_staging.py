# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The acceptance task machine stages the declared setup's resources.

The setup's bootstrap step reads the shared-source adapters' archive from its
staged ``setup_files/`` path; the acceptance machine stages it there — its
absence failed every sampled task of the first SWE-Lego acceptance run
(the 2026-12-01 acceptance-run failure, setup exit 1 on the missing archive).
"""

from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.acceptance_controls import setup_staging_resources

BOOTSTRAP = inline_resource("setup_files/taskcompendium-source-input.zlib", b"archive")
GRADER_LOCK = inline_resource("locks/grader.lock", b"frozen")


def _task() -> TaskSpec:
    return TaskSpec(
        id="acceptance-staging-row",
        source=Source(dataset="fixture", revision="a" * 40, row="row-0", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the bug."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image="fixture@sha256:" + "1" * 64,
            setup_commands=("bash /setup_files/bootstrap.sh",),
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, docker_image="fixture@sha256:" + "1" * 64
            ),
        ),
        resources=ResourceGroups(
            oracle=(inline_resource("solution/solve.sh", b"#!/bin/bash\ntrue\n"),),
            verifier=(BOOTSTRAP, GRADER_LOCK),
        ),
    )


def test_the_setup_staging_stages_the_archive_and_the_declared_paths_but_not_the_private_tests():
    """The actor machine stages all/worker resources at their declared paths plus
    the setup_files-rooted verifier resources at their raw paths; the remaining
    verifier resources stay off the actor machine (the bake's actor population)."""
    staged = setup_staging_resources(_task())
    paths = [resource.path for resource in staged]
    assert "setup_files/taskcompendium-source-input.zlib" in paths
    assert "locks/grader.lock" not in paths
    assert "solution/solve.sh" not in paths


def test_a_cohort_without_setup_files_stages_only_declared_resources():
    task = _task()
    resources = ResourceGroups(
        worker=(inline_resource("locks/actor.lock", b"actor"),),
        verifier=(inline_resource("tests/test.sh", b"#!/bin/bash\nexit 0\n"),),
    )
    task = task.model_copy(update={"resources": resources})
    staged = setup_staging_resources(task)
    assert [resource.path for resource in staged] == ["locks/actor.lock"]
