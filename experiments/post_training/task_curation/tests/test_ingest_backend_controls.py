# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sampled backend controls follow the stage-g split between oracle-bearing and no-oracle tasks.

Oracle-bearing tasks run the production trial path and require the converter's reference
submission; no-oracle tasks are retained under the current static-retention ruling and prove only
that their grader fails closed on the empty submission.
"""

import pytest
from shellbox.backends.iris.machine import IrisMachineFactory
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    ExecutionRequirements,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.models import CheckStatus, Controls
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.ingest_stages import backend
from experiments.post_training.task_curation.ingest_stages.backend import sampled_task_controls


def exact_match_task(solution_files: tuple[str, ...] = ()) -> TaskSpec:
    """An in-process exact-match task; nonempty ``solution_files`` makes it oracle-bearing."""
    return TaskSpec(
        id="fixture-task",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Reply with 42."),)),
        environment_requirements=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=512, storage_mb=1024, agent_timeout_sec=60, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=VerifyitGrader(mode="exact", parameters={"expected": "42"}),
        resources=ResourceGroups(
            oracle=tuple(inline_resource(f"solution/{name}", b"golden") for name in solution_files)
        ),
    )


def test_no_oracle_task_runs_only_the_failing_noop_control():
    oracle_bearing, checks = sampled_task_controls(exact_match_task(), Controls(), machines=None)
    assert not oracle_bearing
    assert {check.check: check.status for check in checks} == {"empty": CheckStatus.PASS}


def test_oracle_bearing_task_runs_the_reference_and_noop_controls():
    task = exact_match_task(solution_files=("solve.py",))
    golden = answer_reply(task, "42")
    oracle_bearing, checks = sampled_task_controls(task, Controls(golden=lambda _task: golden), machines=None)
    assert oracle_bearing
    assert {check.check: check.status for check in checks} == {
        "golden": CheckStatus.PASS,
        "empty": CheckStatus.PASS,
    }


def test_oracle_bearing_task_requires_a_reference_submission():
    with pytest.raises(ValueError, match="reference control is missing"):
        sampled_task_controls(exact_match_task(solution_files=("solve.py",)), Controls(), machines=None)


def test_campaign_machines_resolve_the_enclosing_iris_image_backend(monkeypatch):
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.delenv("IRIS_CONTROLLER_ADDRESS", raising=False)
    outside = backend.campaign_machines()
    assert outside.image_factory is None

    class JobInfo:
        controller_address = "http://controller.invalid:1"

    monkeypatch.setattr(backend, "get_job_info", lambda: JobInfo())
    inside = backend.campaign_machines()
    assert isinstance(inside.image_factory, IrisMachineFactory)
    assert inside.image_factory.controller_url == "http://controller.invalid:1"
