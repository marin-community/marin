# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for the in-region sizing audit's classification of one source."""

import json
from pathlib import Path

from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ScriptGrader,
    Source,
    TextMessage,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec

from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY, GraderType, TaskSpec
from experiments.post_training.atlas_v2.scripts.env_profiling_backfill import (
    MAX_SAMPLED_COLUMN_BYTES,
    _parse_args,
    _positive_controls,
    audit_source,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore

IMAGE = "example.invalid/tool@sha256:" + "a" * 64


def _taskspec(task_id: str, environment: EnvironmentRequirements) -> TaskSpec:
    spec = TaskCompendiumSpec(
        id=task_id,
        source=Source(dataset="fixture", revision="r1", row=task_id, importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Do the thing."),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(argv=("true",), placement=AgentMachine(), answer_path=None),
    )
    return TaskSpec(
        task_id=task_id,
        prompt="Do the thing.",
        grader_type=GraderType.UNIT_TEST,
        grader_config={TASKCOMPENDIUM_SPEC_KEY: spec.model_dump(mode="json")},
    )


def _write(root: Path, rows: list[TaskSpec]) -> str:
    store = LocalObjectStore(root)
    uri, _ = store.write_parquet_immutable("tasks.parquet", [row.to_row() for row in rows])
    return str(store._path(uri))


def test_audit_separates_resource_and_timeout_gaps(tmp_path: Path) -> None:
    unsized = _taskspec(
        "unsized", EnvironmentRequirements(docker_image=IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS)
    )
    sized_env = EnvironmentRequirements(
        docker_image=IMAGE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        cpus=2,
        memory_mb=4096,
        storage_mb=4096,
        network=NetworkPolicy.DENY,
    )
    timed = _taskspec("timed", sized_env)
    complete = TaskSpec.from_row(
        {
            **_taskspec("complete", sized_env).to_row(),
            "declared_startup_timeout": 600.0,
            "declared_turn_timeout": 600.0,
        }
    )

    cases = {
        "unsized_both": _write(tmp_path / "a", [unsized]),
        "unsized_timeouts": _write(tmp_path / "b", [timed]),
        "sized": _write(tmp_path / "c", [complete]),
    }
    for expected, uri in cases.items():
        result = audit_source({"source_id": f"demo/{expected}", "final_tasks_uri": uri})
        assert result["status"] == expected, result
        if expected == "unsized_both":
            assert set(result["gaps"]["agent"]) == {"cpus", "memory_mb", "storage_mb", "network"}
            assert set(result["gaps"]["task"]) == {"declared_startup_timeout", "declared_turn_timeout"}

    no_machine = _write(tmp_path / "d", [TaskSpec(task_id="t1", prompt="p", grader_type=GraderType.NO_GRADER)])
    assert audit_source({"source_id": "demo/answer-only", "final_tasks_uri": no_machine})["status"] == "no_sandbox"


def test_audit_refuses_a_row_group_too_large_to_read(tmp_path: Path, monkeypatch) -> None:
    environment = EnvironmentRequirements(docker_image=IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS)
    uri = _write(tmp_path, [_taskspec("t1", environment)])
    monkeypatch.setattr(
        "experiments.post_training.atlas_v2.scripts.env_profiling_backfill.MAX_SAMPLED_COLUMN_BYTES",
        -1,
    )

    result = audit_source({"source_id": "demo/huge", "final_tasks_uri": uri})

    assert result["status"] == "oversized_row_group"
    assert MAX_SAMPLED_COLUMN_BYTES > 0


def test_audit_reports_an_unreadable_artifact(tmp_path: Path) -> None:
    missing = str(tmp_path / "absent.parquet")

    result = audit_source({"source_id": "demo/missing", "final_tasks_uri": missing})

    assert result["status"] == "unreadable"
    assert json.dumps(result)  # the error detail is JSON-serializable for the receipt report


def test_positive_controls_prefer_a_reference_solution_and_record_when_none_exists(tmp_path: Path) -> None:
    reference = _taskspec(
        "with-answer",
        EnvironmentRequirements(docker_image=IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS),
    )
    reference = TaskSpec.from_row({**reference.to_row(), "reference_solution": "42"})
    without = _taskspec(
        "no-answer",
        EnvironmentRequirements(docker_image=IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS),
    )

    controls, source = _positive_controls("demo/unregistered-with-answer", [reference])
    assert source == "reference_solution"
    assert controls.golden is not None
    spec = TaskCompendiumSpec(
        id="with-answer",
        source=Source(dataset="d", revision="r", row="1", importer_revision="v"),
        context=ConversationInput(events=(TextMessage(role="user", content="q"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(argv=("true",), placement=AgentMachine(), answer_path=None),
    )
    # The golden must be a submission (a Reply), never a Reply nested inside a grading attempt.
    assert controls.golden(spec) is not None
    assert type(controls.golden(spec)).__name__ == "Reply"

    controls, source = _positive_controls("demo/unregistered-no-answer", [without])
    assert source == "negative_only"
    assert controls is None


def test_the_profile_cli_accepts_the_backend_flag_and_defaults_to_local() -> None:
    """A merged change once referenced args.backend without declaring the flag; this pins both."""
    args = _parse_args(["--mode", "profile", "--report-uri", "s3://bucket/report.json", "--backend", "local"])
    assert args.backend == "local"
    assert _parse_args(["--mode", "audit", "--report-uri", "s3://bucket/report.json"]).backend == "local"
