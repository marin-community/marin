# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tasks and admitted sources for tests of task selections."""

import json
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from marin.execution.lazy import ArtifactStep
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.runtime.resources import inline_resource


def source_task(identifier: str, *, dataset: str = "fixture", image: bool = False) -> TaskSpec:
    return TaskSpec(
        id=identifier,
        source=Source(dataset=dataset, revision="release", row=identifier, importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=f"Solve {identifier}."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("python", "/tests/grade.py"),
            env={"MODE": "fixture"},
            placement=GraderMachine(
                environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS,
                    **({"docker_image": "python@sha256:" + "a" * 64} if image else {"packages_lock": "numpy==2.3.5\n"}),
                )
            ),
        ),
        resources=ResourceGroups(verifier=(inline_resource("private.txt", identifier.encode()),)),
    )


def math_task(row: int, *, expected: str = "12", revision: str = "r1", prompt: str | None = None) -> TaskSpec:
    return TaskSpec(
        id=f"math-{revision}-{row}",
        source=Source(dataset="math", revision=revision, row=str(row), importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt or f"Problem {row}?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=Boxed(),
        grader=VerifyitGrader(mode="math", parameters={"expected": expected}),
    )


def admitted_source(
    root: Path,
    tasks: list[TaskSpec],
    intended_use: str = "train",
    mode: str = "full",
    *,
    task_json: Callable[[TaskSpec], str] = TaskSpec.model_dump_json,
) -> ArtifactStep:
    (root / "final").mkdir(parents=True)
    (root / "normalize").mkdir()
    (root / "manifest.json").write_text(json.dumps({"intended_use": intended_use, "mode": mode}))
    pq.write_table(
        pa.Table.from_pylist([{"task_json": task_json(task)} for task in tasks]),
        root / "final/part-00000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"task_json": source_task("unadmitted").model_dump_json()}]),
        root / "normalize/part-00000.parquet",
    )
    return ArtifactStep.adopt(f"curated/{root.name}", "2026.10.23.1", str(root))


def read_tasks(path: Path) -> list[TaskSpec]:
    return [TaskSpec.model_validate_json(row["task_spec"]) for row in pq.read_table(path).to_pylist()]
