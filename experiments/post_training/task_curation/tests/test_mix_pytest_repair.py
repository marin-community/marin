# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The retained mix pytest cohorts convert to hidden-pytest TaskSpecs on compiled locks.

The behavior tests drive the maintained hidden-pytest conversion over a retained
carrier row's package bytes: the archive's floating pytest install becomes the actor
lock, the harness's grading-time whitelist becomes the grader lock, and the hidden
pytest file grades the agent's ``/app`` workspace. The ingest oracle stage runs the
noop control on these no-oracle cohorts; an empty submission must score zero.
"""

import json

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
    VerifyitGrader,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow
from taskcompendium.runtime.grading import verifyit_spec
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import PytestSpec

from experiments.post_training.task_curation.datasets.tasktrove import mix_pytest_repair
from experiments.post_training.task_curation.datasets.tasktrove.mix_pytest_repair import (
    INGEST_CONVERTER,
    convert,
)

MIX11_REPO = "open-athena/task-trove-laion-mix-h11-single-skill-only-v2-f5dfdde8-retained-20261116-v1"
MIX8_REPO = "open-athena/task-trove-laion-mix-h8-original-tests-v2-5693c617-retained-20261116-v1"
ROW_REVISION = "66ac649e392f632b8664fbb3d63c2d662364ebf8"
ROW_ID = "task-trove-laion-mix-h11-single-skill-only-v2-0046b8c3095d63b4a5a0cc9997f413e359"
ROW_PATH = "mix-h11-single-skill-0002"
ROW_SOURCE = Source(dataset=MIX11_REPO, revision=ROW_REVISION, row=ROW_PATH, importer_revision="0" * 40)
INSTRUCTION = (
    "# Cross-File Code Completion Task\n\n## Target File\nsolution file\n\n"
    "## Context (Code to Complete)\n\n```python\ndef alpha():\n    return 1\n```\n\n"
    "## Your Task\n\nComplete the code above.\n\nPlace your complete solution in `/app/solution.py`"
)
TEST_FILE = (
    "import pytest\nimport sys\nsys.path.insert(0, '/app')\n\n"
    "def test_solution_imports():\n    import solution\n    assert solution is not None\n"
)
DOCKERFILE = (
    "FROM python:3.10-slim\nWORKDIR /app\n"
    "RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*\n"
    "RUN pip install --no-cache-dir pytest pytest-timeout\nRUN mkdir -p /logs/verifier /context\n"
)
PACKAGE_FILES = {
    "environment/Dockerfile": DOCKERFILE,
    "instruction.md": INSTRUCTION,
    "metadata.json": json.dumps({"source": "crosscodeeval-python-0260", "n_skills": 1}),
    "task.toml": "[agent]\ntimeout_sec = 900.0\n[verifier]\ntimeout_sec = 720.0\n",
    "tests/test.sh": "#!/bin/bash\npytest /tests/test_solution.py\n",
    "tests/test_solution.py": TEST_FILE,
}
CONTEXT = ConversionContext({}, None)


def retained_row(dataset: str = MIX11_REPO) -> RawRow:
    """A retained carrier row whose package bytes ride in the verifier resources."""
    source = Source(dataset=dataset, revision=ROW_REVISION, row=ROW_PATH, importer_revision="0" * 40)
    task = TaskSpec(
        id=ROW_ID,
        source=source,
        context=ConversationInput(events=(TextMessage(role="user", content=INSTRUCTION),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="The native Harbor Trial executes this package's declared verifier"),
        resources=ResourceGroups(
            verifier=tuple(inline_resource(path, data.encode()) for path, data in sorted(PACKAGE_FILES.items()))
        ),
    )
    return RawRow(
        id=ROW_ID,
        source=source,
        data={"path": source.row, "task_spec": task.model_dump_json(), "task_sha256": "0" * 64, "runtime": {}},
    )


def row_with_files(files: dict[str, str]) -> RawRow:
    row = retained_row()
    task = TaskSpec(
        id=ROW_ID,
        source=ROW_SOURCE,
        context=ConversationInput(events=(TextMessage(role="user", content=INSTRUCTION),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="placeholder"),
        resources=ResourceGroups(
            verifier=tuple(inline_resource(path, data.encode()) for path, data in sorted(files.items()))
        ),
    )
    row.data["task_spec"] = task.model_dump_json()
    return row


def converted(result: NormalizedTask | ImportRejection) -> TaskSpec:
    assert not isinstance(result, ImportRejection), f"rejected: {result.reason}: {result.detail}"
    return result.task if isinstance(result, NormalizedTask) else result


def test_convert_pins_the_archive_installs_and_grades_the_workspace() -> None:
    task = converted(convert(retained_row(), CONTEXT))
    assert task.id == ROW_ID and task.source == ROW_SOURCE
    grader = task.grader
    assert isinstance(grader, VerifyitGrader)
    spec = verifyit_spec(grader)
    assert isinstance(spec, PytestSpec)
    assert spec.paths == ("/tests/test_solution.py",)
    actor = task.environment_requirements
    assert "mkdir -p /app" in actor.setup_commands
    assert any("actor.lock" in step and "--require-hashes" in step for step in actor.setup_commands)
    assert not any("pip install --no-cache-dir pytest pytest-timeout" in step for step in actor.setup_commands)
    grader_env = grader.environment
    assert grader_env is not None
    assert any("grader.lock" in step and "--require-hashes" in step for step in grader_env.setup_commands)
    assert any("/tests/locks/grader.lock" in step for step in grader_env.setup_commands)
    worker_paths = {resource.path for resource in task.resources.worker}
    verifier_paths = {resource.path for resource in task.resources.verifier}
    assert "locks/actor.lock" in worker_paths
    assert "locks/grader.lock" in verifier_paths
    assert "test_solution.py" in verifier_paths
    assert task.answer_type is AnswerType.FILE
    assert task.output_paths == ("/app",)
    oracle_paths = {resource.path for resource in task.resources.oracle}
    assert "instruction.md" in oracle_paths


def test_no_oracle_cohort_declares_noop_only_controls() -> None:
    """The mix cohorts carry no oracle: the binding declares no golden, so the landed
    backend branch runs only the noop (empty-submission) control on sampled tasks, and
    the hidden pytest file scores an empty ``/app`` at zero (the import fails)."""
    task = converted(convert(retained_row(), CONTEXT))
    assert INGEST_CONVERTER.controls.golden is None
    assert not task.resources.oracle or not any(
        resource.path.startswith("solution/") for resource in task.resources.oracle
    )
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, PytestSpec)
    assert "import solution" in PACKAGE_FILES["tests/test_solution.py"]


def test_unknown_cohort_pin_rejects_typed() -> None:
    result = convert(retained_row(dataset="open-athena/some-other-retained-release"), CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "unknown_cohort_pin"


def test_invalid_hidden_test_rejects_typed() -> None:
    files = {**PACKAGE_FILES, "tests/test_solution.py": "def broken(:\n"}
    result = convert(row_with_files(files), CONTEXT)
    assert isinstance(result, ImportRejection)
    # The archive's own grader could not have parsed this test either: a demonstrated
    # source defect, recorded with the converter's evidence.
    assert result.kind is ImportFailureKind.SOURCE_DEFECT
    assert result.reason == "package_variant"


def test_missing_instruction_rejects_unsupported() -> None:
    files = {path: data for path, data in PACKAGE_FILES.items() if path != "instruction.md"}
    result = convert(row_with_files(files), CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.UNSUPPORTED


def test_binding_declares_the_repair_contract() -> None:
    assert INGEST_CONVERTER.source_format.value == "parquet"
    assert INGEST_CONVERTER.task_format.value == "taskspec"
    assert INGEST_CONVERTER.grader is None
    assert INGEST_CONVERTER.controls.golden is None
    assert set(mix_pytest_repair.COHORT_CONFIGS) == {
        MIX11_REPO,
        MIX8_REPO,
        "open-athena/task-trove-laion-mix-h8-original-tests-v2-0a779549-taskcompendium-20261112",
        "open-athena/task-trove-laion-mix-h11-single-skill-only-v2-8d3e081c-taskcompendium-20261112",
    }
