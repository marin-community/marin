# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tomlkit
from finestore.rl.strata import MembershipState, SelectionDefinition, TaskStrata, read_selection_manifest
from marin.execution.lazy import ArtifactStep, StepContext
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.harness_training import HarnessTrainingSpec, lower_harness_task
from experiments.post_training.task_curation.runtime_repair import swe_rebench_bash
from experiments.post_training.task_curation.selection import (
    SELECTION_PREFIX,
    SUMMARY_FILENAME,
    TASK_MANIFEST_FILENAME,
    TASK_MANIFEST_SCHEMA,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    GraderKind,
    _selection_row,
    task_records,
)
from experiments.post_training.task_curation.swe_rebench_training import (
    SWE_REBENCH_DATASET,
    SWE_REBENCH_MACHINE,
    SWE_REBENCH_TRAINING,
    lower_swe_rebench_task,
    native_swe_rebench_selection,
)

VERSION = "2026.12.04.2"
BOOTSTRAP = "conda create -n testbed --clone py310 -y"
INSTRUCTION = "Fix the repository.\n"
VERIFIER = b"run_tests.py && printf 1 > /logs/verifier/reward.txt\n"
BASE_IMAGE = "ghcr.io/open-athena/swe-rebench-python-base@sha256:" + "b" * 64

# The hardened package's declared profile: the shared-source contract's agent uid,
# its 3600s bootstrap deadline, and the released verifier/agent budgets.
TASK_TOML = f"""
[metadata]
tags = ["swe-rebench", "swe-rebench-v2.1"]

[verifier]
environment_mode = "shared"
restart_environment = false
timeout_sec = 2400.0
user = "root"

[agent]
timeout_sec = 3000.0
user = "10001"

[environment]
cpus = 4
memory_mb = 8192
storage_mb = 10240
allow_internet = true
workdir = "/testbed"

[environment.setup]
command = "{BOOTSTRAP}"
timeout_sec = 3600.0
""".encode()


@pytest.fixture
def task() -> TaskSpec:
    package = {
        "task.toml": TASK_TOML,
        "environment/Dockerfile": f"FROM {BASE_IMAGE}\nWORKDIR /testbed\n".encode(),
        "instruction.md": INSTRUCTION.encode(),
        "tests/test.sh": VERIFIER,
        "tests/config.json": b'{"language": "python", "FAIL_TO_PASS": ["test_a"]}',
    }
    return TaskSpec(
        id="swebench:fixture",
        source=Source(dataset=SWE_REBENCH_DATASET, revision="release", row="fixture", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=INSTRUCTION),)),
        environment_requirements=EnvironmentRequirements(setup_commands=(BOOTSTRAP,)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="The native Harbor Trial executes this package's declared verifier"),
        resources=ResourceGroups(verifier=tuple(inline_resource(name, contents) for name, contents in package.items())),
        tags=("harbor", "agentic"),
    )


def test_native_selection_keeps_membership_and_binds_the_package_verifier(task, tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    strata = TaskStrata(
        family="swe_rebench",
        source="hf://datasets/open-athena/swe-rebench-v2-1-repaired-release-20261126-v1"
        "@adaba5629b54ca31f8e6055ae2ae680d5555fd49/tasks.parquet",
        agentic=True,
    )
    row = _selection_row(task, strata, state=MembershipState.ACTIVE)
    pq.write_table(
        pa.Table.from_pylist(list(task_records(iter([task]), {task.id: strata})), TASK_SCHEMA), parent / TRAIN_FILENAME
    )
    pq.write_table(
        pa.Table.from_pylist([row.model_dump(mode="json")], TASK_MANIFEST_SCHEMA), parent / TASK_MANIFEST_FILENAME
    )
    definition = SelectionDefinition(
        name="fixture", version=VERSION, sampling="fixed", task_files=(TRAIN_FILENAME,), active_files=(TRAIN_FILENAME,)
    )
    (parent / SUMMARY_FILENAME).write_text(
        json.dumps(
            {
                "selection_strata": definition.model_dump(mode="json"),
                "grader_kind_counts": {"train": {GraderKind.HARNESS: 1, GraderKind.IMAGE: 0}},
                "harness_graded_datasets": [SWE_REBENCH_DATASET],
            }
        )
    )
    source = ArtifactStep.adopt(f"{SELECTION_PREFIX}/{definition.name}", VERSION, str(parent))
    stage = native_swe_rebench_selection(source)
    output = tmp_path / "output"
    context = StepContext.for_run(str(output), str(tmp_path), deps=stage.deps)
    stage.run(stage.build_config(context))

    manifest = read_selection_manifest(str(output))
    assert manifest is not None
    assert manifest.definition.parent.root == str(parent)
    assert {key: value.strata for key, value in manifest.tasks.items()} == {task.id: strata}
    (native_row,) = pq.read_table(output / TRAIN_FILENAME).to_pylist()
    native = TaskSpec.model_validate_json(native_row[TASK_SPEC_COLUMN])
    assert native.id == task.id
    assert native.source == task.source
    assert native.context == task.context
    assert native.environment_requirements.setup_commands[1:] == (BOOTSTRAP,)
    assert native.environment_requirements.working_directory == "/testbed"
    assert isinstance(native.grader, ScriptGrader)
    assert isinstance(native.grader.placement, AgentMachine)
    # The package's own verifier deadline survives the conversion.
    assert native.grader.timeout == 2400
    verifier = {resource.path: resource_bytes(resource) for resource in native.resources.verifier}
    assert verifier["test.sh"] == VERIFIER
    assert verifier["config.json"] == b'{"language": "python", "FAIL_TO_PASS": ["test_a"]}'
    assert manifest.tasks[task.id].task_digest == canonical_sha256(native.model_dump(mode="json"))
    assert manifest.tasks[task.id].grader_kind == GraderKind.IMAGE


def test_lowered_wrapper_rejects_foreign_datasets_and_missing_harbor_tag(task):
    foreign = task.model_copy(update={"source": task.source.model_copy(update={"dataset": "other/dataset"})})
    with pytest.raises(ValueError, match="Expected a released"):
        lower_swe_rebench_task(foreign)
    untagged = task.model_copy(update={"tags": ()})
    with pytest.raises(ValueError, match="Expected a released"):
        lower_swe_rebench_task(untagged)


def test_lowered_wrapper_rejects_changed_bootstrap(task):
    modified = task.model_copy(update={"environment_requirements": EnvironmentRequirements(setup_commands=("true",))})
    with pytest.raises(ValueError, match="does not match the admitted"):
        lower_swe_rebench_task(modified)


@pytest.mark.parametrize("pipeline,exit_code", [("printf ok", 0), ("false | true", 1)])
def test_release_bash_setup_survives_native_conversion_and_outer_sh(task, tmp_path, pipeline, exit_code):
    (tmp_path / "profile.sh").write_text("values=('quoted value' second)\n")
    script = f"set -euo pipefail\nsource ./profile.sh\n{pipeline}\nprintf '%s' \"${{values[0]}}\"\n"
    document = tomlkit.parse(TASK_TOML.decode())
    document["environment"]["setup"]["command"] = script
    raw = task.model_dump(mode="json")
    raw["environment_requirements"]["setup_commands"] = [script]
    raw["resources"]["verifier"] = [
        (
            inline_resource("task.toml", tomlkit.dumps(document).encode()).model_dump(mode="json")
            if resource["path"] == "task.toml"
            else resource
        )
        for resource in raw["resources"]["verifier"]
    ]
    repaired = TaskSpec.model_validate_json(swe_rebench_bash(json.dumps(raw)))
    native = lower_swe_rebench_task(repaired)
    original_native = lower_swe_rebench_task(TaskSpec.model_validate(raw))
    assert native.grader == original_native.grader
    assert native.resources == original_native.resources
    (command,) = native.environment_requirements.setup_commands[1:]
    result = subprocess.run(["sh", "-c", command], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == exit_code, result.stderr
    assert result.stdout == ("okquoted value" if exit_code == 0 else "")


def test_lowered_wrapper_rejects_deployment_mismatch(task):
    small = SWE_REBENCH_MACHINE.model_copy(update={"cpus": 2})
    mismatched = HarnessTrainingSpec(
        dataset=SWE_REBENCH_DATASET,
        machine=small,
        job=SWE_REBENCH_TRAINING.job,
    )
    with pytest.raises(ValueError, match="package resources differ"):
        lower_harness_task(mismatched, task)
