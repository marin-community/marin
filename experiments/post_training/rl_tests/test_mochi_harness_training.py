# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The three #105 arms compose over a selection whose SWE-rebench rows are harness-graded."""

import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from finestore.rl.strata import MembershipState, SelectionDefinition, TaskStrata
from iris.rpc import job_pb2
from marin.execution.lazy import ArtifactStep, materialized_config
from marin.rl.skyrl import skyrl_execution
from rigging.filesystem.storage_path import StoragePath
from shellbox.deployment import ShellboxConfig
from shellbox.machine import CommandSemantics
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from skyrlrecipe import RecipePatch, sections
from skyrlrecipe.declared import shellbox_options
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training import rl_compose
from experiments.post_training.mochi_closure_compiler import MOCHI_CLOSURE_COMPILER_TREATMENT
from experiments.post_training.mochi_combined_105_115 import MOCHI_COMBINED_CONTROL, MOCHI_COMBINED_TREATMENT
from experiments.post_training.mochi_loop_judge import MOCHI_LOOP_JUDGE
from experiments.post_training.skyrl_test_support import selection_summary
from experiments.post_training.task_curation import harness_training
from experiments.post_training.task_curation.backend_routes import task_backend_routes
from experiments.post_training.task_curation.selection import (
    SELECTION_PREFIX,
    SUMMARY_FILENAME,
    TASK_MANIFEST_FILENAME,
    TASK_MANIFEST_SCHEMA,
    TASK_SCHEMA,
    TRAIN_FILENAME,
    GraderKind,
    _selection_row,
    task_backend_counts,
    task_records,
)
from experiments.post_training.task_curation.swe_rebench_training import SWE_REBENCH_DATASET, SWE_REBENCH_TRAINING

ARMS = (
    MOCHI_LOOP_JUDGE.by_name["mochi-loop-judge-control"],
    MOCHI_LOOP_JUDGE.by_name["mochi-loop-judge-treatment"],
    MOCHI_CLOSURE_COMPILER_TREATMENT,
)
VERSION = "2026.12.04.2"
SIX_FAMILIES = {
    "calibforge": 32,
    "curriculum_easy": 32,
    "math_tir": 32,
    "polaris": 32,
    "reasoning_gym": 32,
    "swe_rebench": 32,
}


@pytest.mark.parametrize("preset", (MOCHI_COMBINED_CONTROL, MOCHI_COMBINED_TREATMENT), ids=lambda preset: preset.name)
@pytest.mark.parametrize("family", ("math_tir", "swe_rebench"))
def test_combined_arms_admit_tasks_that_require_explicit_backends(monkeypatch, preset, family):
    # Admission on an amd64 worker must succeed before any resources are acquired.
    # The previous launch supplied backend options but enabled neither factory.
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    fixtures = Path(__file__).resolve().parents[3] / "vendor/skyrl/skyrl-train/tests/fixtures/combined_105_115_families"
    task = TaskSpec.model_validate_json((fixtures / f"{family}.json").read_text())
    sessions = preset.recipe.config.to_skyrl()["environment"]["task_sessions"]
    training, _ = shellbox_options(sessions)
    backend = task.environment_requirements.required_backend
    settings = sessions["task_spec"]
    runtime = MachineRuntimeSpec.model_validate(
        settings["task_machine"] if backend is None else settings["task_machine_by_backend"][backend]
    )
    request = machine_spec(task.environment_requirements, runtime, resources=task.resources.all + task.resources.worker)
    machines = ShellboxConfig.model_validate(training).context()
    # A successful check is the regression contract: the disabled factory raised
    # UnsupportedMachineSpec for the retained math_tir row before step one.
    assert machines.check(request) is None


def _swe_task():
    package = {
        "task.toml": (
            b'[verifier]\nenvironment_mode = "shared"\ntimeout_sec = 2400.0\nuser = "root"\n'
            b'[agent]\ntimeout_sec = 3000.0\nuser = "10001"\n'
            b"[environment]\ncpus = 4\nmemory_mb = 8192\nstorage_mb = 10240\n"
            b'allow_internet = true\nworkdir = "/testbed"\n'
            b'[environment.setup]\ncommand = "touch /testbed/setup"\ntimeout_sec = 3600.0\n'
        ),
        "environment/Dockerfile": (
            ("FROM ghcr.io/open-athena/swe-rebench-python-base@sha256:" + "b" * 64 + "\nWORKDIR /testbed\n").encode()
        ),
        "instruction.md": b"Fix the repository.\n",
        "tests/test.sh": b"test -f /testbed/setup && printf 1 > /logs/verifier/reward.txt\n",
    }
    return TaskSpec(
        id="swe:fixture",
        source=Source(dataset=SWE_REBENCH_DATASET, revision="release", row="fixture", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the repository.\n"),)),
        environment_requirements=EnvironmentRequirements(setup_commands=("touch /testbed/setup",)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="The native Harbor Trial executes this package's declared verifier"),
        resources=ResourceGroups(verifier=tuple(inline_resource(name, contents) for name, contents in package.items())),
        tags=("harbor", "agentic"),
    )


def _mochi_selection(tmp_path, task=None):
    """A fixture selection shaped like the published mix-v2 build: SWE-rebench rows as harness wrappers."""
    task = _swe_task() if task is None else task
    strata = TaskStrata(family="swe_rebench", source=SWE_REBENCH_DATASET, agentic=True)
    root = tmp_path / SELECTION_PREFIX.split("/")[-1] / "mochi-loop-judge-105"
    root.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(list(task_records(iter([task]), {task.id: strata})), TASK_SCHEMA),
        root / TRAIN_FILENAME,
    )
    row = _selection_row(task, strata, state=MembershipState.ACTIVE)
    pq.write_table(
        pa.Table.from_pylist([row.model_dump(mode="json")], TASK_MANIFEST_SCHEMA), root / TASK_MANIFEST_FILENAME
    )
    summary = selection_summary(910)
    if isinstance(task.grader, NoGrader):
        summary["harness_graded_datasets"] = [SWE_REBENCH_DATASET]
    summary["training_family_counts"] = dict(SIX_FAMILIES)
    summary["grader_kind_counts"]["train"] = {
        GraderKind.HARNESS: int(isinstance(task.grader, NoGrader)),
        GraderKind.IMAGE: 0,
    }
    summary["required_backend_counts"]["train"] = task_backend_counts(StoragePath(str(root / TRAIN_FILENAME)))
    definition = SelectionDefinition(
        name="mochi-loop-judge-105",
        version=VERSION,
        sampling="fixed",
        task_files=(TRAIN_FILENAME,),
        active_files=(TRAIN_FILENAME,),
    )
    summary["selection_strata"] = definition.model_dump(mode="json")
    (root / SUMMARY_FILENAME).write_text(json.dumps(summary))
    return ArtifactStep.adopt(f"{SELECTION_PREFIX}/{definition.name}", VERSION, str(root))


def test_three_arms_compose_over_a_harness_graded_swe_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(rl_compose, "artifact_prefix", lambda cluster: str(tmp_path))
    selection = _mochi_selection(tmp_path)
    native_root = tmp_path / "native"
    harness_training._derive_selection(
        SWE_REBENCH_TRAINING, selection.path(), str(native_root), "mochi-loop-judge-105-native"
    )
    for preset in ARMS:
        # Admission also needs the sealed source's network-enabled machine profile.
        preset = replace(
            preset,
            recipe=replace(
                preset.recipe,
                config=preset.recipe.config.merge(
                    RecipePatch(
                        environment=sections.Environment(
                            task_sessions={
                                "task_spec": {"task_machine": SWE_REBENCH_TRAINING.machine.model_dump(mode="json")}
                            }
                        )
                    )
                ),
            ),
        )
        spec = rl_compose.run_spec(preset, name=f"{preset.name}-fixture-plan", tasks=selection)
        # Final admission uses the published native tasks, after their CPU conversion.
        spec = replace(
            spec,
            train_data=tuple(
                replace(source, step=ArtifactStep.adopt(source.step.name, source.step.version, str(native_root)))
                for source in spec.train_data
            ),
        )
        config = yaml.safe_load(
            materialized_config(rl_compose.run_step(preset, spec, tasks=selection), str(tmp_path)).launch_config_yaml
        )
        (training,) = config["inputs"]["train_data"]
        assert training["identity"].startswith("rl-data/task-selection/mochi-loop-judge-105-native@"), training[
            "identity"
        ]
        assert training["relative_path"] == "train.parquet"
        assert training["excluded_families"] == ["math_tir"]
        assert preset.batch_mix.groups(64, set(SIX_FAMILIES) - {"math_tir"}) == {
            "calibforge": 13,
            "curriculum_easy": 13,
            "polaris": 13,
            "reasoning_gym": 13,
            "swe_rebench": 12,
        }


@pytest.mark.parametrize("local_machine", [None, "task", "verifier", "implicit_verifier"])
def test_selection_machine_requirements_choose_the_iris_container_profile(tmp_path, local_machine):
    image = "python@sha256:" + "a" * 64
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=None if local_machine == "task" else image,
        packages_lock="s3://fixture/requirements.lock" if local_machine == "task" else None,
        required_backend="local" if local_machine == "task" else "daytona",
    )
    placement = (
        GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                packages_lock="s3://fixture/requirements.lock",
                required_backend="local" if local_machine == "verifier" else None,
            )
        )
        if local_machine in {"verifier", "implicit_verifier"}
        else AgentMachine()
    )
    task = _swe_task().model_copy(
        update={
            "environment_requirements": environment,
            "grader": ScriptGrader(argv=("true",), placement=placement, answer_path=None),
        }
    )
    selection = _mochi_selection(tmp_path, task)
    preset = replace(MOCHI_COMBINED_CONTROL, batch_mix=None)
    spec = rl_compose.run_spec(preset, name="backend-profile", tasks=selection)
    execution = skyrl_execution(rl_compose.run_step(preset, spec, tasks=selection))
    assert execution is not None
    assert execution.container_profile == (job_pb2.CONTAINER_PROFILE_PRIVILEGED if local_machine else None)


def test_backend_census_resolves_undeclared_host_lock_before_launch(tmp_path):
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                packages_lock="s3://fixture/requirements.lock",
            )
        ),
    )
    task = _swe_task().model_copy(
        update={"grader": grader, "answer_type": AnswerType.TEXT, "environment_requirements": EnvironmentRequirements()}
    )
    path = StoragePath(str(tmp_path / "train.parquet"))
    pq.write_table(pa.Table.from_pylist([{"task_spec": task.model_dump_json(), "family": "reasoning_gym"}]), str(path))
    sessions = MOCHI_COMBINED_CONTROL.recipe.config.to_skyrl()["environment"]["task_sessions"]
    # No machine is acquired: a host lock is already sufficient to expose the profile mismatch.
    report = task_backend_routes(path, sessions)
    assert report["declared"]["verifier"] == {"unspecified": 1}
    assert report["effective"]["verifier"] == {"local": 1}
    assert report["family_grading_routes"] == {"reasoning_gym": {"local": 1}}
