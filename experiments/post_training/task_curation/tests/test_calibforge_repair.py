# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for the CalibForge V3 -> AgentMachine repair transform."""

import json
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    ExitCodeReward,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.calibforge_repair import (
    REPAIR_IMPORTER_REVISION,
    VERIFIER_DEP_SETUP_COMMANDS,
    agent_machine_test_wrapper,
    repair_calibforge_parquet,
    repair_calibforge_spec,
)
from experiments.post_training.task_curation.lowered_envelope import (
    LOWERED_TASK_SPEC_COLUMN,
    LoweredSpec,
    MachineShape,
)

PINNED_BASE = "aweaiteam/calibforge:tb2-verifier-base-v1@sha256:" + "0" * 64


def _v3_lowered_spec(
    task_id: str = "contrastive_solver/system-administration_20260415_002933_005",
    *,
    workdir: str = "/app",
    test_source: bytes = b"#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
) -> LoweredSpec:
    env = EnvironmentRequirements(
        capabilities=("shell", "filesystem"),
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=PINNED_BASE,
        working_directory=workdir,
        setup_commands=("sh /setup_files/calibforge-initialize.sh",),
    )
    task = TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content="Configure service."),)),
        environment_requirements=env,
        output_paths=(),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd=workdir,
            answer_path=None,
            reward=ExitCodeReward(),
            placement=GraderMachine(
                environment=env,
                collect=(VerifierCommand(argv=("tar", "-cf", "/tmp/calibforge-workspace.tar", "-C", workdir, ".")),),
                artifacts=(
                    VerifierArtifact(
                        source="/tmp/calibforge-workspace.tar",
                        target="/tmp/calibforge-workspace.tar",
                        kind=ArtifactKind.FILE,
                    ),
                ),
            ),
        ),
        source=Source(dataset="calibforge", revision="abc", row="0", importer_revision="5"),
        resources=ResourceGroups(
            verifier=(
                inline_resource("test.source.sh", test_source).model_copy(update={"mode": "0755"}),
                inline_resource(
                    "test.sh",
                    b"#!/usr/bin/env bash\ntar -xf /tmp/calibforge-workspace.tar -C /app\nbash test.source.sh\n",
                ).model_copy(update={"mode": "0755"}),
            )
        ),
    )
    machine = MachineShape(cpus=2, memory_mb=4096, storage_mb=10240)
    return LoweredSpec(task=task, task_machine=machine, verifier_machine=machine)


def _verifier_text(spec: LoweredSpec, filename: str) -> str:
    for resource in spec.task.resources.verifier:
        if resource.path == filename:
            return resource_bytes(resource).decode()
    raise AssertionError(f"Missing verifier resource {filename}")


def test_repair_switches_placement_to_agent_machine_and_roundtrips():
    repaired = repair_calibforge_spec(_v3_lowered_spec(workdir="/app/datatools"))
    assert isinstance(repaired.task.grader, ScriptGrader)
    assert isinstance(repaired.task.grader.placement, AgentMachine)
    assert repaired.task.source.importer_revision == REPAIR_IMPORTER_REVISION

    roundtripped = LoweredSpec.from_document(repaired.envelope())
    assert isinstance(roundtripped.task.grader, ScriptGrader)
    assert isinstance(roundtripped.task.grader.placement, AgentMachine)


def test_repair_injects_verifier_dep_setup_and_rewrites_pip_for_known_tasks():
    task_id = "contrastive_solver/optimization_20260617_051646_001"
    repaired = repair_calibforge_spec(
        _v3_lowered_spec(
            task_id,
            test_source=b'#!/bin/bash\n"$PYTHON" -m pip install numpy 2>/dev/null || true\npytest\n',
        )
    )
    assert repaired.task.environment_requirements.setup_commands == (
        "sh /setup_files/calibforge-initialize.sh",
        *VERIFIER_DEP_SETUP_COMMANDS[task_id],
    )
    test_source = _verifier_text(repaired, "test.source.sh")
    assert 'uv pip install --python "$PYTHON" numpy' in test_source
    assert '"$PYTHON" -m pip install' not in test_source


def test_agent_machine_wrapper_executes_source_script_and_writes_ctrf_receipt(tmp_path):
    workdir = tmp_path / "app"
    tests_dir = tmp_path / "tests"
    logs_dir = tmp_path / "logs" / "verifier"
    tests_dir.mkdir()

    (tests_dir / "test.source.sh").write_text(
        f"#!/usr/bin/env bash\n"
        f"echo 1 > {logs_dir}/reward.txt\n"
        f'printf \'{{"results": {{"summary": {{"tests": 4}}}}}}\' > {logs_dir}/ctrf.json\n'
        f"echo VERIFIER_OK\n"
    )
    wrapper = agent_machine_test_wrapper(str(workdir)).replace("/logs/verifier", str(logs_dir))
    wrapper_path = tests_dir / "test.sh"
    wrapper_path.write_text(wrapper)

    result = subprocess.run(["bash", str(wrapper_path)], capture_output=True, text=True, check=True)
    assert "VERIFIER_OK" in result.stdout
    assert json.loads((logs_dir / "reward.json").read_text()) == {"reward": 1, "total": 4, "report": 1}


def test_repair_parquet_roundtrips_all_rows_and_reports_dep_repairs(tmp_path):
    src = tmp_path / "v3.parquet"
    dst = tmp_path / "v4.parquet"
    opt_id = "contrastive_solver/optimization_20260617_051646_001"
    sys_id = "contrastive_solver/system-administration_20260415_002933_005"
    specs = [
        _v3_lowered_spec(sys_id),
        _v3_lowered_spec(opt_id, test_source=b'#!/bin/bash\n"$PYTHON" -m pip install numpy 2>/dev/null || true\n'),
    ]
    pq.write_table(
        pa.table(
            {
                "path": [sys_id, opt_id],
                LOWERED_TASK_SPEC_COLUMN: [json.dumps(spec.envelope()) for spec in specs],
            }
        ),
        src,
    )

    summary = repair_calibforge_parquet(src, dst)
    assert summary.total_rows == 2
    assert summary.dep_repaired_ids == (opt_id,)

    out_rows = pq.read_table(dst).to_pylist()
    assert len(out_rows) == 2
    for row in out_rows:
        repaired = LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN]))
        assert isinstance(repaired.task.grader, ScriptGrader)
        assert isinstance(repaired.task.grader.placement, AgentMachine)
