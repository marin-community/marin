# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Stage 5 (build_env) multi-platform Shellbox admission, static hygiene, and live start smoke."""

import asyncio
import base64
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from shellbox.machine import Backend, Command, ExitReason, Machine, MachineSpec, NetworkPolicy, Result
from shellbox.task import MachineFactory

from experiments.post_training.atlas_v2.adapters.daytona_env import DaytonaStartProber
from experiments.post_training.atlas_v2.clean_room import resolve_exclusion_stage
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    ExecutionMode,
    GraderType,
    SourceInfraBlock,
    SourceStatus,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.stages.build_env import (
    INFRA_FAILURE_CLASS,
    INFRA_PROBE_MAX_ATTEMPTS,
    BackendStartProbeResult,
    BackendStartTarget,
    check_shellbox_admission,
    run_build_env,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import FakeEnvBuilder

_MATH_TIR_IMAGE = "ghcr.io/marin-community/rl-data-nemo-skills-sandbox@sha256:" + ("f" * 64)
_SWE_IMAGE = "ghcr.io/marin-community/swe-rebench-base@sha256:" + ("a" * 64)


def _task_with_spec(
    *,
    task_id: str,
    task_env: dict[str, Any] | None = None,
    grader: dict[str, Any] | None = None,
    declared_startup_timeout: float = 120.0,
    resources: dict[str, Any] | None = None,
) -> TaskSpec:
    raw_spec: dict[str, Any] = {
        "id": task_id,
        "environment_requirements": task_env if task_env is not None else {},
        "grader": grader if grader is not None else {"kind": "verifyit", "mode": "math", "placement": None},
    }
    if resources is not None:
        raw_spec["resources"] = resources
    return TaskSpec(
        task_id=task_id,
        prompt="Solve the task.",
        grader_type=GraderType.UNIT_TEST,
        declared_startup_timeout=declared_startup_timeout,
        grader_config={TASKCOMPENDIUM_SPEC_KEY: raw_spec},
    )


def _docker_build_context(dockerfile_text: str) -> dict[str, Any]:
    return {
        "files": [
            {
                "path": "Dockerfile",
                "source": {
                    "content_base64": base64.b64encode(dockerfile_text.encode("utf-8")).decode("ascii"),
                },
            }
        ]
    }


def _seed_stage5_prereqs(
    *,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    source_id: str,
    tasks: list[TaskSpec],
) -> None:
    tasks_uri, tasks_sha = object_store.write_parquet_immutable(
        f"s3://bucket/{source_id}/tasks.parquet",
        [t.to_row() for t in tasks],
    )
    with atlas_db.transaction() as tx:
        tx.upsert_registry_status(source_id=source_id, status=SourceStatus.PENDING)
        tx.insert_stage_receipt(
            source_id=source_id,
            stage=StageName.DEDUP,
            stage_commit_sha="1" * 40,
            input_pin={},
            output_ref={
                "disposition": "pass",
                "tasks_uri": tasks_uri,
                "tasks_sha256": tasks_sha,
                "has_oracle": False,
                "assigned_backend": "daytona",
            },
        )


class _RecordingStartProber:
    def __init__(self, outcomes_by_image: dict[str, BackendStartProbeResult] | None = None) -> None:
        self.probed_targets: list[BackendStartTarget] = []
        self._outcomes = outcomes_by_image or {}

    def probe_start(self, target: BackendStartTarget) -> BackendStartProbeResult:
        self.probed_targets.append(target)
        if target.image in self._outcomes:
            override = self._outcomes[target.image]
            return BackendStartProbeResult(
                signature_digest=target.signature_digest,
                image=target.image,
                backend=target.backend,
                machine_role=target.machine_role,
                status=override.status,
                startup_seconds=override.startup_seconds,
                declared_startup_timeout=target.declared_startup_timeout,
                failure_class=override.failure_class,
                snapshot_name=override.snapshot_name,
                error=override.error,
            )
        return BackendStartProbeResult(
            signature_digest=target.signature_digest,
            image=target.image,
            backend=target.backend,
            machine_role=target.machine_role,
            status="ready",
            startup_seconds=4.0,
            declared_startup_timeout=target.declared_startup_timeout,
            snapshot_name="shellbox-probe-ok",
        )


def test_clean_room_maps_stage5_backend_gate_exclusions() -> None:
    assert resolve_exclusion_stage("shellbox-admission-failed") == StageName.BUILD_ENV
    assert resolve_exclusion_stage("backend-start-failed") == StageName.BUILD_ENV


def test_admission_dedups_start_probes_across_per_task_setup_commands() -> None:
    def task(task_id: str, setup: str) -> TaskSpec:
        return _task_with_spec(
            task_id=task_id,
            task_env={
                "docker_image": _MATH_TIR_IMAGE,
                "command_semantics": "linux_process",
                "required_backend": "daytona",
                "network": "deny",
                "setup_commands": [setup],
            },
        )

    admission = check_shellbox_admission(
        [task("first", "printf first > /work/input.txt"), task("second", "printf second > /work/input.txt")]
    )
    assert admission.passed is True
    (target,) = admission.admitted_targets
    assert target.requirements.setup_commands == ("printf first > /work/input.txt",)
    assert len(admission.target_digests_by_task["first"]) == 1
    assert admission.target_digests_by_task["first"] == admission.target_digests_by_task["second"]
    assert list(admission.target_digests_by_task["first"]) == [target.signature_digest]


def test_admission_rejects_local_registry_image_on_arm64_and_admits_daytona() -> None:
    local_pinned = _task_with_spec(
        task_id="math_tir_local",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": _MATH_TIR_IMAGE,
            "working_directory": "/workspace",
            "required_backend": "local",
            "network": "deny",
        },
    )
    daytona_admissible = _task_with_spec(
        task_id="math_tir_daytona",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": _MATH_TIR_IMAGE,
            "working_directory": "/workspace",
            "network": "deny",
        },
    )

    rejected = check_shellbox_admission([local_pinned])
    assert rejected.passed is False
    assert rejected.platforms_checked == ("amd64", "arm64")
    arm64_failures = [f for f in rejected.failures if f.platform == "arm64"]
    assert len(arm64_failures) == 1
    assert arm64_failures[0].task_id == "math_tir_local"
    assert arm64_failures[0].machine_role == "task_machine"
    assert arm64_failures[0].required_backend == "local"
    assert arm64_failures[0].failure_class == "arm64_arch_rejection"

    admitted = check_shellbox_admission([daytona_admissible])
    assert admitted.passed is True
    assert admitted.failures == []
    assert len(admitted.admitted_targets) == 1
    assert admitted.admitted_targets[0].backend == "daytona"
    assert admitted.admitted_targets[0].platforms == ("amd64", "arm64")


def test_admission_rejects_local_registry_image_grader_machine_on_arm64() -> None:
    task = _task_with_spec(
        task_id="separate_grader_local",
        grader={
            "kind": "script",
            "placement": {
                "kind": "grader_machine",
                "environment": {
                    "command_semantics": "linux_process",
                    "docker_image": _MATH_TIR_IMAGE,
                    "required_backend": "local",
                    "network": "deny",
                },
            },
        },
    )
    result = check_shellbox_admission([task])
    assert result.passed is False
    arm64_failures = [f for f in result.failures if f.platform == "arm64"]
    assert len(arm64_failures) == 1
    assert arm64_failures[0].machine_role == "grader_machine"
    assert arm64_failures[0].failure_class == "arm64_arch_rejection"


def test_admission_rejects_judged_script_grader_network_egress_and_verifier_network_conflict() -> None:
    judged_with_network = _task_with_spec(
        task_id="facts_judged_network",
        grader={
            "kind": "script",
            "judge": {"model": "gpt-4o-mini"},
            "placement": {
                "kind": "grader_machine",
                "environment": {
                    "command_semantics": "linux_process",
                    "docker_image": _MATH_TIR_IMAGE,
                    "capabilities": ["network"],
                },
            },
        },
    )
    result = check_shellbox_admission([judged_with_network])
    assert result.passed is False
    assert any(
        f.machine_role == "grader_machine" and f.failure_class == "network_policy_conflict" for f in result.failures
    )


def test_admission_rejects_user_alias_mismatches_on_daytona_and_local() -> None:
    daytona_user_group = _task_with_spec(
        task_id="daytona_uid_gid",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": _MATH_TIR_IMAGE,
            "execution_user": "10001:10001",
        },
    )
    result = check_shellbox_admission([daytona_user_group])
    assert result.passed is False
    assert all(f.failure_class == "user_alias_mismatch" for f in result.failures)

    # Numeric uid without explicit group is admitted by Daytona.
    daytona_uid_only = _task_with_spec(
        task_id="daytona_uid_only",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": _MATH_TIR_IMAGE,
            "execution_user": "10001",
        },
    )
    assert check_shellbox_admission([daytona_uid_only]).passed is True


@pytest.mark.parametrize(
    "setup_script",
    [
        "set -euo pipefail\nsource /opt/conda/etc/profile.d/conda.sh\nconda activate testbed",
        "#!/bin/bash\nset -euo pipefail\necho hi",
        "source /opt/conda/etc/profile.d/conda.sh",
        "if [[ -f /app/setup.py ]]; then echo ok; fi",
    ],
)
def test_admission_accepts_bash_setup_commands(setup_script: str) -> None:
    task = _task_with_spec(
        task_id="swe_rebench_pipefail",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": _SWE_IMAGE,
            "setup_commands": [setup_script],
        },
    )
    result = check_shellbox_admission([task])
    assert result.passed


def test_admission_accepts_explicit_bash_wrapper_and_posix_sh_setup() -> None:
    bash_wrapped = _task_with_spec(
        task_id="swe_rebench_bash_wrapped",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": _SWE_IMAGE,
            "setup_commands": ["bash -lc 'set -euo pipefail; source /opt/conda/etc/profile.d/conda.sh'"],
        },
    )
    posix_sh = _task_with_spec(
        task_id="swe_rebench_posix",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": _SWE_IMAGE,
            "setup_commands": ["set -eu\n. /opt/conda/etc/profile.d/conda.sh\ncd /app"],
        },
    )
    result = check_shellbox_admission([bash_wrapped, posix_sh])
    assert result.passed is True
    assert result.failures == []


def test_admission_rejects_agent_and_grader_machine_placement_mismatches() -> None:
    stray_agent = _task_with_spec(
        task_id="calibforge_bad_agent",
        task_env={"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
        grader={
            "kind": "script",
            "placement": {
                "kind": "agent_machine",
                "environment": {"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
            },
        },
    )
    agent_without_task_env = _task_with_spec(
        task_id="calibforge_orphan_agent",
        task_env={},
        grader={"kind": "script", "placement": {"kind": "agent_machine"}},
    )
    grader_with_tools = _task_with_spec(
        task_id="grader_with_tool_providers",
        grader={
            "kind": "script",
            "placement": {
                "kind": "grader_machine",
                "environment": {
                    "command_semantics": "linux_process",
                    "docker_image": _MATH_TIR_IMAGE,
                    "tool_providers": ["python"],
                },
            },
        },
    )

    for bad_task in (stray_agent, agent_without_task_env, grader_with_tools):
        res = check_shellbox_admission([bad_task])
        assert res.passed is False
        assert any(f.failure_class == "placement_mismatch" for f in res.failures)


def test_admission_rejects_unpinned_image_and_bad_docker_build() -> None:
    unpinned = _task_with_spec(
        task_id="unpinned_image",
        task_env={
            "command_semantics": "linux_process",
            "docker_image": "ghcr.io/marin-community/math:latest",
        },
    )
    latest_build = _task_with_spec(
        task_id="latest_dockerfile",
        task_env={
            "command_semantics": "linux_process",
            "docker_build": _docker_build_context("FROM ubuntu:latest\nRUN echo hi"),
        },
    )
    add_build = _task_with_spec(
        task_id="daytona_add_dockerfile",
        task_env={
            "command_semantics": "linux_process",
            "docker_build": _docker_build_context("FROM python:3.12-slim\nADD app.tar.gz /app"),
        },
    )

    for bad_task in (unpinned, latest_build, add_build):
        res = check_shellbox_admission([bad_task])
        assert res.passed is False
        assert any(f.failure_class == "image_hygiene" for f in res.failures)


@pytest.mark.parametrize("build_mode", [ExecutionMode.STRICT, ExecutionMode.PERMISSIVE])
def test_stage5_build_env_applies_policy_to_mixed_static_admission(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    build_mode: ExecutionMode,
) -> None:
    source_id = "nemotron/math-tir-local"
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=source_id,
        tasks=[
            _task_with_spec(
                task_id="math_tir_bad",
                task_env={
                    "command_semantics": "linux_process",
                    "docker_image": _MATH_TIR_IMAGE,
                    "required_backend": "local",
                    "network": "deny",
                },
            ),
            _task_with_spec(
                task_id="math_tir_good",
                task_env={
                    "command_semantics": "linux_process",
                    "docker_image": _MATH_TIR_IMAGE,
                    "required_backend": "daytona",
                    "network": "deny",
                },
            ),
        ],
    )
    prober = _RecordingStartProber()
    receipt = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=source_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        build_mode=build_mode,
        start_prober=prober,
    )
    assert receipt.output_ref["admission"]["failure_count"] >= 1
    if build_mode == ExecutionMode.PERMISSIVE:
        assert receipt.output_ref["disposition"] == "pass"
        assert receipt.output_ref["dropped_task_ids"] == ["math_tir_bad"]
        assert receipt.output_ref["retained_tasks"] == 1
        assert len(prober.probed_targets) == 1
        return
    assert prober.probed_targets == []
    assert receipt.output_ref["disposition"] == "failed"
    row = atlas_db.get_registry_row(source_id)
    assert row is not None
    assert row.status == SourceStatus.EXCLUDED
    assert row.exclusion_reason == "shellbox-admission-failed"


def test_stage5_build_env_excludes_oversized_daytona_snapshot_and_deduplicates_probes(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    # The provider rejects one snapshot shared by two tasks.
    bad_source = "nemotron/math-tir-oversized"
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=bad_source,
        tasks=[
            _task_with_spec(
                task_id="math_tir_1",
                task_env={"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
            ),
            _task_with_spec(
                task_id="math_tir_2",
                task_env={"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
            ),
        ],
    )
    oversized_prober = _RecordingStartProber(
        outcomes_by_image={
            _MATH_TIR_IMAGE: BackendStartProbeResult(
                signature_digest="",
                image=_MATH_TIR_IMAGE,
                backend="daytona",
                machine_role="task_machine",
                status="start_failed",
                startup_seconds=12.0,
                declared_startup_timeout=120.0,
                failure_class="snapshot_size_exceeded",
                error="Snapshot size (5.84GB) exceeds the provider limit of 5GB",
            )
        }
    )
    bad_receipt = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=bad_source,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        start_prober=oversized_prober,
    )
    assert len(oversized_prober.probed_targets) == 1
    assert bad_receipt.output_ref["disposition"] == "failed"
    assert bad_receipt.output_ref["start_probes_failed"] == 1
    bad_row = atlas_db.get_registry_row(bad_source)
    assert bad_row is not None
    assert bad_row.status == SourceStatus.EXCLUDED
    assert bad_row.exclusion_reason == "backend-start-failed"

    probe_rows = object_store.read_parquet_verified(
        bad_receipt.output_ref["start_probes_uri"],
        expected_sha256=bad_receipt.output_ref["start_probes_sha256"],
    )
    assert len(probe_rows) == 1
    assert probe_rows[0]["failure_class"] == "snapshot_size_exceeded"
    assert "5.84GB" in str(probe_rows[0]["error"])

    # Repaired slim image (< 5GB) passes Stage 5 cleanly.
    good_source = "nemotron/math-tir-slim"
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=good_source,
        tasks=[
            _task_with_spec(
                task_id="math_tir_ok",
                task_env={"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
            )
        ],
    )
    healthy_prober = _RecordingStartProber()
    good_receipt = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=good_source,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        start_prober=healthy_prober,
    )
    assert good_receipt.output_ref["disposition"] == "pass"
    assert good_receipt.output_ref["admission_platforms"] == ["amd64", "arm64"]
    assert good_receipt.output_ref["start_probes_checked"] == 1
    assert good_receipt.output_ref["start_probes_failed"] == 0


def test_stage5_build_env_probes_admitted_targets_concurrently(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    source_id = "concurrent/probe"
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=source_id,
        tasks=[
            _task_with_spec(
                task_id="one",
                task_env={"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
            ),
            _task_with_spec(
                task_id="two",
                task_env={"command_semantics": "linux_process", "docker_image": _SWE_IMAGE},
            ),
        ],
    )
    prober = _RecordingStartProber()

    receipt = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=source_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        start_prober=prober,
        start_probe_concurrency=2,
    )

    assert receipt.output_ref["disposition"] == "pass"
    assert receipt.output_ref["start_probes_checked"] == 2
    assert receipt.output_ref["start_probes_failed"] == 0
    assert len(prober.probed_targets) == 2


def test_stage5_build_env_strict_excludes_on_probe_timeout_undersized(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    source_id = "demo/slow-start"
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=source_id,
        tasks=[
            _task_with_spec(
                task_id="slow_1",
                task_env={"command_semantics": "linux_process", "docker_image": _SWE_IMAGE},
                declared_startup_timeout=20.0,
            )
        ],
    )
    slow_prober = _RecordingStartProber(
        outcomes_by_image={
            _SWE_IMAGE: BackendStartProbeResult(
                signature_digest="",
                image=_SWE_IMAGE,
                backend="daytona",
                machine_role="task_machine",
                status="ready",
                startup_seconds=18.0,
                declared_startup_timeout=20.0,
            )
        }
    )
    receipt = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=source_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        build_mode=ExecutionMode.STRICT,
        start_prober=slow_prober,
    )
    assert receipt.output_ref["disposition"] == "failed"
    row = atlas_db.get_registry_row(source_id)
    assert row is not None
    assert row.status == SourceStatus.EXCLUDED
    assert row.exclusion_reason == "environment-timeout-undersized"


@pytest.mark.parametrize("setup_exit", [0, 2])
def test_daytona_prober_runs_setup_in_admitted_environment(tmp_path: Path, setup_exit: int) -> None:
    class SetupMachine(Machine):
        closed = False

        async def run(self, command: Command) -> Result:
            completed = subprocess.run(command.argv, cwd=command.cwd, env=command.env, capture_output=True)
            return Result(completed.returncode, completed.stdout, completed.stderr, False, False, ExitReason.EXITED)

        async def close(self) -> None:
            self.closed = True

    machine = SetupMachine()

    class SetupFactory(MachineFactory):
        backend = Backend.DAYTONA

        async def create(self, spec: MachineSpec) -> Machine:
            assert spec.network == NetworkPolicy.DENY
            return machine

    admission = check_shellbox_admission(
        [
            _task_with_spec(
                task_id="daytona-setup",
                task_env={
                    "docker_image": _MATH_TIR_IMAGE,
                    "command_semantics": "linux_process",
                    "required_backend": "daytona",
                    "network": "deny",
                    "working_directory": str(tmp_path),
                    "environment_variables": {"PROBE_MESSAGE": "setup ran"},
                    "setup_commands": [
                        f'set -euo pipefail\nprintf "%s" "$PROBE_MESSAGE" > receipt.txt\nexit {setup_exit}'
                    ],
                },
            )
        ],
    )
    (target,) = admission.admitted_targets

    prober = DaytonaStartProber(SetupFactory())
    assert prober.probe_start(replace(target, backend=Backend.LOCAL.value)).status == "unprobed"
    assert not machine.closed
    report = prober.probe_start(target)
    assert report.status == ("ready" if setup_exit == 0 else "setup_failed")
    assert (tmp_path / "receipt.txt").read_text(encoding="utf-8") == "setup ran"
    assert machine.closed


def test_daytona_prober_stages_task_resources_before_running_setup(tmp_path: Path) -> None:
    class ResourceMachine(Machine):
        def __init__(self) -> None:
            self.uploaded: list[str] = []

        async def upload_resource(self, resource) -> None:
            target = tmp_path / resource.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(resource.source.content_base64))
            self.uploaded.append(resource.path)

        async def run(self, command: Command) -> Result:
            completed = subprocess.run(command.argv, cwd=command.cwd, env=command.env, capture_output=True)
            return Result(completed.returncode, completed.stdout, completed.stderr, False, False, ExitReason.EXITED)

        async def block_network(self) -> None:
            pass

        async def close(self) -> None:
            pass

    machine = ResourceMachine()

    class ResourceFactory(MachineFactory):
        backend = Backend.DAYTONA

        async def create(self, spec: MachineSpec) -> Machine:
            return machine

    admission = check_shellbox_admission(
        [
            _task_with_spec(
                task_id="staged-resource",
                task_env={
                    "docker_image": _MATH_TIR_IMAGE,
                    "command_semantics": "linux_process",
                    "required_backend": "daytona",
                    "network": "allow",
                    "offline_after_setup": True,
                    "working_directory": str(tmp_path),
                    "setup_commands": ["cat setup_files/payload.txt > receipt.txt"],
                },
                resources={
                    "worker": [
                        {
                            "path": "setup_files/payload.txt",
                            "source": {
                                "content_base64": base64.b64encode(b"staged").decode("ascii"),
                            },
                            "mode": "0644",
                        }
                    ]
                },
            )
        ],
    )
    (target,) = admission.admitted_targets

    report = DaytonaStartProber(ResourceFactory()).probe_start(target)

    assert report.status == "ready"
    assert machine.uploaded == ["setup_files/payload.txt"]
    assert (tmp_path / "receipt.txt").read_text(encoding="utf-8") == "staged"


def _daytona_target(
    *,
    task_id: str,
    image: str,
    declared_startup_timeout: float = 120.0,
    setup_commands: list[str] | None = None,
) -> BackendStartTarget:
    admission = check_shellbox_admission(
        [
            _task_with_spec(
                task_id=task_id,
                declared_startup_timeout=declared_startup_timeout,
                task_env={
                    "docker_image": image,
                    "command_semantics": "linux_process",
                    "required_backend": "daytona",
                    "network": "deny",
                    "setup_commands": setup_commands or [],
                },
            )
        ]
    )
    (target,) = admission.admitted_targets
    return target


def test_daytona_prober_classifies_a_timeout_before_sandbox_start_as_infra() -> None:
    class NeverStartingFactory(MachineFactory):
        backend = Backend.DAYTONA

        async def create(self, spec: MachineSpec) -> Machine:
            raise TimeoutError("DaytonaConnectionError: proxy.app.daytona.io unreachable")

    report = DaytonaStartProber(NeverStartingFactory()).probe_start(_daytona_target(task_id="stalled", image=_SWE_IMAGE))

    assert report.status == "start_failed"
    assert report.failure_class == INFRA_FAILURE_CLASS


def test_daytona_prober_keeps_timeout_undersized_for_a_started_sandbox_command() -> None:
    class HangingMachine(Machine):
        async def run(self, command: Command) -> Result:
            await asyncio.sleep(30)
            raise AssertionError("asyncio.timeout must interrupt a started sandbox's own command")

        async def close(self) -> None:
            pass

    class StartedFactory(MachineFactory):
        backend = Backend.DAYTONA

        async def create(self, spec: MachineSpec) -> Machine:
            return HangingMachine()

    target = _daytona_target(
        task_id="hanging-setup",
        image=_SWE_IMAGE,
        declared_startup_timeout=0.5,
        setup_commands=["echo started"],
    )
    report = DaytonaStartProber(StartedFactory()).probe_start(target)

    assert report.status == "timeout_undersized"
    assert report.failure_class == "startup_timeout"


def test_stage5_infra_probe_failure_retries_then_fails_the_stage_with_zero_drops(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    class NeverStartingFactory(MachineFactory):
        backend = Backend.DAYTONA
        create_calls = 0

        async def create(self, spec: MachineSpec) -> Machine:
            self.create_calls += 1
            raise TimeoutError("DaytonaConnectionError: the sandbox never started")

    source_id = "swe-rebench/provider-stall"
    run_id = uuid4()
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=source_id,
        tasks=[
            _task_with_spec(
                task_id="stalled_1",
                task_env={"command_semantics": "linux_process", "docker_image": _SWE_IMAGE},
            ),
            _task_with_spec(
                task_id="stalled_2",
                task_env={"command_semantics": "linux_process", "docker_image": _SWE_IMAGE},
            ),
        ],
    )
    factory = NeverStartingFactory()
    result = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=source_id,
        run_id=run_id,
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        start_prober=DaytonaStartProber(factory),
    )

    assert isinstance(result, SourceInfraBlock)
    assert factory.create_calls == INFRA_PROBE_MAX_ATTEMPTS
    assert atlas_db.get_valid_receipt(source_id, StageName.BUILD_ENV) is None
    row = atlas_db.get_registry_row(source_id)
    assert row is not None
    assert row.status == SourceStatus.PENDING
    assert row.exclusion_reason is None
    (item,) = atlas_db.list_ingest_action_items(run_id)
    assert item.signature == "build_env:infra-probe-failure"
    assert item.stage == StageName.BUILD_ENV.value
    assert item.affected_task_count == 2
    assert item.evidence_uri == result.evidence_uri


def _uniform_timeout_prober() -> _RecordingStartProber:
    return _RecordingStartProber(
        outcomes_by_image={
            _SWE_IMAGE: BackendStartProbeResult(
                signature_digest="",
                image=_SWE_IMAGE,
                backend="daytona",
                machine_role="task_machine",
                status="timeout_undersized",
                startup_seconds=600.0,
                declared_startup_timeout=600.0,
                failure_class="startup_timeout",
                error="declared_startup_timeout=600 < 1.5x measured startup=900",
            ),
            _MATH_TIR_IMAGE: BackendStartProbeResult(
                signature_digest="",
                image=_MATH_TIR_IMAGE,
                backend="daytona",
                machine_role="task_machine",
                status="timeout_undersized",
                startup_seconds=600.0,
                declared_startup_timeout=600.0,
                failure_class="startup_timeout",
                error="declared_startup_timeout=600 < 1.5x measured startup=900",
            ),
        }
    )


def test_stage5_uniform_probe_failure_class_fails_the_stage_instead_of_dropping(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    source_id = "swe-rebench/uniform-stall"
    run_id = uuid4()
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=source_id,
        tasks=[
            _task_with_spec(
                task_id="uniform_swe",
                task_env={"command_semantics": "linux_process", "docker_image": _SWE_IMAGE},
            ),
            _task_with_spec(
                task_id="uniform_math",
                task_env={"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
            ),
            _task_with_spec(task_id="image_free", task_env={}),
        ],
    )
    prober = _uniform_timeout_prober()
    result = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=source_id,
        run_id=run_id,
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        start_prober=prober,
    )

    assert isinstance(result, SourceInfraBlock)
    assert len(prober.probed_targets) == 2
    assert atlas_db.get_valid_receipt(source_id, StageName.BUILD_ENV) is None
    row = atlas_db.get_registry_row(source_id)
    assert row is not None
    assert row.status == SourceStatus.PENDING
    (item,) = atlas_db.list_ingest_action_items(run_id)
    assert item.signature == "build_env:uniform-probe-failure"
    assert item.affected_task_count == 3


def test_stage5_non_uniform_probe_failure_drops_only_the_failing_task(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    source_id = "demo/one-slow-image"
    _seed_stage5_prereqs(
        atlas_db=atlas_db,
        object_store=object_store,
        source_id=source_id,
        tasks=[
            _task_with_spec(
                task_id="slow_math",
                task_env={"command_semantics": "linux_process", "docker_image": _SWE_IMAGE},
            ),
            _task_with_spec(
                task_id="fast_math",
                task_env={"command_semantics": "linux_process", "docker_image": _MATH_TIR_IMAGE},
            ),
        ],
    )
    prober = _RecordingStartProber(
        outcomes_by_image={
            _SWE_IMAGE: BackendStartProbeResult(
                signature_digest="",
                image=_SWE_IMAGE,
                backend="daytona",
                machine_role="task_machine",
                status="timeout_undersized",
                startup_seconds=18.0,
                declared_startup_timeout=20.0,
                failure_class="startup_timeout",
                error="declared_startup_timeout=20 < 1.5x measured startup=27",
            )
        }
    )
    receipt = run_build_env(
        storage_root=".",
        db=atlas_db,
        store=object_store,
        builder=FakeEnvBuilder(),
        source_id=source_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="1" * 40,
        start_prober=prober,
    )

    assert receipt.output_ref["disposition"] == "pass"
    assert receipt.output_ref["dropped_task_ids"] == ["slow_math"]
    assert receipt.output_ref["retained_tasks"] == 1
    probe_rows = object_store.read_parquet_verified(
        receipt.output_ref["start_probes_uri"],
        expected_sha256=receipt.output_ref["start_probes_sha256"],
    )
    failed_row = next(row for row in probe_rows if row["image"] == _SWE_IMAGE)
    assert failed_row["failure_class"] == "startup_timeout"
