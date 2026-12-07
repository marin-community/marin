# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 6: runtime_check (static multi-platform Shellbox admission + no-op/oracle controls + LLM triage)."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID

from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.gvisor.machine import GvisorMachineFactory
from shellbox.backends.local.machine import ROOT_IMAGE_USERS, LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.image import DockerBuildContext, DockerfileSource, PreparedImage, RegistryImage
from shellbox.machine import (
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    UnsupportedMachineSpec,
    matches_execution_requirements,
)
from shellbox.requirements import MachineRequirements, MachineRuntimeSpec, machine_spec

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    ControlMode,
    ExecutionMode,
    InfraActionItem,
    PrerequisiteMissingError,
    RLSource,
    SourceLock,
    SourceStatus,
    StageName,
    StageReceipt,
    TaskSpec,
    TriageClassification,
    UnresolvableSourceInfraBlock,
    seeded_sample,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

RUNTIME_LEASE_TTL = 1800
DEFAULT_CONCURRENCY = 16
DEFAULT_CONTROL_SAMPLE_SIZE = 32
TASKCOMPENDIUM_SPEC_KEY = "taskcompendium_spec"
_PINNED_DIGEST_RE = re.compile(r"[^\s]+@sha256:[0-9a-f]{64}")
_MACHINE_REQUIREMENT_KEYS = frozenset(MachineRequirements.model_fields)


class TargetPlatform(StrEnum):
    """Worker CPU architecture validated by Stage 6 static Shellbox admission."""

    AMD64 = "amd64"
    ARM64 = "arm64"


@dataclass(frozen=True)
class ShellboxAdmissionProfile:
    """Configured Shellbox backend order and default runtime shapes for one worker architecture."""

    platform: TargetPlatform
    backends: tuple[Backend, ...] = (Backend.SHELLSIM, Backend.DAYTONA, Backend.LOCAL)
    default_image_runtime: MachineRuntimeSpec = field(
        default_factory=lambda: MachineRuntimeSpec(
            cpus=2,
            memory_mb=4096,
            storage_mb=10240,
            gpus=0,
            network=NetworkPolicy.ALLOW,
            startup_timeout=3600,
            cleanup_timeout=120,
        )
    )
    default_verifier_image_runtime: MachineRuntimeSpec = field(
        default_factory=lambda: MachineRuntimeSpec(
            cpus=2,
            memory_mb=4096,
            storage_mb=10240,
            gpus=0,
            network=NetworkPolicy.DENY,
            startup_timeout=3600,
            cleanup_timeout=120,
        )
    )
    default_host_runtime: MachineRuntimeSpec = field(
        default_factory=lambda: MachineRuntimeSpec(
            cpus=1,
            memory_mb=8192,
            storage_mb=None,
            gpus=0,
            network=NetworkPolicy.DENY,
            startup_timeout=600,
            cleanup_timeout=60,
        )
    )
    runtime_by_backend: Mapping[Backend, MachineRuntimeSpec] = field(
        default_factory=lambda: {
            Backend.DAYTONA: MachineRuntimeSpec(
                cpus=2,
                memory_mb=4096,
                storage_mb=10240,
                gpus=0,
                network=NetworkPolicy.ALLOW,
                startup_timeout=3600,
                cleanup_timeout=120,
            ),
            Backend.LOCAL: MachineRuntimeSpec(
                cpus=1,
                memory_mb=8192,
                storage_mb=None,
                gpus=0,
                network=NetworkPolicy.DENY,
                startup_timeout=600,
                cleanup_timeout=60,
            ),
        }
    )


DEFAULT_ADMISSION_PROFILES: tuple[ShellboxAdmissionProfile, ...] = (
    ShellboxAdmissionProfile(platform=TargetPlatform.AMD64),
    ShellboxAdmissionProfile(platform=TargetPlatform.ARM64),
)


@dataclass(frozen=True)
class AdmissionFailure:
    task_id: str
    platform: str
    machine_role: str  # "task_machine" | "grader_machine"
    required_backend: str | None
    error: str


@dataclass(frozen=True)
class ShellboxAdmissionResult:
    tasks_checked: int
    platforms_checked: tuple[str, ...]
    failures: list[AdmissionFailure] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def summary(self) -> dict[str, Any]:
        return {
            "tasks_checked": self.tasks_checked,
            "platforms_checked": list(self.platforms_checked),
            "failure_count": len(self.failures),
            "failures": [asdict(f) for f in self.failures],
        }


def _extract_raw_taskcompendium_spec(task: TaskSpec) -> Mapping[str, Any] | None:
    raw = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
    if raw is None:
        raw = task.metadata.get("task_spec")
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, Mapping) else None
    return raw if isinstance(raw, Mapping) else None


def _needs_machine(env_dict: Mapping[str, Any]) -> bool:
    return any(
        env_dict.get(key) not in (None, (), [], {})
        for key in (
            "docker_image",
            "docker_build",
            "packages_lock",
            "package_spec",
            "command_semantics",
            "required_backend",
            "capabilities",
            "network",
            "services",
            "readiness",
        )
    )


def _local_matches_on_platform(spec: MachineSpec, platform: TargetPlatform) -> bool:
    if isinstance(spec.source, PreparedImage | RegistryImage):
        if platform is not TargetPlatform.AMD64:
            return False
        if spec.storage_mb is not None or spec.gpus:
            return False
        if isinstance(spec.source, RegistryImage) and _PINNED_DIGEST_RE.fullmatch(spec.source.reference) is None:
            return False
        origin = spec.source.source if isinstance(spec.source, PreparedImage) else spec.source
        reference = origin.reference if isinstance(origin, RegistryImage) else None
        capabilities = LINUX_PROCESS_CAPABILITIES | MachineCapability.RETAINED_COMMAND_CANCELLATION
        if spec.network is NetworkPolicy.DENY:
            capabilities |= MachineCapability.ISOLATED_LOOPBACK
        if spec.required_command_user in ROOT_IMAGE_USERS:
            capabilities |= MachineCapability.CUSTOM_USER
        return matches_execution_requirements(spec, capabilities=capabilities, image_reference=reference)
    return LocalMachineFactory().matches(spec)


def _daytona_matches(spec: MachineSpec) -> bool:
    """Static Daytona admission check mirroring DaytonaMachineFactory.matches without importing the optional SDK."""
    source = spec.source
    if not isinstance(source, DockerfileSource | DockerBuildContext | RegistryImage):
        return False
    user = spec.required_command_user
    if user is not None and user not in ROOT_IMAGE_USERS and ":" in user:
        return False
    if spec.network is NetworkPolicy.DENY and MachineCapability.NETWORK in spec.capabilities:
        return False
    reference = source.reference if isinstance(source, RegistryImage) else None
    return matches_execution_requirements(
        spec,
        capabilities=LINUX_PROCESS_CAPABILITIES | MachineCapability.CUSTOM_USER | MachineCapability.ISOLATED_LOOPBACK,
        image_reference=reference,
    )


def _backend_matches(backend: Backend, spec: MachineSpec, platform: TargetPlatform) -> bool:
    if backend is Backend.SHELLSIM:
        return ShellSimMachineFactory().matches(spec)
    if backend is Backend.DAYTONA:
        return _daytona_matches(spec)
    if backend is Backend.LOCAL:
        return _local_matches_on_platform(spec, platform)
    if backend is Backend.DOCKER:
        return DockerMachineFactory().matches(spec)
    if backend is Backend.GVISOR:
        return GvisorMachineFactory().matches(spec)
    return False


def _select_runtime(
    requirements: MachineRequirements,
    *,
    required_backend: Backend | None,
    machine_role: str,
    profile: ShellboxAdmissionProfile,
) -> MachineRuntimeSpec:
    if required_backend is not None and required_backend in profile.runtime_by_backend:
        return profile.runtime_by_backend[required_backend]
    if requirements.docker_image is not None or requirements.docker_build is not None:
        if machine_role == "grader_machine":
            return profile.default_verifier_image_runtime
        return profile.default_image_runtime
    return profile.default_host_runtime


def _check_environment_admission(
    *,
    task_id: str,
    machine_role: str,
    env_dict: Mapping[str, Any],
    profile: ShellboxAdmissionProfile,
) -> AdmissionFailure | None:
    raw_required_backend = env_dict.get("required_backend")
    required_backend: Backend | None = None
    if raw_required_backend is not None:
        try:
            required_backend = Backend(str(raw_required_backend))
        except ValueError as exc:
            return AdmissionFailure(
                task_id=task_id,
                platform=profile.platform.value,
                machine_role=machine_role,
                required_backend=str(raw_required_backend),
                error=f"Unknown required_backend {raw_required_backend!r}: {exc}",
            )

    filtered = {k: v for k, v in env_dict.items() if k in _MACHINE_REQUIREMENT_KEYS}
    try:
        requirements = MachineRequirements.model_validate(filtered)
        runtime = _select_runtime(
            requirements,
            required_backend=required_backend,
            machine_role=machine_role,
            profile=profile,
        )
        spec = machine_spec(requirements, runtime)
    except (UnsupportedMachineSpec, ValidationError, ValueError) as exc:
        return AdmissionFailure(
            task_id=task_id,
            platform=profile.platform.value,
            machine_role=machine_role,
            required_backend=required_backend.value if required_backend is not None else None,
            error=str(exc),
        )

    candidate_backends = (
        tuple(b for b in profile.backends if b is required_backend) if required_backend is not None else profile.backends
    )
    if any(_backend_matches(backend, spec, profile.platform) for backend in candidate_backends):
        return None

    backend_hint = f" (required_backend={required_backend.value})" if required_backend is not None else ""
    return AdmissionFailure(
        task_id=task_id,
        platform=profile.platform.value,
        machine_role=machine_role,
        required_backend=required_backend.value if required_backend is not None else None,
        error=(
            f"No Shellbox backend on {profile.platform.value} admits {type(spec.source).__name__} "
            f"with {spec.capabilities} and network={spec.network.value}{backend_hint}"
        ),
    )


def check_shellbox_admission(
    tasks: Sequence[TaskSpec],
    *,
    profiles: Sequence[ShellboxAdmissionProfile] = DEFAULT_ADMISSION_PROFILES,
) -> ShellboxAdmissionResult:
    """Statically verify every retained task's task_machine and grader_machine across target platforms."""
    failures: list[AdmissionFailure] = []
    for task in tasks:
        raw_spec = _extract_raw_taskcompendium_spec(task)
        if raw_spec is None:
            continue

        task_env = raw_spec.get("environment_requirements")
        grader = raw_spec.get("grader")
        placement = grader.get("placement") if isinstance(grader, Mapping) else None
        grader_env = placement.get("environment") if isinstance(placement, Mapping) else None

        for profile in profiles:
            if isinstance(task_env, Mapping) and _needs_machine(task_env):
                failure = _check_environment_admission(
                    task_id=task.task_id,
                    machine_role="task_machine",
                    env_dict=task_env,
                    profile=profile,
                )
                if failure is not None:
                    failures.append(failure)

            if isinstance(grader_env, Mapping) and _needs_machine(grader_env):
                failure = _check_environment_admission(
                    task_id=task.task_id,
                    machine_role="grader_machine",
                    env_dict=grader_env,
                    profile=profile,
                )
                if failure is not None:
                    failures.append(failure)

    return ShellboxAdmissionResult(
        tasks_checked=len(tasks),
        platforms_checked=tuple(p.platform.value for p in profiles),
        failures=failures,
    )


@dataclass(frozen=True)
class ControlFailure:
    task_id: str
    control_kind: str  # "noop" | "oracle" | "infra"
    reward: float | None
    exit_code: int | None
    stderr: str
    traceback: str = ""
    backend_log: str = ""


@dataclass(frozen=True)
class ControlRunResult:
    controls_tested: int
    noop_false_positives: int
    oracle_tested: int
    oracle_pass_rate: float | None
    failures: list[ControlFailure] = field(default_factory=list)

    @property
    def oracle_failures_only(self) -> bool:
        return bool(self.failures) and all(f.control_kind == "oracle" for f in self.failures)

    def summary(self) -> dict[str, Any]:
        return {
            "controls_tested": self.controls_tested,
            "noop_false_positives": self.noop_false_positives,
            "oracle_tested": self.oracle_tested,
            "oracle_pass_rate": self.oracle_pass_rate,
            "failure_count": len(self.failures),
            "failures": [asdict(f) for f in self.failures],
        }


@dataclass(frozen=True)
class FailureTriageDecision:
    task_id: str
    classification: TriageClassification
    signature: str
    diagnosis: str


@dataclass(frozen=True)
class TriageSummary:
    decisions: list[FailureTriageDecision] = field(default_factory=list)

    @property
    def source_causal_task_ids(self) -> set[str]:
        return {
            d.task_id for d in self.decisions if d.classification == TriageClassification.DETERMINISTIC_SOURCE_CAUSAL
        }

    @property
    def infra_action_items(self) -> list[InfraActionItem]:
        by_sig: dict[str, tuple[str, int]] = {}
        for d in self.decisions:
            if d.classification != TriageClassification.INFRA_OR_NON_SOURCE:
                continue
            prev_diag, prev_cnt = by_sig.get(d.signature, (d.diagnosis, 0))
            by_sig[d.signature] = (prev_diag, prev_cnt + 1)
        return [
            InfraActionItem(signature=sig, diagnosis=diag, affected_task_count=cnt)
            for sig, (diag, cnt) in sorted(by_sig.items())
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "decisions": [
                {
                    "task_id": d.task_id,
                    "classification": d.classification.value,
                    "signature": d.signature,
                    "diagnosis": d.diagnosis,
                }
                for d in self.decisions
            ]
        }


class RuntimeControlRunner(Protocol):
    """Executes deterministic no-op (+ oracle IFF has_oracle) controls at concurrency."""

    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> ControlRunResult: ...


class FailureTriageJudge(Protocol):
    """Mandatory LLM judge separating deterministic source failures from infra/non-source failures."""

    @property
    def model_pin(self) -> str: ...

    def judge(self, *, failures: list[ControlFailure], backend: str) -> TriageSummary: ...


def _commit_runtime_outcome(
    *,
    db: AtlasDb,
    lock: SourceLock,
    source: RLSource,
    run_id: UUID,
    stage_commit_sha: str,
    runtime_mode: ExecutionMode,
    input_pin: dict[str, Any],
    backend: str,
    has_oracle: bool,
    max_concurrency: int,
    retained_count: int,
    results: ControlRunResult,
    triage: TriageSummary,
    admission_platforms: Sequence[str],
    report_uri: str,
    report_sha256: str,
) -> StageReceipt | UnresolvableSourceInfraBlock:
    if triage.infra_action_items:
        with db.transaction() as tx:
            tx.record_ingest_action_items(
                run_id=run_id,
                source_id=source.source_id,
                stage=StageName.RUNTIME_CHECK,
                items=triage.infra_action_items,
                evidence_uri=report_uri,
                evidence_sha256=report_sha256,
            )
            tx.set_source_status(source.source_id, SourceStatus.PENDING)
            tx.release_source_lock(lock)
        return UnresolvableSourceInfraBlock(
            source_id=source.source_id,
            action_items=triage.infra_action_items,
            evidence_uri=report_uri,
        )

    dropped_ids = sorted(triage.source_causal_task_ids)
    remaining = retained_count - len(dropped_ids)
    if (runtime_mode == ExecutionMode.STRICT and dropped_ids) or remaining == 0:
        reason = "positive-control-failed" if results.oracle_failures_only else "grader-broken"
        return commit_stage_exclusion(
            db=db,
            lock=lock,
            source_id=source.source_id,
            stage=StageName.RUNTIME_CHECK,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref={
                "runtime_mode": runtime_mode.value,
                "report_uri": report_uri,
                "report_sha256": report_sha256,
            },
            exclusion_reason=reason,
        )

    if results.controls_tested <= 0:
        raise ValueError(
            f"Stage 6 runtime_check requires controls_tested > 0 for {source.source_id!r}, got {results.controls_tested}"
        )

    with db.transaction() as tx:
        tx.resolve_action_items(source.source_id, StageName.RUNTIME_CHECK)
        receipt = tx.insert_stage_receipt(
            source_id=source.source_id,
            stage=StageName.RUNTIME_CHECK,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref={
                "disposition": "pass",
                "runtime_mode": runtime_mode.value,
                "assigned_backend": backend,
                "controls_tested": results.controls_tested,
                "noop_false_positives": results.noop_false_positives,
                "oracle_status": "tested" if has_oracle else "not_available",
                "oracle_pass_rate": results.oracle_pass_rate,
                "dropped_task_ids": dropped_ids,
                "concurrency_tested": max_concurrency,
                "admission_platforms": list(admission_platforms),
                "report_uri": report_uri,
                "report_sha256": report_sha256,
            },
        )
        tx.release_source_lock(lock)
    return receipt


def run_runtime_check(
    *,
    db: AtlasDb,
    store: ObjectStore,
    runner: RuntimeControlRunner,
    triage_judge: FailureTriageJudge,
    source: RLSource,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    runtime_mode: ExecutionMode = ExecutionMode.PERMISSIVE,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    sample_size: int = DEFAULT_CONTROL_SAMPLE_SIZE,
    storage_root: str = DEFAULT_STORAGE_ROOT,
    admission_profiles: Sequence[ShellboxAdmissionProfile] = DEFAULT_ADMISSION_PROFILES,
) -> StageReceipt | UnresolvableSourceInfraBlock:
    """Execute Stage 6 (runtime_check) atomically for a single source."""
    with db.stage_lease(
        source_id=source.source_id,
        stage=StageName.RUNTIME_CHECK,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=RUNTIME_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source.source_id, StageName.RUNTIME_CHECK):
            return existing

        dedup = db.get_valid_receipt(source.source_id, StageName.DEDUP)
        env = db.get_valid_receipt(source.source_id, StageName.BUILD_ENV)
        if (
            dedup is None
            or env is None
            or dedup.output_ref.get("disposition") != "pass"
            or env.output_ref.get("disposition") != "pass"
        ):
            raise PrerequisiteMissingError("valid dedup and build_env receipts required")

        raw_rows = store.read_parquet_verified(
            dedup.output_ref["tasks_uri"],
            expected_sha256=dedup.output_ref["tasks_sha256"],
        )
        env_dropped = set(env.output_ref.get("dropped_task_ids") or ())
        retained = [TaskSpec.from_row(r) for r in raw_rows if str(r["task_id"]) not in env_dropped]
        report_path = str(StoragePath.parse(storage_root) / "runtime" / slug(source.source_id) / f"{run_id}.json")

        input_pin = {
            "dedup_receipt_id": str(dedup.receipt_id),
            "build_env_receipt_id": str(env.receipt_id),
            "grader_digest": source.grader.digest(),
            "runtime_mode": runtime_mode.value,
            "triage_judge_pin": triage_judge.model_pin,
            "admission_platforms": [p.platform.value for p in admission_profiles],
        }

        admission = check_shellbox_admission(retained, profiles=admission_profiles)
        if not admission.passed:
            report_uri, report_sha256 = store.write_json_immutable(
                report_path,
                {"admission": admission.summary()},
            )
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source.source_id,
                stage=StageName.RUNTIME_CHECK,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "runtime_mode": runtime_mode.value,
                    "admission": admission.summary(),
                    "report_uri": report_uri,
                    "report_sha256": report_sha256,
                },
                exclusion_reason="shellbox-admission-failed",
            )

        sample = seeded_sample(retained, n=min(sample_size, len(retained)), seed=0)

        has_oracle = bool(dedup.output_ref["has_oracle"])
        backend = str(dedup.output_ref["assigned_backend"])
        control_mode = ControlMode.NOOP_AND_ORACLE if has_oracle else ControlMode.NOOP_ONLY
        results = runner.run_controls(
            tasks=sample,
            env_output=env.output_ref,
            backend=backend,
            control_mode=control_mode,
            max_concurrency=max_concurrency,
        )

        triage = triage_judge.judge(failures=results.failures, backend=backend) if results.failures else TriageSummary()
        report_uri, report_sha256 = store.write_json_immutable(
            report_path,
            {"admission": admission.summary(), "controls": results.summary(), "triage": triage.summary()},
        )

        return _commit_runtime_outcome(
            db=db,
            lock=lock,
            source=source,
            run_id=run_id,
            stage_commit_sha=stage_commit_sha,
            runtime_mode=runtime_mode,
            input_pin=input_pin,
            backend=backend,
            has_oracle=has_oracle,
            max_concurrency=max_concurrency,
            retained_count=len(retained),
            results=results,
            triage=triage,
            admission_platforms=admission.platforms_checked,
            report_uri=report_uri,
            report_sha256=report_sha256,
        )
