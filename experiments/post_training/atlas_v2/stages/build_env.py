# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 5: build_env (multi-platform Shellbox admission, launch hygiene, Dockerfile builds, and live start smoke)."""

import base64
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID

from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.gvisor.machine import GvisorMachineFactory
from shellbox.backends.local.machine import ROOT_IMAGE_USERS, LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.image import DOCKERFILE, DockerBuildContext, DockerfileSource, PreparedImage, RegistryImage
from shellbox.machine import (
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
    UnsupportedMachineSpec,
    matches_execution_requirements,
)
from shellbox.requirements import MachineRequirements, MachineRuntimeSpec, machine_spec

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STARTUP_TIMEOUT,
    DEFAULT_STORAGE_ROOT,
    DOWNSTREAM_CASCADE,
    ExecutionMode,
    PrerequisiteMissingError,
    StageName,
    StageReceipt,
    TaskSpec,
    sha256_json,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.task_curation.environment import (
    dockerfile_instructions,
    dockerfile_lines,
)
from experiments.post_training.task_curation.environment_fidelity import FROM as DOCKERFILE_FROM_RE

BUILD_ENV_LEASE_TTL = 3600
STARTUP_TIMEOUT_SAFETY_FACTOR = 1.5
DAYTONA_MAX_SNAPSHOT_SIZE_GB = 5.0
TASKCOMPENDIUM_SPEC_KEY = "taskcompendium_spec"

_PINNED_DIGEST_RE = re.compile(r"[^\s]+@sha256:[0-9a-f]{64}")
_MACHINE_REQUIREMENT_KEYS = frozenset(MachineRequirements.model_fields)
_DOCKERFILE_ADD_RE = re.compile(r"^\s*ADD(?:\s|$)", re.IGNORECASE | re.MULTILINE)
_EXPLICIT_BASH_WRAPPER_RE = re.compile(r"^(?:exec\s+)?(?:/usr/bin/env\s+bash|(?:/usr)?/bin/bash|bash)\s+-[a-zA-Z]*c\b")
_BASH_ONLY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("set -o pipefail", re.compile(r"(?:^|[;&|\n]\s*)set\s+(?:-[a-zA-Z]*o\s+pipefail|-[a-zA-Z]+\s+-o\s+pipefail)\b")),
    ("source builtin", re.compile(r"(?:^|[;&|\n]\s*)source\s+\S")),
    ("[[ ... ]] conditional", re.compile(r"(?:^|[;&|\n]\s*|\bthen\s+|\bdo\s+|\bif\s+|\belif\s+)\[\[\s")),
    ("shopt builtin", re.compile(r"(?:^|[;&|\n]\s*)shopt\s")),
    ("process substitution", re.compile(r"[<>]\(")),
)
_AGENT_MACHINE_FORBIDDEN_KEYS = frozenset({"environment", "collect", "artifacts"})


class TargetPlatform(StrEnum):
    """Worker CPU architecture validated by Stage 5 static Shellbox admission."""

    AMD64 = "amd64"
    ARM64 = "arm64"


DEFAULT_DAYTONA_RUNTIME = MachineRuntimeSpec(
    cpus=2,
    memory_mb=4096,
    storage_mb=10240,
    gpus=0,
    network=NetworkPolicy.ALLOW,
    startup_timeout=3600,
    cleanup_timeout=120,
)
DEFAULT_VERIFIER_IMAGE_RUNTIME = MachineRuntimeSpec(
    cpus=2,
    memory_mb=4096,
    storage_mb=10240,
    gpus=0,
    network=NetworkPolicy.DENY,
    startup_timeout=3600,
    cleanup_timeout=120,
)
DEFAULT_LOCAL_HOST_RUNTIME = MachineRuntimeSpec(
    cpus=1,
    memory_mb=8192,
    storage_mb=None,
    gpus=0,
    network=NetworkPolicy.DENY,
    startup_timeout=600,
    cleanup_timeout=60,
)


@dataclass(frozen=True)
class ShellboxAdmissionProfile:
    """Configured Shellbox backend order and default runtime shapes for one worker architecture."""

    platform: TargetPlatform
    backends: tuple[Backend, ...] = (Backend.SHELLSIM, Backend.DAYTONA, Backend.LOCAL)
    default_image_runtime: MachineRuntimeSpec = DEFAULT_DAYTONA_RUNTIME
    default_verifier_image_runtime: MachineRuntimeSpec = DEFAULT_VERIFIER_IMAGE_RUNTIME
    default_host_runtime: MachineRuntimeSpec = DEFAULT_LOCAL_HOST_RUNTIME
    runtime_by_backend: Mapping[Backend, MachineRuntimeSpec] = field(
        default_factory=lambda: {
            Backend.DAYTONA: DEFAULT_DAYTONA_RUNTIME,
            Backend.LOCAL: DEFAULT_LOCAL_HOST_RUNTIME,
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
    failure_class: str = "backend_admission"


@dataclass(frozen=True)
class BackendStartTarget:
    """Deduplicated live-start probe signature extracted from admitted Stage 5 tasks."""

    signature_digest: str
    image: str
    backend: str
    platforms: tuple[str, ...]
    machine_role: str  # "task_machine" | "grader_machine"
    network: str
    setup_commands: tuple[str, ...] = ()
    execution_user: str | None = None
    cpus: int | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    declared_startup_timeout: float = DEFAULT_STARTUP_TIMEOUT
    sample_task_id: str = ""


@dataclass(frozen=True)
class BackendStartProbeResult:
    """Outcome of a Stage 5 live backend start + setup readiness probe."""

    signature_digest: str
    image: str
    backend: str
    machine_role: str
    status: str  # "ready" | "start_failed" | "setup_failed" | "timeout_undersized"
    startup_seconds: float
    declared_startup_timeout: float
    failure_class: str | None = None
    snapshot_name: str | None = None
    snapshot_size_gb: float | None = None
    error: str | None = None

    def to_row(self) -> dict[str, object]:
        return asdict(self)


class BackendStartProber(Protocol):
    """Probes live sandbox start and setup commands on the admitted Shellbox backend."""

    def probe_start(self, target: BackendStartTarget) -> BackendStartProbeResult: ...


@dataclass(frozen=True)
class ShellboxAdmissionResult:
    tasks_checked: int
    platforms_checked: tuple[str, ...]
    failures: list[AdmissionFailure] = field(default_factory=list)
    admitted_targets: tuple[BackendStartTarget, ...] = ()
    target_digests_by_task: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.failures

    def summary(self) -> dict[str, Any]:
        return {
            "tasks_checked": self.tasks_checked,
            "platforms_checked": list(self.platforms_checked),
            "failure_count": len(self.failures),
            "failures": [asdict(f) for f in self.failures],
            "admitted_target_count": len(self.admitted_targets),
        }


@dataclass(frozen=True)
class UniqueEnvSpec:
    env_digest: str
    dockerfile: str
    declared_startup_timeout: float


@dataclass(frozen=True)
class EnvBuildResult:
    env_digest: str
    status: str  # "ready" | "static_failed" | "build_failed" | "timeout_undersized"
    build_seconds: float
    startup_seconds: float
    declared_startup_timeout: float
    snapshot_name: str | None = None
    ghcr_uri: str | None = None
    error: str | None = None

    def to_row(self) -> dict[str, object]:
        return asdict(self)


class EnvBuilder(Protocol):
    """Builds a unique Dockerfile on Daytona (and optionally pushes to GHCR)."""

    def build_and_time(self, env: UniqueEnvSpec, *, push_ghcr: bool = False) -> EnvBuildResult: ...


def static_check_dockerfile(env: UniqueEnvSpec) -> str | None:
    """Reject empty Dockerfiles, missing/unpinned/:latest FROM images, --privileged, or non-positive startup timeout."""
    try:
        lines = dockerfile_lines(env.dockerfile)
        instructions = dockerfile_instructions(env.dockerfile)
    except ValueError as exc:
        return str(exc)

    if not lines:
        return "empty Dockerfile"

    from_images: list[str] = []
    for line, keyword in zip(lines, instructions, strict=True):
        if "--privileged" in line:
            return "forbidden --privileged flag in Dockerfile"
        if keyword != "FROM":
            continue
        tokens = line.split()[1:]
        while tokens and tokens[0].startswith("--"):
            tokens.pop(0)
        if tokens:
            from_images.append(tokens[0])
        elif match := DOCKERFILE_FROM_RE.match(line):
            from_images.append(match.group(1))

    if not from_images:
        return "Dockerfile missing FROM instruction"

    for image in from_images:
        if image.lower() == "scratch" or "@sha256:" in image:
            continue
        if ":" not in image:
            return f"unpinned base image {image!r} (must pin tag or @sha256 digest)"
        tag = image.rsplit(":", 1)[1].lower()
        if tag in ("", "latest"):
            return f"mutable base image tag {image!r} (must not use :latest)"

    if env.declared_startup_timeout <= 0:
        return f"declared_startup_timeout must be positive, got {env.declared_startup_timeout}"

    return None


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


def _decode_build_context_dockerfile(source: DockerBuildContext) -> str | None:
    for resource in source.files:
        if resource.path == DOCKERFILE:
            return base64.b64decode(resource.source.content_base64).decode("utf-8")
    return None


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
    if isinstance(source, DockerBuildContext):
        dockerfile_text = _decode_build_context_dockerfile(source)
        if dockerfile_text is None or _DOCKERFILE_ADD_RE.search(dockerfile_text) is not None:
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


def _first_executable_line(script: str) -> str:
    for raw_line in script.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        return stripped
    return ""


def _check_setup_commands_hygiene(
    *,
    task_id: str,
    machine_role: str,
    env_dict: Mapping[str, Any],
) -> list[AdmissionFailure]:
    raw_commands = env_dict.get("setup_commands")
    if not raw_commands:
        return []
    if not isinstance(raw_commands, Sequence) or isinstance(raw_commands, str | bytes):
        return [
            AdmissionFailure(
                task_id=task_id,
                platform="all",
                machine_role=machine_role,
                required_backend=_str_or_none(env_dict.get("required_backend")),
                error="setup_commands must be a sequence of shell command strings",
                failure_class="setup_shell_mismatch",
            )
        ]

    failures: list[AdmissionFailure] = []
    required_backend = _str_or_none(env_dict.get("required_backend"))
    for idx, command in enumerate(raw_commands):
        if not isinstance(command, str) or not command.strip():
            failures.append(
                AdmissionFailure(
                    task_id=task_id,
                    platform="all",
                    machine_role=machine_role,
                    required_backend=required_backend,
                    error=f"setup_commands[{idx}] is empty or non-string",
                    failure_class="setup_shell_mismatch",
                )
            )
            continue

        first_line = _first_executable_line(command)
        if _EXPLICIT_BASH_WRAPPER_RE.match(first_line):
            continue

        for label, pattern in _BASH_ONLY_PATTERNS:
            if pattern.search(command):
                failures.append(
                    AdmissionFailure(
                        task_id=task_id,
                        platform="all",
                        machine_role=machine_role,
                        required_backend=required_backend,
                        error=(
                            f"setup_commands[{idx}] uses Bash-only syntax ({label}) without an explicit "
                            f"Bash wrapper (taskcompendium runs setup_commands via 'sh -c'; wrap with "
                            f"'bash -lc <quoted-script>')"
                        ),
                        failure_class="setup_shell_mismatch",
                    )
                )
                break
    return failures


def _check_placement_and_judge_hygiene(
    *,
    task_id: str,
    task_env: Any,
    grader: Any,
) -> list[AdmissionFailure]:
    if not isinstance(grader, Mapping):
        return []
    placement = grader.get("placement")
    if not isinstance(placement, Mapping):
        return []

    failures: list[AdmissionFailure] = []
    placement_kind = placement.get("kind")
    if placement_kind == "agent_machine":
        stray = sorted(_AGENT_MACHINE_FORBIDDEN_KEYS.intersection(placement.keys()))
        if stray:
            failures.append(
                AdmissionFailure(
                    task_id=task_id,
                    platform="all",
                    machine_role="grader_machine",
                    required_backend=None,
                    error=f"AgentMachine placement forbids GraderMachine fields: {', '.join(stray)}",
                    failure_class="placement_mismatch",
                )
            )
        if not isinstance(task_env, Mapping) or not _needs_machine(task_env):
            failures.append(
                AdmissionFailure(
                    task_id=task_id,
                    platform="all",
                    machine_role="grader_machine",
                    required_backend=None,
                    error="AgentMachine placement requires a task_machine environment",
                    failure_class="placement_mismatch",
                )
            )
        return failures

    if placement_kind == "grader_machine":
        grader_env = placement.get("environment")
        if not isinstance(grader_env, Mapping):
            failures.append(
                AdmissionFailure(
                    task_id=task_id,
                    platform="all",
                    machine_role="grader_machine",
                    required_backend=None,
                    error="GraderMachine placement requires an environment mapping",
                    failure_class="placement_mismatch",
                )
            )
            return failures

        if grader_env.get("tool_providers"):
            failures.append(
                AdmissionFailure(
                    task_id=task_id,
                    platform="all",
                    machine_role="grader_machine",
                    required_backend=_str_or_none(grader_env.get("required_backend")),
                    error="GraderMachine environment cannot declare tool_providers",
                    failure_class="placement_mismatch",
                )
            )

        # Judged script graders reach the judge relay on 127.0.0.1 loopback and must not request network egress.
        if grader.get("judge") is not None:
            raw_network = grader_env.get("network")
            raw_caps = grader_env.get("capabilities") or ()
            requests_network = raw_network == NetworkPolicy.ALLOW.value or (
                isinstance(raw_caps, Sequence) and not isinstance(raw_caps, str | bytes) and "network" in raw_caps
            )
            if requests_network:
                failures.append(
                    AdmissionFailure(
                        task_id=task_id,
                        platform="all",
                        machine_role="grader_machine",
                        required_backend=_str_or_none(grader_env.get("required_backend")),
                        error=(
                            "Judged grader requests network egress (network=allow or 'network' capability); "
                            "judge relay runs on loopback 127.0.0.1 and local verifier backends require network=deny"
                        ),
                        failure_class="network_policy_conflict",
                    )
                )
        return failures

    if placement_kind is not None:
        failures.append(
            AdmissionFailure(
                task_id=task_id,
                platform="all",
                machine_role="grader_machine",
                required_backend=None,
                error=f"Unknown grader placement kind {placement_kind!r}",
                failure_class="placement_mismatch",
            )
        )
    return failures


def _str_or_none(value: Any) -> str | None:
    return str(value) if value is not None else None


def _classify_admission_failure(
    *,
    spec: MachineSpec,
    required_backend: Backend | None,
    profile: ShellboxAdmissionProfile,
) -> str:
    if (
        profile.platform is TargetPlatform.ARM64
        and isinstance(spec.source, PreparedImage | RegistryImage)
        and (required_backend is Backend.LOCAL or _local_matches_on_platform(spec, TargetPlatform.AMD64))
    ):
        return "arm64_arch_rejection"
    user = spec.required_command_user
    if user is not None and user not in ROOT_IMAGE_USERS:
        if ":" in user or required_backend is Backend.LOCAL:
            return "user_alias_mismatch"
    if spec.network is NetworkPolicy.DENY and MachineCapability.NETWORK in spec.capabilities:
        return "network_policy_conflict"
    if isinstance(spec.source, DockerBuildContext):
        dockerfile_text = _decode_build_context_dockerfile(spec.source)
        if dockerfile_text is None or _DOCKERFILE_ADD_RE.search(dockerfile_text) is not None:
            return "image_hygiene"
    return "backend_admission"


@dataclass(frozen=True)
class _AdmittedEnvironment:
    backend: Backend
    spec: MachineSpec


def _check_environment_admission(
    *,
    task_id: str,
    machine_role: str,
    env_dict: Mapping[str, Any],
    profile: ShellboxAdmissionProfile,
) -> tuple[_AdmittedEnvironment | None, AdmissionFailure | None]:
    raw_required_backend = env_dict.get("required_backend")
    required_backend: Backend | None = None
    if raw_required_backend is not None:
        try:
            required_backend = Backend(str(raw_required_backend))
        except ValueError as exc:
            return None, AdmissionFailure(
                task_id=task_id,
                platform=profile.platform.value,
                machine_role=machine_role,
                required_backend=str(raw_required_backend),
                error=f"Unknown required_backend {raw_required_backend!r}: {exc}",
                failure_class="backend_admission",
            )

    filtered = {k: v for k, v in env_dict.items() if k in _MACHINE_REQUIREMENT_KEYS}
    try:
        requirements = MachineRequirements.model_validate(filtered)
        if requirements.docker_build is not None:
            dockerfile_text = _decode_build_context_dockerfile(requirements.docker_build)
            if dockerfile_text is None:
                return None, AdmissionFailure(
                    task_id=task_id,
                    platform=profile.platform.value,
                    machine_role=machine_role,
                    required_backend=required_backend.value if required_backend is not None else None,
                    error="docker_build context is missing Dockerfile",
                    failure_class="image_hygiene",
                )
            df_err = static_check_dockerfile(
                UniqueEnvSpec(
                    env_digest="inline",
                    dockerfile=dockerfile_text,
                    declared_startup_timeout=DEFAULT_STARTUP_TIMEOUT,
                )
            )
            if df_err is not None:
                return None, AdmissionFailure(
                    task_id=task_id,
                    platform=profile.platform.value,
                    machine_role=machine_role,
                    required_backend=required_backend.value if required_backend is not None else None,
                    error=f"docker_build Dockerfile failed static check: {df_err}",
                    failure_class="image_hygiene",
                )

        runtime = _select_runtime(
            requirements,
            required_backend=required_backend,
            machine_role=machine_role,
            profile=profile,
        )
        spec = machine_spec(requirements, runtime)
    except (UnsupportedMachineSpec, ValidationError, ValueError) as exc:
        err_text = str(exc)
        if "network" in err_text.lower():
            failure_class = "network_policy_conflict"
        elif "docker_image" in err_text or "sha256" in err_text:
            failure_class = "image_hygiene"
        else:
            failure_class = "backend_admission"
        return None, AdmissionFailure(
            task_id=task_id,
            platform=profile.platform.value,
            machine_role=machine_role,
            required_backend=required_backend.value if required_backend is not None else None,
            error=err_text,
            failure_class=failure_class,
        )

    candidate_backends = (
        tuple(b for b in profile.backends if b is required_backend) if required_backend is not None else profile.backends
    )
    for backend in candidate_backends:
        if _backend_matches(backend, spec, profile.platform):
            return _AdmittedEnvironment(backend=backend, spec=spec), None

    backend_hint = f" (required_backend={required_backend.value})" if required_backend is not None else ""
    failure_class = _classify_admission_failure(spec=spec, required_backend=required_backend, profile=profile)
    return None, AdmissionFailure(
        task_id=task_id,
        platform=profile.platform.value,
        machine_role=machine_role,
        required_backend=required_backend.value if required_backend is not None else None,
        error=(
            f"No Shellbox backend on {profile.platform.value} admits {type(spec.source).__name__} "
            f"with {spec.capabilities} and network={spec.network.value}{backend_hint}"
        ),
        failure_class=failure_class,
    )


def _source_image_identifier(spec: MachineSpec, env_dict: Mapping[str, Any]) -> str:
    if isinstance(spec.source, RegistryImage):
        return spec.source.reference
    if isinstance(spec.source, DockerBuildContext):
        return "docker_build:sha256:" + sha256_json(env_dict.get("docker_build"))
    if isinstance(spec.source, DockerfileSource):
        return f"dockerfile:{spec.source.dockerfile}"
    if isinstance(spec.source, PackageSpec):
        return "package_spec"
    return "host"


def check_shellbox_admission(
    tasks: Sequence[TaskSpec],
    *,
    profiles: Sequence[ShellboxAdmissionProfile] = DEFAULT_ADMISSION_PROFILES,
) -> ShellboxAdmissionResult:
    """Statically verify every retained task's machines, placement, and setup shell across target platforms."""
    failures: list[AdmissionFailure] = []
    targets_by_sig: dict[str, BackendStartTarget] = {}
    platforms_by_sig: dict[str, list[str]] = {}
    digests_by_task: dict[str, list[str]] = {}

    for task in tasks:
        raw_spec = _extract_raw_taskcompendium_spec(task)
        if raw_spec is None:
            continue

        task_env = raw_spec.get("environment_requirements")
        grader = raw_spec.get("grader")
        placement = grader.get("placement") if isinstance(grader, Mapping) else None
        grader_env = placement.get("environment") if isinstance(placement, Mapping) else None

        failures.extend(_check_placement_and_judge_hygiene(task_id=task.task_id, task_env=task_env, grader=grader))
        if isinstance(task_env, Mapping):
            failures.extend(
                _check_setup_commands_hygiene(task_id=task.task_id, machine_role="task_machine", env_dict=task_env)
            )
        if isinstance(grader_env, Mapping):
            failures.extend(
                _check_setup_commands_hygiene(task_id=task.task_id, machine_role="grader_machine", env_dict=grader_env)
            )

        timeout = task.declared_startup_timeout if task.declared_startup_timeout is not None else DEFAULT_STARTUP_TIMEOUT
        env_roles: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(task_env, Mapping) and _needs_machine(task_env):
            env_roles.append(("task_machine", task_env))
        if isinstance(grader_env, Mapping) and _needs_machine(grader_env):
            env_roles.append(("grader_machine", grader_env))

        for profile in profiles:
            for machine_role, env_dict in env_roles:
                admitted, failure = _check_environment_admission(
                    task_id=task.task_id,
                    machine_role=machine_role,
                    env_dict=env_dict,
                    profile=profile,
                )
                if failure is not None:
                    failures.append(failure)
                    continue
                assert admitted is not None
                raw_setup = env_dict.get("setup_commands") or ()
                setup_cmds = (
                    tuple(str(c) for c in raw_setup)
                    if isinstance(raw_setup, Sequence) and not isinstance(raw_setup, str | bytes)
                    else ()
                )
                image = _source_image_identifier(admitted.spec, env_dict)
                sig_payload = {
                    "image": image,
                    "backend": admitted.backend.value,
                    "machine_role": machine_role,
                    "network": admitted.spec.network.value,
                    "setup_commands": list(setup_cmds),
                    "execution_user": admitted.spec.required_command_user,
                    "cpus": admitted.spec.cpus,
                    "memory_mb": admitted.spec.memory_mb,
                    "storage_mb": admitted.spec.storage_mb,
                }
                sig_digest = sha256_json(sig_payload)[:16]
                plat_list = platforms_by_sig.setdefault(sig_digest, [])
                if profile.platform.value not in plat_list:
                    plat_list.append(profile.platform.value)
                existing_target = targets_by_sig.get(sig_digest)
                if existing_target is None or timeout < existing_target.declared_startup_timeout:
                    targets_by_sig[sig_digest] = BackendStartTarget(
                        signature_digest=sig_digest,
                        image=image,
                        backend=admitted.backend.value,
                        platforms=tuple(plat_list),
                        machine_role=machine_role,
                        network=admitted.spec.network.value,
                        setup_commands=setup_cmds,
                        execution_user=admitted.spec.required_command_user,
                        cpus=admitted.spec.cpus,
                        memory_mb=admitted.spec.memory_mb,
                        storage_mb=admitted.spec.storage_mb,
                        declared_startup_timeout=timeout,
                        sample_task_id=existing_target.sample_task_id if existing_target is not None else task.task_id,
                    )
                else:
                    targets_by_sig[sig_digest] = replace(existing_target, platforms=tuple(plat_list))
                task_sigs = digests_by_task.setdefault(task.task_id, [])
                if sig_digest not in task_sigs:
                    task_sigs.append(sig_digest)

    return ShellboxAdmissionResult(
        tasks_checked=len(tasks),
        platforms_checked=tuple(p.platform.value for p in profiles),
        failures=failures,
        admitted_targets=tuple(targets_by_sig.values()),
        target_digests_by_task={tid: tuple(sigs) for tid, sigs in digests_by_task.items()},
    )


def _extract_unique_envs(tasks: list[TaskSpec]) -> list[UniqueEnvSpec]:
    by_digest: dict[str, UniqueEnvSpec] = {}
    for task in tasks:
        if task.dockerfile is None or task.env_digest is None:
            continue
        timeout = task.declared_startup_timeout if task.declared_startup_timeout is not None else DEFAULT_STARTUP_TIMEOUT
        existing = by_digest.get(task.env_digest)
        if existing is None or timeout < existing.declared_startup_timeout:
            by_digest[task.env_digest] = UniqueEnvSpec(
                env_digest=task.env_digest,
                dockerfile=task.dockerfile,
                declared_startup_timeout=timeout,
            )
    return list(by_digest.values())


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


@dataclass(frozen=True)
class _PartitionedEnvBuilds:
    all_results: list[EnvBuildResult]
    ready: list[EnvBuildResult]
    failed: list[EnvBuildResult]


def _build_and_partition_envs(
    unique_envs: list[UniqueEnvSpec],
    *,
    builder: EnvBuilder,
    build_mode: ExecutionMode,
    push_ghcr: bool,
) -> _PartitionedEnvBuilds:
    static_ok: list[UniqueEnvSpec] = []
    static_failed: list[EnvBuildResult] = []
    for env in unique_envs:
        err = static_check_dockerfile(env)
        if err is not None:
            static_failed.append(
                EnvBuildResult(
                    env_digest=env.env_digest,
                    status="static_failed",
                    build_seconds=0.0,
                    startup_seconds=0.0,
                    declared_startup_timeout=env.declared_startup_timeout,
                    error=err,
                )
            )
        else:
            static_ok.append(env)

    build_results: list[EnvBuildResult] = []
    if build_mode == ExecutionMode.PERMISSIVE or not static_failed:
        for env in static_ok:
            res = builder.build_and_time(env, push_ghcr=push_ghcr)
            if (
                res.status == "ready"
                and res.declared_startup_timeout < res.startup_seconds * STARTUP_TIMEOUT_SAFETY_FACTOR
            ):
                res = EnvBuildResult(
                    env_digest=res.env_digest,
                    status="timeout_undersized",
                    build_seconds=res.build_seconds,
                    startup_seconds=res.startup_seconds,
                    declared_startup_timeout=res.declared_startup_timeout,
                    ghcr_uri=res.ghcr_uri,
                    error=(
                        f"declared_startup_timeout={res.declared_startup_timeout} < "
                        f"{STARTUP_TIMEOUT_SAFETY_FACTOR}x measured startup={res.startup_seconds}"
                    ),
                )
            build_results.append(res)

    all_results = [*build_results, *static_failed]
    ready = [r for r in build_results if r.status == "ready"]
    failed = [r for r in all_results if r.status != "ready"]
    return _PartitionedEnvBuilds(all_results=all_results, ready=ready, failed=failed)


def _probe_admitted_targets(
    targets: Sequence[BackendStartTarget],
    *,
    prober: BackendStartProber,
    max_daytona_snapshot_size_gb: float = DAYTONA_MAX_SNAPSHOT_SIZE_GB,
) -> list[BackendStartProbeResult]:
    results: list[BackendStartProbeResult] = []
    for target in targets:
        res = prober.probe_start(target)
        if (
            res.status == "ready"
            and res.backend == Backend.DAYTONA.value
            and res.snapshot_size_gb is not None
            and res.snapshot_size_gb > max_daytona_snapshot_size_gb
        ):
            res = BackendStartProbeResult(
                signature_digest=res.signature_digest,
                image=res.image,
                backend=res.backend,
                machine_role=res.machine_role,
                status="start_failed",
                startup_seconds=res.startup_seconds,
                declared_startup_timeout=res.declared_startup_timeout,
                failure_class="snapshot_size_exceeded",
                snapshot_name=res.snapshot_name,
                snapshot_size_gb=res.snapshot_size_gb,
                error=(
                    f"Snapshot size ({res.snapshot_size_gb:.2f}GB) exceeds maximum allowed size of "
                    f"{max_daytona_snapshot_size_gb:g}GB"
                ),
            )
        elif (
            res.status == "ready" and res.declared_startup_timeout < res.startup_seconds * STARTUP_TIMEOUT_SAFETY_FACTOR
        ):
            res = BackendStartProbeResult(
                signature_digest=res.signature_digest,
                image=res.image,
                backend=res.backend,
                machine_role=res.machine_role,
                status="timeout_undersized",
                startup_seconds=res.startup_seconds,
                declared_startup_timeout=res.declared_startup_timeout,
                failure_class="startup_timeout",
                snapshot_name=res.snapshot_name,
                snapshot_size_gb=res.snapshot_size_gb,
                error=(
                    f"declared_startup_timeout={res.declared_startup_timeout} < "
                    f"1.5x measured startup={res.startup_seconds}"
                ),
            )
        results.append(res)
    return results


def run_build_env(
    *,
    db: AtlasDb,
    store: ObjectStore,
    builder: EnvBuilder,
    source_id: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    build_mode: ExecutionMode = ExecutionMode.PERMISSIVE,
    push_ghcr: bool = False,
    storage_root: str = DEFAULT_STORAGE_ROOT,
    admission_profiles: Sequence[ShellboxAdmissionProfile] = DEFAULT_ADMISSION_PROFILES,
    start_prober: BackendStartProber | None = None,
) -> StageReceipt:
    """Execute Stage 5 (build_env) atomically for a single source."""
    with db.stage_lease(
        source_id=source_id,
        stage=StageName.BUILD_ENV,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=BUILD_ENV_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source_id, StageName.BUILD_ENV):
            return existing

        dedup = db.get_valid_receipt(source_id, StageName.DEDUP)
        if dedup is None or dedup.output_ref.get("disposition") != "pass":
            raise PrerequisiteMissingError("valid dedup receipt required")

        raw_rows = store.read_parquet_verified(
            dedup.output_ref["tasks_uri"],
            expected_sha256=dedup.output_ref["tasks_sha256"],
        )
        tasks = [TaskSpec.from_row(r) for r in raw_rows]
        input_pin = {
            "dedup_receipt_id": str(dedup.receipt_id),
            "build_mode": build_mode.value,
            "push_ghcr": push_ghcr,
            "admission_platforms": [p.platform.value for p in admission_profiles],
        }

        # Gate 5A: Multi-platform Shellbox admission + static launch-readiness hygiene across all tasks.
        admission = check_shellbox_admission(tasks, profiles=admission_profiles)
        if not admission.passed:
            report_path = str(
                StoragePath.parse(storage_root) / "envs" / slug(source_id) / str(run_id) / "admission-report.json"
            )
            report_uri, report_sha256 = store.write_json_immutable(
                report_path,
                {"admission": admission.summary()},
            )
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source_id,
                stage=StageName.BUILD_ENV,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "kind": "admission_failed",
                    "build_mode": build_mode.value,
                    "admission": admission.summary(),
                    "admission_report_uri": report_uri,
                    "admission_report_sha256": report_sha256,
                    "retained_tasks": 0,
                },
                exclusion_reason="shellbox-admission-failed",
            )

        # Gate 5B: Dockerfile static checks, Daytona builds, and cold-start timing.
        unique_envs = _extract_unique_envs(tasks)
        all_results: list[EnvBuildResult] = []
        ready_envs: list[EnvBuildResult] = []
        failed_envs: list[EnvBuildResult] = []
        builds_uri: str | None = None
        builds_sha256: str | None = None
        env_dropped_ids: set[str] = set()

        if unique_envs:
            partitioned = _build_and_partition_envs(
                unique_envs,
                builder=builder,
                build_mode=build_mode,
                push_ghcr=push_ghcr,
            )
            all_results, ready_envs, failed_envs = partitioned.all_results, partitioned.ready, partitioned.failed
            ready_digests = {r.env_digest for r in ready_envs}
            env_dropped_ids = {
                t.task_id for t in tasks if t.env_digest is not None and t.env_digest not in ready_digests
            }
            builds_path = str(
                StoragePath.parse(storage_root) / "envs" / slug(source_id) / str(run_id) / "env-builds.parquet"
            )
            builds_uri, builds_sha256 = store.write_parquet_immutable(builds_path, [r.to_row() for r in all_results])

            if (build_mode == ExecutionMode.STRICT and failed_envs) or (len(tasks) - len(env_dropped_ids)) == 0:
                only_timeout = bool(failed_envs) and all(r.status == "timeout_undersized" for r in failed_envs)
                reason = "environment-timeout-undersized" if only_timeout else "environment-build-failed"
                return commit_stage_exclusion(
                    db=db,
                    lock=lock,
                    source_id=source_id,
                    stage=StageName.BUILD_ENV,
                    stage_commit_sha=stage_commit_sha,
                    input_pin=input_pin,
                    output_ref={
                        "kind": "daytona_builds",
                        "build_mode": build_mode.value,
                        "admission_platforms": list(admission.platforms_checked),
                        "unique_envs": len(unique_envs),
                        "passed_envs": len(ready_envs),
                        "failed_envs": len(failed_envs),
                        "retained_tasks": 0,
                        "env_builds_uri": builds_uri,
                        "env_builds_sha256": builds_sha256,
                    },
                    exclusion_reason=reason,
                )

        # Gate 5C: Live backend start smoke on each distinct admitted signature of retained tasks.
        probe_results: list[BackendStartProbeResult] = []
        failed_probes: list[BackendStartProbeResult] = []
        probes_uri: str | None = None
        probes_sha256: str | None = None
        probe_dropped_ids: set[str] = set()

        if start_prober is not None and admission.admitted_targets:
            retained_sigs = {
                sig
                for task in tasks
                if task.task_id not in env_dropped_ids
                for sig in admission.target_digests_by_task.get(task.task_id, ())
            }
            active_targets = [t for t in admission.admitted_targets if t.signature_digest in retained_sigs]
            if active_targets:
                probe_results = _probe_admitted_targets(active_targets, prober=start_prober)
                failed_probes = [r for r in probe_results if r.status != "ready"]
                failed_sigs = {r.signature_digest for r in failed_probes}
                probe_dropped_ids = {
                    task.task_id
                    for task in tasks
                    if task.task_id not in env_dropped_ids
                    and any(sig in failed_sigs for sig in admission.target_digests_by_task.get(task.task_id, ()))
                }
                probes_path = str(
                    StoragePath.parse(storage_root) / "envs" / slug(source_id) / str(run_id) / "start-probes.parquet"
                )
                probes_uri, probes_sha256 = store.write_parquet_immutable(
                    probes_path, [r.to_row() for r in probe_results]
                )

        dropped_task_ids = sorted(env_dropped_ids | probe_dropped_ids)
        retained_count = len(tasks) - len(dropped_task_ids)

        if (build_mode == ExecutionMode.STRICT and failed_probes) or (failed_probes and retained_count == 0):
            only_timeout = all(r.status == "timeout_undersized" for r in failed_probes)
            reason = "environment-timeout-undersized" if only_timeout else "backend-start-failed"
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source_id,
                stage=StageName.BUILD_ENV,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "kind": "start_probe_failed",
                    "build_mode": build_mode.value,
                    "admission_platforms": list(admission.platforms_checked),
                    "unique_envs": len(unique_envs),
                    "passed_envs": len(ready_envs),
                    "failed_envs": len(failed_envs),
                    "start_probes_checked": len(probe_results),
                    "start_probes_failed": len(failed_probes),
                    "retained_tasks": 0,
                    "env_builds_uri": builds_uri,
                    "env_builds_sha256": builds_sha256,
                    "start_probes_uri": probes_uri,
                    "start_probes_sha256": probes_sha256,
                },
                exclusion_reason=reason,
            )

        kind = "daytona_builds" if unique_envs else ("backend_probed" if probe_results else "image_free")
        output_ref: dict[str, Any] = {
            "disposition": "pass",
            "kind": kind,
            "build_mode": build_mode.value,
            "admission_platforms": list(admission.platforms_checked),
            "unique_envs": len(unique_envs),
            "passed_envs": len(ready_envs),
            "failed_envs": len(failed_envs),
            "start_probes_checked": len(probe_results),
            "start_probes_failed": len(failed_probes),
            "retained_tasks": retained_count,
            "dropped_tasks": len(dropped_task_ids),
            "dropped_task_ids": dropped_task_ids,
        }
        if unique_envs:
            output_ref.update(
                {
                    "p50_build_seconds": _percentile([r.build_seconds for r in ready_envs], 50.0),
                    "max_build_seconds": max((r.build_seconds for r in ready_envs), default=0.0),
                    "max_startup_seconds": max((r.startup_seconds for r in ready_envs), default=0.0),
                    "env_builds_uri": builds_uri,
                    "env_builds_sha256": builds_sha256,
                }
            )
        if probe_results:
            output_ref.update(
                {
                    "start_probes_uri": probes_uri,
                    "start_probes_sha256": probes_sha256,
                    "max_probe_startup_seconds": max(
                        (r.startup_seconds for r in probe_results if r.status == "ready"),
                        default=0.0,
                    ),
                }
            )

        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.BUILD_ENV,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref=output_ref,
            )
            if builds_sha256 is not None:
                tx.revoke_downstream_if_output_changed(
                    source_id=source_id,
                    by_stage=StageName.BUILD_ENV,
                    stages=DOWNSTREAM_CASCADE[StageName.BUILD_ENV],
                    output_key="env_builds_sha256",
                    new_value=builds_sha256,
                )
            elif probes_sha256 is not None:
                tx.revoke_downstream_if_output_changed(
                    source_id=source_id,
                    by_stage=StageName.BUILD_ENV,
                    stages=DOWNSTREAM_CASCADE[StageName.BUILD_ENV],
                    output_key="start_probes_sha256",
                    new_value=probes_sha256,
                )
            tx.release_source_lock(lock)
        return receipt
