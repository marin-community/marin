# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count the distinct Daytona snapshots a task cohort provisions.

Measurement runs the production naming path: each pinned task's environment
is materialized to a build context, the shellbox ``MachineSpec`` is built
through Harbor's own task-config mapping, and the snapshot name comes from
``shellbox.backends.daytona.snapshot.snapshot_request_for_spec`` — the same function
the Daytona factory uses to name and create snapshots. A task the production
validation rejects is counted as a failure and reported; it is not
Daytona-safe. No Daytona API calls are made.
"""

import base64
import io
import json
import tarfile
import tempfile
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import (
    HostImage,
    MachineSpec,
    NetworkPolicy,
    UnsupportedMachineSpec,
)
from shellbox.survey import ProbeRequirements
from taskcompendium.harbor.adapter import ARCHIVED_SOURCE_CONFIG

from experiments.post_training.task_curation.task_tars import open_task_tar

ENVIRONMENT_PREFIX = "environment/"
DOCKERFILE = "Dockerfile"


@dataclass
class SnapshotIdentityCount:
    """Distinct production snapshot names with per-name cohort sizes."""

    distinct: int
    sizes: dict[str, int] = field(default_factory=dict)
    failures: list[tuple[str, str]] = field(default_factory=list)
    # Tasks whose declared execution requirements the Daytona backend refuses, so a
    # snapshot count alone must not call them safe.
    execution_failures: list[tuple[str, str]] = field(default_factory=list)


def _write_context(root: Path, name: str, content: bytes, mode: int = 0o644) -> None:
    """Stage one context entry with the mode the extracted task tree carries."""
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    target.chmod(mode & 0o7777)


def _unpack_environment(payload: bytes) -> tuple[list[tuple[str, bytes, int]], bytes | None]:
    """The extracted ``environment/`` entries and the task's own ``task.toml``."""
    entries: list[tuple[str, bytes, int]] = []
    task_toml: bytes | None = None
    with open_task_tar(payload) as archive:
        for member in archive.getmembers():
            if member.isdir() or member.issym():
                continue
            if member.name in {"task.toml", "./task.toml"}:
                task_toml = archive.extractfile(member).read()
                continue
            if member.name.startswith(ENVIRONMENT_PREFIX):
                entries.append((member.name[len(ENVIRONMENT_PREFIX) :], archive.extractfile(member).read(), member.mode))
    return entries, task_toml


def _registry_identity(reference: str) -> str:
    """Production snapshot name for a registry reference with default resources."""
    from shellbox.backends.daytona.snapshot import snapshot_request_for_spec  # noqa: PLC0415

    return snapshot_request_for_spec(MachineSpec(source=RegistryImage(reference))).name


def count_task_identities(tasks: Iterable[tuple[str, bytes]]) -> SnapshotIdentityCount:
    """Count snapshot identities for native cohort tars, one per task."""
    # Harbor's optional runtime is needed only for a requested native probe.
    from harbor.environments.daytona import machine_spec  # noqa: PLC0415
    from harbor_config.models.task.config import EnvironmentConfig  # noqa: PLC0415
    from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415
    from shellbox.backends.daytona.snapshot import snapshot_request_for_spec  # noqa: PLC0415

    sizes: Counter[str] = Counter()
    failures: list[tuple[str, str]] = []
    factory = DaytonaMachineFactory()
    for task_id, payload in tasks:
        entries, task_toml = _unpack_environment(payload)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                for name, content, mode in entries:
                    _write_context(Path(tmp), name, content, mode)
                document = tomllib.loads(task_toml.decode(errors="replace")) if task_toml is not None else {}
                config = EnvironmentConfig.model_validate(document.get("environment") or {})
                if not config.docker_image and not (Path(tmp) / DOCKERFILE).exists():
                    raise UnsupportedMachineSpec(f"missing {ENVIRONMENT_PREFIX}{DOCKERFILE}")
                spec = machine_spec(
                    config,
                    Path(tmp),
                    {},
                    cpus=config.cpus,
                    memory_mb=config.memory_mb,
                    storage_mb=config.storage_mb,
                )
                factory.check_environment(ProbeRequirements(), spec)
                if config.gpus:
                    raise UnsupportedMachineSpec("Native Harbor's Daytona mapping does not carry the requested GPUs")
                name = snapshot_request_for_spec(spec).name
            except UnsupportedMachineSpec as error:
                failures.append((task_id, str(error)))
                continue
            sizes[name] += 1
    return SnapshotIdentityCount(
        distinct=len(sizes), sizes=dict(sizes), failures=failures, execution_failures=list(failures)
    )


def carries_native_task_config(task: Mapping) -> bool:
    """Whether a serialized task keeps its original native ``task.toml`` anywhere.

    The retired ``harbor`` tag marked these rows; the computed fact is the same:
    a native row carries its task configuration either as the delivered verifier
    resource (an original Harbor package) or in the oracle-archived repair form
    (:data:`ARCHIVED_SOURCE_CONFIG`) that :func:`native_task_toml` resolves.
    """
    resources = task.get("resources", {})
    return any(
        row["path"] == "task.toml" or row["path"] == ARCHIVED_SOURCE_CONFIG
        for row in (*resources.get("verifier", ()), *resources.get("oracle", ()))
    )


def is_delivered_native_task(task: Mapping) -> bool:
    """Whether a serialized task is an original native package a machine slot must honor.

    The retired ``harbor`` tag's census meaning: the grader delegates to the
    package (``NoGrader``), the delivered verifier keeps the original
    task-directory layout, and the agent machine is provisioned from the
    package's own ``task.toml``. A rebuilt grader that took over grading —
    cli-gym's parser verifier, an archived repair — resolves shapes the same
    way but never borrows the native agent image.

    This is the serialized-row form of
    :func:`taskcompendium.harbor.native_package.is_native_harbor_task`, whose
    TaskSpec form additionally requires the complete original layout
    (``instruction.md``, ``tests/test.sh``) before a fresh export. Census rows
    carry whatever layout their release shipped with, so the dict form checks
    the grader delegation and the delivered ``task.toml`` only; the layout
    check belongs to the export gate, not the census.
    """
    if (task.get("grader") or {}).get("kind") != "none":
        return False
    resources = task.get("resources", {})
    return any(row["path"] == "task.toml" for row in resources.get("verifier", ()))


def native_task_toml(task: Mapping) -> bytes:
    # Native counting is also used in Harbor's standalone optional-dependency environment.
    from taskcompendium.harbor.adapter import source_task_configurations  # noqa: PLC0415
    from taskcompendium.models import TaskResource, TaskSpec  # noqa: PLC0415
    from taskcompendium.runtime.resources import resource_bytes  # noqa: PLC0415

    if any(row["path"] == ARCHIVED_SOURCE_CONFIG for row in task["resources"].get("oracle", ())):
        parsed = TaskSpec.model_validate_json(json.dumps(task))
        configurations = source_task_configurations(parsed)
        if len(configurations) != 1:
            raise ValueError(f"{parsed.id}: expected one archived source task configuration")
        return resource_bytes(configurations[0])
    delivered = [row for row in task["resources"]["verifier"] if row["path"] == "task.toml"]
    if delivered:
        return resource_bytes(TaskResource.model_validate(delivered[0]))
    # A root-delivery repair archives the original package beside the delivered grader;
    # the adapter accepts it only under the declared delivery contract.
    if not any(row["path"] == ARCHIVED_SOURCE_CONFIG for row in task["resources"].get("verifier", ())):
        raise ValueError(
            "harbor-tagged task carries neither the delivered nor the archived source configuration: "
            f"{task.get('id')}"
        )
    parsed = TaskSpec.model_validate_json(json.dumps(task))
    configurations = source_task_configurations(parsed)
    if len(configurations) != 1:
        raise ValueError(f"{parsed.id}: expected one archived source task configuration")
    return resource_bytes(configurations[0])


def count_native_spec_identities(tasks: Iterable[tuple[str, Mapping]]) -> SnapshotIdentityCount:
    """Count lossless Harbor envelopes through their unchanged native files and task.toml."""
    from harbor_config.models.task.config import EnvironmentConfig  # noqa: PLC0415
    from taskcompendium.backend_requirements import execution_resource_shape  # noqa: PLC0415
    from taskcompendium.models import TaskResource  # noqa: PLC0415
    from taskcompendium.runtime.resources import resource_bytes  # noqa: PLC0415

    def archives() -> Iterable[tuple[str, bytes]]:
        for task_id, task in tasks:
            if task.get("execution_requirements") is not None:
                document = tomllib.loads(native_task_toml(task).decode())
                environment = EnvironmentConfig.model_validate(document.get("environment") or {})
                execution_resource_shape(task, environment.model_dump(), "agent")
                for role, field in (("agent", "agent_timeout_sec"), ("verifier", "verifier_timeout_sec")):
                    if (document.get(role) or {}).get("timeout_sec") != task["execution_requirements"][field]:
                        raise ValueError(f"{task_id}: {field} conflicts with native task.toml")
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as archive:
                for row in task["resources"]["verifier"]:
                    if row["path"] != "task.toml" and not row["path"].startswith(ENVIRONMENT_PREFIX):
                        continue
                    resource = TaskResource.model_validate(row)
                    content = resource_bytes(resource)
                    entry = tarfile.TarInfo(resource.path)
                    entry.size = len(content)
                    entry.mode = int(resource.mode or "644", 8)
                    archive.addfile(entry, io.BytesIO(content))
            yield task_id, buffer.getvalue()

    return count_task_identities(archives())


def count_lowered_spec_identities(tasks: Iterable[tuple[str, Mapping]]) -> SnapshotIdentityCount:
    """Measure each declared agent and grader machine through production identities.

    Package-lock graders require a local host and are recorded as execution
    failures for Daytona. They never borrow the agent's image or contribute a
    fabricated snapshot. Unbuilt contexts retain their identity but are refused
    by the runtime's unresolved-environment check.
    """
    # Native Harbor counting also runs in Harbor's standalone environment, which
    # does not install TaskCompendium. Only lowered TaskCompendium inputs need it.
    from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415
    from shellbox.backends.daytona.snapshot import snapshot_request_for_spec  # noqa: PLC0415
    from taskcompendium.backend_requirements import execution_resource_shape  # noqa: PLC0415
    from taskcompendium.models import EnvironmentRequirements, require_resolved_environment  # noqa: PLC0415

    sizes: Counter[str] = Counter()
    failures: list[tuple[str, str]] = []
    execution_failures: list[tuple[str, str]] = []
    factory = DaytonaMachineFactory()
    for task_id, spec in tasks:
        task = spec.get("task") or {}
        runtime = spec.get("runtime") or {}
        grader = task.get("grader") or {}
        mapping_errors = []
        execution_errors = []
        slots = (
            ("agent", task.get("environment_requirements"), runtime.get("task_machine")),
            ("grader", grader.get("environment"), runtime.get("verifier_machine")),
        )
        for role, declared, shape in slots:
            if declared is None or shape is None:
                continue
            shape = execution_resource_shape(task, shape, role)
            requirements = EnvironmentRequirements.model_validate(declared)
            if requirements.required_backend is not None and requirements.required_backend.value != "daytona":
                # The slot routes to another backend (the per-task required_backend
                # mechanism, 0f612f8c81): it provisions no Daytona snapshot and its
                # Daytona compatibility is not census evidence. The census validates
                # LOCAL-routed slots through check_local_environment instead.
                continue
            backend = shape.get("backend")
            with tempfile.TemporaryDirectory() as tmp:
                context = Path(tmp)
                if requirements.docker_build is not None:
                    for resource in requirements.docker_build.files:
                        _write_context(
                            context,
                            resource.path,
                            base64.b64decode(resource.source.content_base64, validate=True),
                            int(resource.mode or "644", 8),
                        )
                    source = DockerfileSource(context, context / DOCKERFILE)
                elif requirements.docker_image is not None:
                    source = RegistryImage(requirements.docker_image)
                elif requirements.packages_lock is not None:
                    source = HostImage()
                elif requirements.package_spec is not None:
                    source = requirements.package_spec
                else:
                    mapping_errors.append(f"{role}: no declared environment")
                    execution_errors.append(f"{role}: no declared environment")
                    continue
                machine = MachineSpec(
                    source=source,
                    workdir=requirements.working_directory or "",
                    network=NetworkPolicy(shape.get("network", "allow")),
                    cpus=shape.get("cpus"),
                    memory_mb=shape.get("memory_mb"),
                    storage_mb=shape.get("storage_mb"),
                    gpus=shape.get("gpus", 0),
                )
                try:
                    # A slot routed to LOCAL (the per-task required_backend mechanism,
                    # 0f612f8c81) never borrows a Daytona snapshot identity: the census
                    # validates its LOCAL fit through check_local_environment instead.
                    if backend != "local":
                        factory.check_environment(requirements, machine)
                    require_resolved_environment(requirements)
                except UnsupportedMachineSpec as error:
                    execution_errors.append(f"{role}: {error}")
                if backend == "local" or not isinstance(source, RegistryImage | DockerfileSource):
                    continue
                try:
                    name = snapshot_request_for_spec(machine).name
                except UnsupportedMachineSpec as error:
                    mapping_errors.append(f"{role}: {error}")
                else:
                    sizes[name] += 1
        if mapping_errors:
            failures.append((task_id, "; ".join(mapping_errors)))
        if execution_errors:
            execution_failures.append((task_id, "; ".join(execution_errors)))
    return SnapshotIdentityCount(
        distinct=len(sizes), sizes=dict(sizes), failures=failures, execution_failures=execution_failures
    )


def count_registry_identities(references: Iterable[str]) -> SnapshotIdentityCount:
    """Count snapshot identities for registry references, resources defaulted."""
    sizes: Counter[str] = Counter()
    for reference in set(references):
        sizes[_registry_identity(reference)] += 1
    return SnapshotIdentityCount(distinct=len(sizes), sizes=dict(sizes))
