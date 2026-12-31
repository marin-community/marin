from dataclasses import replace
from pathlib import Path

from harbor.environments.capabilities import EnvironmentResourceCapabilities
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.config import ResourceMode
from shellbox.backends.local.machine import check_local_spec
from shellbox.task import TaskSpec


def check_local_task_resources(
    task: EnvironmentConfig,
    task_spec: TaskSpec,
    *,
    cpu_enforcement_policy: ResourceMode,
    memory_enforcement_policy: ResourceMode,
    disk_root: Path | None,
) -> None:
    """Validate local task resources before a sandbox is allocated.

    An ignore enforcement policy, a GPU or TPU request, or declared storage
    without a configured quota disk root is refused here, so a trial fails
    before any image is prepared or an agent runs.
    """
    _validate_resource_modes(
        task,
        cpu_enforcement_policy=cpu_enforcement_policy,
        memory_enforcement_policy=memory_enforcement_policy,
    )
    if task.storage_mb is None:
        return
    for container in task_spec.containers:
        check_local_spec(
            replace(container.machine, storage_mb=task.storage_mb), disk_root
        )


def _validate_resource_modes(
    task: EnvironmentConfig,
    *,
    cpu_enforcement_policy: ResourceMode,
    memory_enforcement_policy: ResourceMode,
) -> None:
    """Validate local resource declarations independently of worker controller availability."""
    if ResourceMode.IGNORE in (cpu_enforcement_policy, memory_enforcement_policy):
        raise ValueError(
            "Local resources use numeric task values or overrides; ignore policies are unsupported"
        )
    validate_resource_capabilities(
        environment_label="local",
        resource_capabilities=EnvironmentResourceCapabilities(
            cpu_limit=True, memory_limit=True
        ),
        cpu_enforcement_policy=cpu_enforcement_policy,
        memory_enforcement_policy=memory_enforcement_policy,
    )
    if task.gpus or task.gpu_types or task.tpu is not None:
        raise ValueError(
            "Local prepared sandboxes do not enforce GPU or TPU allocations"
        )


def validate_resource_capabilities(
    *,
    environment_label: str,
    resource_capabilities: EnvironmentResourceCapabilities,
    cpu_enforcement_policy: ResourceMode,
    memory_enforcement_policy: ResourceMode,
) -> None:
    checks = (
        (
            "CPU",
            cpu_enforcement_policy,
            resource_capabilities.cpu_limit,
            resource_capabilities.cpu_request,
        ),
        (
            "memory",
            memory_enforcement_policy,
            resource_capabilities.memory_limit,
            resource_capabilities.memory_request,
        ),
    )
    for label, mode, supports_limit, supports_request in checks:
        if mode in (ResourceMode.AUTO, ResourceMode.IGNORE):
            continue
        if mode in (ResourceMode.LIMIT, ResourceMode.GUARANTEE) and not supports_limit:
            raise ValueError(
                f"{environment_label} environment does not support {label} resource limits."
            )
        if (
            mode in (ResourceMode.REQUEST, ResourceMode.GUARANTEE)
            and not supports_request
        ):
            raise ValueError(
                f"{environment_label} environment does not support {label} resource requests."
            )


def validate_resource_values(
    *,
    cpu_enforcement_policy: ResourceMode,
    memory_enforcement_policy: ResourceMode,
    cpus: int | None,
    memory_mb: int | None,
) -> None:
    checks = (
        ("CPU", cpu_enforcement_policy, cpus),
        ("memory", memory_enforcement_policy, memory_mb),
    )
    for label, mode, value in checks:
        if mode in (ResourceMode.AUTO, ResourceMode.IGNORE):
            continue
        if value is None:
            raise ValueError(
                f"{label} resource mode '{mode.value}' requires a task value or numeric override."
            )
