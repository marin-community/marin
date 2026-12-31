# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Type definitions for fray.

Standalone dataclasses with no v1 backend dependencies. Copied from
fray.cluster.base with one structural change: `replicas` moves from
ResourceConfig to JobRequest (it's a job-level gang-scheduling concern,
not a per-task resource requirement).
"""

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal

import humanfriendly
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

from fray.device_flops import device_flops as _device_flops


def _scale_byte_size(size: str, factor: float) -> str:
    """Scale a human-readable byte size, preserving compact binary unit suffixes."""
    if factor == 1.0:
        return size
    scaled = humanfriendly.parse_size(size, binary=True) * factor
    for suffix, unit in (("t", 1024**4), ("g", 1024**3), ("m", 1024**2), ("k", 1024)):
        if scaled >= unit:
            value = scaled / unit
            if abs(value - round(value)) < 1e-9:
                return f"{round(value)}{suffix}"
            return f"{value:g}{suffix}"
    return f"{round(scaled)}B"


# ---------------------------------------------------------------------------
# TPU topology
# ---------------------------------------------------------------------------

TpuType = Literal[
    "v4-8",
    "v4-16",
    "v4-32",
    "v4-64",
    "v4-128",
    "v4-256",
    "v4-512",
    "v4-1024",
    "v4-2048",
    "v4-4096",
    "v5litepod-1",
    "v5litepod-4",
    "v5litepod-8",
    "v5litepod-16",
    "v5litepod-32",
    "v5litepod-64",
    "v5litepod-128",
    "v5litepod-256",
    "v5p-8",
    "v5p-16",
    "v5p-32",
    "v5p-64",
    "v5p-128",
    "v5p-256",
    "v5p-384",
    "v5p-512",
    "v5p-640",
    "v5p-768",
    "v5p-896",
    "v5p-1024",
    "v5p-1152",
    "v5p-1280",
    "v5p-1408",
    "v5p-1536",
    "v5p-1664",
    "v5p-1792",
    "v5p-1920",
    "v5p-2048",
    "v5p-2176",
    "v5p-2304",
    "v5p-2432",
    "v5p-2560",
    "v5p-2688",
    "v5p-2816",
    "v5p-2944",
    "v5p-3072",
    "v5p-3200",
    "v5p-3328",
    "v5p-3456",
    "v5p-3584",
    "v5p-3712",
    "v5p-3840",
    "v5p-3968",
    "v5p-4096",
    "v5p-4224",
    "v5p-4352",
    "v5p-4480",
    "v5p-4608",
    "v5p-4736",
    "v5p-4864",
    "v5p-4992",
    "v5p-5120",
    "v5p-5248",
    "v5p-5376",
    "v5p-5504",
    "v5p-5632",
    "v5p-5760",
    "v5p-5888",
    "v5p-6016",
    "v5p-6144",
    "v5p-6272",
    "v5p-6400",
    "v5p-6528",
    "v5p-6656",
    "v5p-6784",
    "v5p-6912",
    "v5p-7040",
    "v5p-7168",
    "v5p-7296",
    "v5p-7424",
    "v5p-7552",
    "v5p-7680",
    "v5p-7808",
    "v5p-7936",
    "v5p-8064",
    "v5p-8192",
    "v5p-8320",
    "v5p-8448",
    "v5p-8576",
    "v5p-8704",
    "v5p-8832",
    "v5p-8960",
    "v5p-9088",
    "v5p-9216",
    "v5p-9344",
    "v5p-9472",
    "v5p-9600",
    "v5p-9728",
    "v5p-9856",
    "v5p-9984",
    "v5p-10240",
    "v5p-10368",
    "v5p-10496",
    "v5p-10624",
    "v5p-10752",
    "v5p-10880",
    "v5p-11008",
    "v5p-11136",
    "v5p-11264",
    "v5p-11392",
    "v5p-11520",
    "v5p-11648",
    "v5p-11776",
    "v5p-11904",
    "v5p-12032",
    "v5p-12160",
    "v5p-12288",
    "v6e-1",
    "v6e-4",
    "v6e-8",
    "v6e-16",
    "v6e-32",
    "v6e-64",
    "v6e-128",
    "v6e-256",
]

TpuFamily = Literal["v4", "v5e", "v5p", "v6e"]

GpuType = Literal[
    "A10",
    "A100-40G",
    "A100-80G",
    "A10G",
    "B100",
    "GB200",
    "H100",
    "H200",
    "L4",
    "T4",
    "V100",
    "auto",
]


@dataclass(frozen=True)
class TpuTopologyInfo:
    name: str
    chip_count: int
    host_count: int
    vm_count: int
    chips_per_vm: int


TPU_TOPOLOGIES: list[TpuTopologyInfo] = [
    TpuTopologyInfo("v4-8", 4, 1, 1, 4),
    TpuTopologyInfo("v4-16", 8, 2, 2, 4),
    TpuTopologyInfo("v4-32", 16, 4, 4, 4),
    TpuTopologyInfo("v4-64", 32, 8, 8, 4),
    TpuTopologyInfo("v4-128", 64, 16, 16, 4),
    TpuTopologyInfo("v4-256", 128, 32, 32, 4),
    TpuTopologyInfo("v4-512", 256, 64, 64, 4),
    TpuTopologyInfo("v4-1024", 512, 128, 128, 4),
    TpuTopologyInfo("v4-2048", 1024, 256, 256, 4),
    TpuTopologyInfo("v4-4096", 2048, 512, 512, 4),
    TpuTopologyInfo("v5litepod-1", 1, 1, 1, 1),
    TpuTopologyInfo("v5litepod-2", 2, 1, 1, 2),
    TpuTopologyInfo("v5litepod-4", 4, 1, 1, 4),
    TpuTopologyInfo("v5litepod-8", 8, 1, 1, 8),
    TpuTopologyInfo("v5litepod-16", 16, 2, 4, 4),
    TpuTopologyInfo("v5litepod-32", 32, 4, 8, 4),
    TpuTopologyInfo("v5litepod-64", 64, 8, 16, 4),
    TpuTopologyInfo("v5litepod-128", 128, 16, 32, 4),
    TpuTopologyInfo("v5litepod-256", 256, 32, 64, 4),
    TpuTopologyInfo("v5p-8", 4, 1, 1, 4),
    TpuTopologyInfo("v5p-16", 8, 2, 2, 4),
    TpuTopologyInfo("v5p-32", 16, 4, 4, 4),
    TpuTopologyInfo("v5p-64", 32, 8, 8, 4),
    TpuTopologyInfo("v5p-128", 64, 16, 16, 4),
    TpuTopologyInfo("v5p-256", 128, 32, 32, 4),
    TpuTopologyInfo("v5p-512", 256, 64, 64, 4),
    TpuTopologyInfo("v5p-1024", 512, 128, 128, 4),
    TpuTopologyInfo("v5p-2048", 1024, 256, 256, 4),
    TpuTopologyInfo("v5p-4096", 2048, 512, 512, 4),
    TpuTopologyInfo("v5p-8192", 4096, 1024, 1024, 4),
    TpuTopologyInfo("v5p-12288", 6144, 1536, 1536, 4),
    TpuTopologyInfo("v6e-1", 1, 1, 1, 1),
    TpuTopologyInfo("v6e-4", 4, 1, 1, 4),
    TpuTopologyInfo("v6e-8", 8, 1, 1, 8),
    TpuTopologyInfo("v6e-16", 16, 4, 4, 4),
    TpuTopologyInfo("v6e-32", 32, 8, 8, 4),
    TpuTopologyInfo("v6e-64", 64, 16, 16, 4),
    TpuTopologyInfo("v6e-128", 128, 32, 32, 4),
    TpuTopologyInfo("v6e-256", 256, 64, 64, 4),
]

_BYTES_PER_GIB = 1024**3

# Per-chip HBM capacities from the Google Cloud TPU specifications:
# v4: https://cloud.google.com/tpu/docs/v4
# v5e: https://cloud.google.com/tpu/docs/v5e
# v5p: https://cloud.google.com/tpu/docs/v5p
# v6e: https://cloud.google.com/tpu/docs/v6e
TPU_HBM_BYTES_PER_CHIP: Mapping[str, int] = MappingProxyType(
    {
        "v4": 32 * _BYTES_PER_GIB,
        "v5e": 16 * _BYTES_PER_GIB,
        "v5p": 95 * _BYTES_PER_GIB,
        "v6e": 32 * _BYTES_PER_GIB,
    }
)


def get_tpu_topology(tpu_type: str) -> TpuTopologyInfo:
    """Get TPU topology by type name."""
    for config in TPU_TOPOLOGIES:
        if config.name == tpu_type:
            return config
    raise ValueError(f"Unknown TPU type: {tpu_type}")


@dataclass(frozen=True)
class TpuHostResources:
    """Per-VM host CPU/RAM for a TPU family.

    Mirrors the ``tpu_pools[*].resources`` blocks in
    ``lib/iris/config/marin.yaml`` — the scheduler's source of truth for the
    physical size of each TPU host VM. Used to size ``with_tpu`` container
    defaults relative to the host rather than a flat constant.
    """

    cpu: int
    ram_gb: int


# Per-VM host size by TPU family. Keep in sync with the `resources:` blocks in
# lib/iris/config/marin.yaml.
TPU_HOST_RESOURCES: dict[str, TpuHostResources] = {
    "v4": TpuHostResources(cpu=240, ram_gb=400),
    "v5e": TpuHostResources(cpu=112, ram_gb=192),
    "v5p": TpuHostResources(cpu=208, ram_gb=448),
    "v6e": TpuHostResources(cpu=180, ram_gb=720),
}

# Fraction of the host VM that `with_tpu` requests by default. Leaving headroom
# lets the scheduler multiplex CPU-only tasks onto the same node while still
# giving training enough host RAM for checkpoint serialization (the previous
# flat 128g default OOM-killed large-model saves on big hosts).
DEFAULT_TPU_HOST_FRACTION = 0.5


def tpu_family(tpu_type: str) -> TpuFamily:
    """Return the TPU family (e.g. ``"v5e"``, ``"v5p"``) for a TPU type name."""
    if tpu_type.startswith("v4-"):
        return "v4"
    if tpu_type.startswith(("v5litepod-", "v5e-")):
        return "v5e"
    if tpu_type.startswith("v5p-"):
        return "v5p"
    if tpu_type.startswith("v6e-"):
        return "v6e"
    raise ValueError(f"Cannot determine TPU family for type: {tpu_type}")


def tpu_hbm_bytes_per_chip(family: str) -> int:
    """Return the HBM capacity of one TPU chip in bytes."""
    hbm_bytes = TPU_HBM_BYTES_PER_CHIP.get(family)
    if hbm_bytes is None:
        raise ValueError(f"Unknown TPU family {family!r}; expected one of {sorted(TPU_HBM_BYTES_PER_CHIP)}")
    return hbm_bytes


def tpu_hbm_capacity_bytes(tpu_type: str) -> int:
    """Return the aggregate HBM capacity of a TPU slice in bytes."""
    topology = get_tpu_topology(tpu_type)
    return topology.chip_count * tpu_hbm_bytes_per_chip(tpu_family(tpu_type))


DeviceKind = Literal["cpu", "gpu", "tpu"]


@dataclass(frozen=True)
class CpuConfig:
    """CPU-only device configuration."""

    kind: DeviceKind = "cpu"
    variant: str = "cpu"

    def chip_count(self) -> int:
        return 0

    def device_flops(self, dtype: str = "bf16") -> float:
        raise NotImplementedError("CPU FLOPS not available")

    def default_env_vars(self) -> dict[str, str]:
        return {"JAX_PLATFORMS": "cpu"}


@dataclass(frozen=True)
class GpuConfig:
    """GPU device configuration."""

    variant: GpuType
    kind: DeviceKind = "gpu"
    count: int = 1

    def chip_count(self) -> int:
        return self.count

    def device_flops(self, dtype: str = "bf16") -> float:
        flops = _device_flops(self.variant, dtype)
        if flops is None:
            raise ValueError(f"Unknown device/dtype: {self.variant}/{dtype}")
        return flops

    def total_flops(self, dtype: str = "bf16") -> float:
        return self.device_flops(dtype) * self.count

    def default_env_vars(self) -> dict[str, str]:
        return {"JAX_PLATFORMS": ""}


@dataclass(frozen=True)
class TpuConfig:
    """TPU device configuration.

    Args:
        variant: TPU accelerator type (e.g., "v5litepod-16", "v4-8")
        topology: Optional topology specification (e.g., "2x2x1")
    """

    variant: TpuType
    kind: DeviceKind = "tpu"
    topology: str | None = None

    def chip_count(self) -> int:
        """Return the number of chips per VM for this TPU type."""
        return get_tpu_topology(self.variant).chips_per_vm

    def vm_count(self) -> int:
        return get_tpu_topology(self.variant).vm_count

    def device_flops(self, dtype: str = "bf16") -> float:
        flops = _device_flops(self.variant, dtype)
        if flops is None:
            raise ValueError(f"Unknown device/dtype: {self.variant}/{dtype}")
        return flops

    def total_flops(self, dtype: str = "bf16") -> float:
        return self.device_flops(dtype) * self.chip_count()

    def default_env_vars(self) -> dict[str, str]:
        defaults: dict[str, str] = {"JAX_PLATFORMS": ""}
        if self.variant.startswith(("v5litepod-", "v5e-", "v5p-")):
            defaults["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=50000"
        elif self.variant.startswith("v6e-"):
            defaults["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=98304"
        return defaults


DeviceConfig = CpuConfig | GpuConfig | TpuConfig


# Sentinel region value meaning ANY: run anywhere; do NOT inherit the parent job's region.
# Distinct from ``None`` (UNSET — inherit) and a concrete region list (PINNED). Pass it as the
# sole element of ``ResourceConfig.regions`` (``regions=[ANY_REGION]``). Not a real region, so
# it never collides with a GCP region name.
ANY_REGION = "*"


@dataclass
class ResourceConfig:
    """Resource requirements for a single task/replica.

    `replicas` specifies gang-scheduled replica count (e.g. TPU slices for
    multislice training). It is also on JobRequest; when both are set,
    JobRequest.replicas takes precedence. This field exists here so that
    convenience builders like `with_tpu(..., slice_count=4)` can carry the
    replica count alongside the resource spec.

    `image` is an optional override for the task container image. When None,
    the backend uses its cluster-configured default. Used for jobs that need
    a custom runtime (e.g. an image with runsc/skopeo for sandboxing
    untrusted child workloads).

    `target_cluster` routes an Iris job to a named peer cluster. Other backends
    may ignore it.

    `container_profile` names the Iris container security profile for the task,
    such as `CONTAINER_PROFILE_PRIVILEGED` for tasks that build sandboxes of
    their own. None keeps the cluster default. Other backends may ignore it.
    """

    cpu: float = 1
    ram: str = "4g"
    # Scratch budget for the task. On Kubernetes this becomes the pod's
    # ephemeral-storage request and limit, which bills disk-backed emptyDir
    # usage -- including /tmp -- and evicts the pod when the sum exceeds it.
    disk: str = "64g"
    device: DeviceConfig = field(default_factory=CpuConfig)
    preemptible: bool = True
    # Region state: UNSET (None, default) inherits the parent job's region; PINNED (a
    # region list) restricts to those regions; ANY ([ANY_REGION]) runs anywhere without
    # inheriting.
    regions: Sequence[str] | None = None
    zone: str | None = None
    target_cluster: str | None = None
    replicas: int = 1
    device_alternatives: Sequence[str] | None = None
    image: str | None = None
    container_profile: str | None = None

    def chip_count(self) -> int:
        """Total accelerator chips across all replicas."""
        return self.device.chip_count() * self.replicas

    def device_flops(self, dtype: str = "bf16") -> float:
        return self.device.device_flops(dtype)

    def total_flops(self, dtype: str = "bf16") -> float:
        if isinstance(self.device, CpuConfig):
            return 100e9
        return self.device_flops(dtype) * self.chip_count()

    def scale(
        self,
        factor: float | None = None,
        /,
        *,
        cpu: float | None = None,
        ram: float | None = None,
        disk: float | None = None,
    ) -> "ResourceConfig":
        """Return a copy with cpu/ram/disk multiplied by the given factors.

        ``rc.scale(2)`` multiplies cpu, ram, and disk by 2; ``rc.scale(0.5)``
        halves all three. Keyword args ``cpu``, ``ram``, and ``disk`` are
        multiplicative factors for individual dimensions (e.g. ``cpu=0.5``
        halves CPU); omitted dimensions keep their current value. ``factor``
        cannot be combined with keyword factors.
        """
        if factor is not None and (cpu is not None or ram is not None or disk is not None):
            raise ValueError("Pass either a single factor or cpu/ram/disk keyword factors, not both.")
        if factor is not None:
            cpu_factor = ram_factor = disk_factor = factor
        else:
            cpu_factor = 1.0 if cpu is None else cpu
            ram_factor = 1.0 if ram is None else ram
            disk_factor = 1.0 if disk is None else disk

        return replace(
            self,
            cpu=self.cpu * cpu_factor,
            ram=_scale_byte_size(self.ram, ram_factor),
            disk=_scale_byte_size(self.disk, disk_factor),
        )

    @staticmethod
    def with_tpu(tpu_type: str | Sequence[str], *, slice_count: int = 1, **kwargs: Any) -> "ResourceConfig":
        """Create a resource config for TPU(s).

        When ``tpu_type`` is a list, the first entry is canonical (used for
        chip_count, env_vars, resource sizing) and the rest are alternatives.
        All types in a list must share both ``vm_count`` and ``chips_per_vm``:
        a TPU VM is the atomic scheduling unit, so mixing variants with
        different per-VM chip counts (e.g. ``v6e-4`` + ``v6e-8``) would let
        the scheduler co-locate two partial-VM jobs onto a VM that cannot
        actually be shared.

        ``cpu``/``ram`` default to ``DEFAULT_TPU_HOST_FRACTION`` (50%) of the
        primary type's per-VM host (see ``TPU_HOST_RESOURCES``), leaving
        headroom for CPU-task multiplexing while giving training enough host
        RAM for checkpoint serialization. Pass ``cpu=``/``ram=`` to override.
        """
        if isinstance(tpu_type, str):
            tpu_types = [tpu_type]
        else:
            tpu_types = list(tpu_type)

        if not tpu_types:
            raise ValueError("tpu_type must be non-empty")

        topos = {t: get_tpu_topology(t) for t in tpu_types}
        vm_counts = {t: topo.vm_count for t, topo in topos.items()}
        chips_per_vm = {t: topo.chips_per_vm for t, topo in topos.items()}
        if len(set(vm_counts.values())) != 1 or len(set(chips_per_vm.values())) != 1:
            raise ValueError(
                "All TPU types in a flexible request must share both vm_count and chips_per_vm. "
                f"Got vm_count={vm_counts}, chips_per_vm={chips_per_vm}. "
                "Single-VM variants like v6e-8 or v5litepod-8 cannot be mixed with smaller "
                "single-VM variants because the VM is indivisible and would be shared between jobs."
            )

        primary = tpu_types[0]
        alternatives = list(tpu_types[1:]) or None
        device = TpuConfig(variant=primary)
        topo = get_tpu_topology(primary)
        replicas = slice_count * topo.vm_count
        kwargs = dict(kwargs)
        host = TPU_HOST_RESOURCES[tpu_family(primary)]
        kwargs.setdefault("cpu", max(1, int(host.cpu * DEFAULT_TPU_HOST_FRACTION)))
        kwargs.setdefault("ram", f"{int(host.ram_gb * DEFAULT_TPU_HOST_FRACTION)}g")
        kwargs.setdefault("disk", "50g")
        return ResourceConfig(device=device, replicas=replicas, device_alternatives=alternatives, **kwargs)

    @staticmethod
    def with_gpu(gpu_type: str, count: int = 1, **kwargs: Any) -> "ResourceConfig":
        device = GpuConfig(variant=gpu_type, count=count)
        return ResourceConfig(device=device, **kwargs)

    @staticmethod
    def with_cpu(**kwargs: Any) -> "ResourceConfig":
        return ResourceConfig(device=CpuConfig(), **kwargs)


@dataclass(frozen=True)
class JobTags:
    """What a job is for, as Iris records it for compute accounting.

    ``category`` is one of the values ``iris job run --tracking-category`` takes, such as
    ``"inference"``. ``gh_issue`` is the GitHub issue the job is for, as its URL or
    ``<owner>/<repo>#<n>``. A field left None is taken from the parent job. Only the Iris backend
    reads them, and it refuses a bad value at submit; the local backend ignores them, so a
    misspelled category fails only on a cluster.
    """

    category: str | None = None
    gh_issue: str | None = None


@dataclass
class ActorConfig:
    """Actor lifecycle and scheduling policy (not physical resources).

    `max_concurrency` controls how many method calls can run in parallel on
    the actor. Use >1 for actors that need to handle concurrent calls, e.g.
    coordinators that block while workers call back.

    `max_restarts` overrides the backend default for actor restarts after
    preemption. Iris applies this per-task limit in `BUILDING` and `RUNNING`.
    Iris retries preempted `ASSIGNED` tasks even when the limit is 0.
    Use 0 when the actor requires remote initialization beyond __init__.

    `max_task_retries` controls how many times a failed task (or actor
    initialisation) is retried before being marked as permanently failed.
    Maps to Iris's ``max_retries_failure``.

    `priority` is forwarded to the underlying backend if supported. 0 leaves
    the backend to use its default priority.

    `tags` are the actor group job's Iris job tags; None leaves both to the
    parent job's. See `JobTags`.
    """

    max_concurrency: int = 1
    max_restarts: int | None = None
    max_task_retries: int | None = None
    priority: int = 0
    tags: JobTags | None = None


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvironmentConfig:
    """Job environment configuration.

    Args:
        workspace: Path to workspace root for uv-based execution
        docker_image: Docker image for containerized execution
        pip_packages: Additional pip packages to install
        env_vars: Environment variables to set
        secrets: Explicit credentials delivered as files by the Iris backend.
        secret_refs: OpenBao KV v2 secret refs fetched by Kubernetes tasks at startup.
        secret_behavior: Forward available client secrets, or use only the explicit map.
        extras: Extra dependency groups for uv (e.g., ["tpu", "eval"])
        setup_scripts: Setup scripts run in order before the command. ``None``
            builds the default uv-sync script; a list runs verbatim (``[]`` => no
            setup, image used as-is). Either way iris appends its own runtime-deps
            script. Build the default and tweak it via ``fray.default_setup_script``.
        sync_packages: Workspace members the default sync targets (default: all).
    """

    workspace: str | None = None
    docker_image: str | None = None
    pip_packages: Sequence[str] = field(default_factory=list)
    env_vars: dict[str, str] = field(default_factory=dict)
    secrets: dict[str, str] = field(default_factory=dict, repr=False)
    secret_refs: Sequence[str] = field(default_factory=list)
    secret_behavior: SecretBehavior = SecretBehavior.INHERIT
    extras: Sequence[str] = field(default_factory=list)
    setup_scripts: Sequence[str] | None = None
    sync_packages: Sequence[str] = field(default_factory=list)

    def __post_init__(self):
        if self.workspace and self.docker_image:
            raise ValueError("Cannot specify both workspace and docker_image")
        if not self.workspace and not self.docker_image:
            raise ValueError("Must specify either workspace or docker_image")


def create_environment(
    workspace: str | None = None,
    docker_image: str | None = None,
    pip_packages: Sequence[str] | None = None,
    env_vars: dict[str, str] | None = None,
    extras: Sequence[str] | None = None,
    setup_scripts: Sequence[str] | None = None,
    sync_packages: Sequence[str] | None = None,
    secrets: dict[str, str] | None = None,
    secret_refs: Sequence[str] | None = None,
    secret_behavior: SecretBehavior = SecretBehavior.INHERIT,
) -> EnvironmentConfig:
    """Create an EnvironmentConfig with explicit credential delivery."""
    if workspace is None and docker_image is None:
        workspace = os.getcwd()

    default_env_vars = {
        "HF_DATASETS_TRUST_REMOTE_CODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "MARIN_CI_DISABLE_RUNTIME_ENVS": os.getenv("MARIN_CI_DISABLE_RUNTIME_ENVS"),
    }

    merged_env_vars = {k: v for k, v in {**default_env_vars, **(env_vars or {})}.items() if v is not None}

    return EnvironmentConfig(
        workspace=workspace,
        docker_image=docker_image,
        pip_packages=list(pip_packages or []),
        env_vars=merged_env_vars,
        secrets=dict(secrets or {}),
        secret_refs=list(secret_refs or []),
        secret_behavior=secret_behavior,
        extras=list(extras or []),
        setup_scripts=setup_scripts,
        sync_packages=list(sync_packages or []),
    )


# ---------------------------------------------------------------------------
# Entrypoints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinaryEntrypoint:
    command: str
    args: Sequence[str]


@dataclass(frozen=True)
class CallableEntrypoint:
    callable: Callable[..., Any]
    args: Sequence[Any] = field(default_factory=tuple)
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Entrypoint:
    callable_entrypoint: CallableEntrypoint | None = None
    binary_entrypoint: BinaryEntrypoint | None = None

    @staticmethod
    def from_callable(
        c: Callable[..., Any],
        args: Sequence[Any] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> "Entrypoint":
        return Entrypoint(callable_entrypoint=CallableEntrypoint(callable=c, args=args, kwargs=kwargs or {}))

    @staticmethod
    def from_binary(command: str, args: Sequence[str]) -> "Entrypoint":
        return Entrypoint(binary_entrypoint=BinaryEntrypoint(command=command, args=args))


# ---------------------------------------------------------------------------
# Job
# ---------------------------------------------------------------------------


@dataclass
class JobRequest:
    """Complete job specification for submission.

    Args:
        name: Human-readable job name (no spaces)
        entrypoint: Job entrypoint (command-line or callable)
        resources: Resource requirements per replica
        environment: Environment configuration (dependencies, env vars)
        replicas: Gang-scheduled replicas (e.g. TPU slices for multislice training)
        processes_per_task: GPU processes to run inside each task (default 1). When
            > 1, fray composes the ``iris.jax.multigpu_main`` supervisor into the command
            (one process per GPU group); iris runs it verbatim. ``1`` is a no-op.
        max_retries_failure: Max retries on failure
        max_retries_preemption: Max retries on preemption
        max_task_failures: Cumulative failed task attempts the job tolerates before it
            fails (0 = fail on the first failure). Counts across retries.
        priority: Forwarded to the underlying backend if supported. 0 leaves
            the backend to use its default priority.
        timeout: Backend-enforced execution deadline, if supported.
        termination_grace: Time for graceful SIGTERM shutdown, if supported.
        ports: Named listeners allocated per task by backends that support them.
        tags: The job's Iris job tags; None leaves both to the parent job's.
            See `JobTags`.
        description: Free-form text on what this job does. It is the job's own:
            a child job does not take its parent's. Only the Iris backend reads
            it, and refuses one longer than ``iris job run --description`` takes.
    """

    name: str
    entrypoint: Entrypoint
    resources: ResourceConfig = field(default_factory=ResourceConfig)
    environment: EnvironmentConfig | None = None
    replicas: int | None = None
    processes_per_task: int = 1
    max_retries_failure: int = 0
    max_retries_preemption: int = 100
    max_task_failures: int = 0
    priority: int = 0
    timeout: Duration | None = None
    termination_grace: Duration | None = None
    ports: tuple[str, ...] = ()
    tags: JobTags | None = None
    description: str | None = None

    def __post_init__(self):
        if " " in self.name:
            raise ValueError("Job name must not contain spaces")
        if self.replicas is None:
            # Pick up replicas from ResourceConfig (set by e.g. with_tpu slice_count)
            self.replicas = self.resources.replicas


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"

    @staticmethod
    def finished(status: "JobStatus") -> bool:
        return status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED)
