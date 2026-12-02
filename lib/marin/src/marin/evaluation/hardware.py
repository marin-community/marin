# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pure accelerator selection from a model budget and explicit fleet policy."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

from fray.types import tpu_family, tpu_hbm_capacity_bytes
from iris.cluster.tpu_topology import get_tpu_topology

from marin.evaluation.model_config import ModelConfig, ResourceHint, ServeBackend, ServeConfig
from marin.inference.config import LevanterEngineConfig, ServingGeometry, levanter_data_parallel_size

_BYTES_PER_GIB = 1024**3
_GPU_OVERRIDE = re.compile(r"^(?P<type>[A-Za-z0-9]+)x(?P<count>\d+)$")


class Platform(StrEnum):
    TPU = "tpu"
    GPU = "gpu"


@dataclass(frozen=True)
class AcceleratorChoice:
    """Resolved serving slice and placement."""

    platform: Platform
    tpu_type: str | None = None
    gpu_type: str | None = None
    gpu_count: int = 0
    region: str | None = None
    target_cluster: str | None = None
    geometry: ServingGeometry | None = None

    @property
    def label(self) -> str:
        if self.platform is Platform.TPU:
            assert self.tpu_type is not None
            return self.tpu_type
        return f"{self.gpu_type}x{self.gpu_count}"

    def task_count(self, instances: int) -> int:
        """Iris tasks that ``instances`` servers on this accelerator occupy."""
        return (self.geometry.task_count if self.geometry is not None else 1) * instances


@dataclass(frozen=True)
class GpuProfile:
    """Capacity and placement for one GPU type."""

    hbm_gb: int
    max_count: int
    cluster: str

    def __post_init__(self) -> None:
        if self.hbm_gb <= 0 or self.max_count <= 0:
            raise ValueError("GPU capacity and maximum count must be positive")


@dataclass(frozen=True)
class HardwarePolicy:
    """Fleet values consumed by the generic sizing algorithm."""

    utilization: float
    tpu_slices: tuple[str, ...]
    tpu_family_regions: Mapping[str, str]
    gpu_preference: tuple[str, ...]
    gpu_profiles: Mapping[str, GpuProfile]

    def __post_init__(self) -> None:
        if not 0 < self.utilization <= 1:
            raise ValueError("utilization must be in (0, 1]")
        if not self.tpu_slices or not self.gpu_preference:
            raise ValueError("hardware policy requires TPU and GPU choices")
        missing = set(self.gpu_preference) - self.gpu_profiles.keys()
        if missing:
            raise ValueError(f"GPU preferences have no profile: {sorted(missing)}")

    def select(
        self,
        model: ModelConfig,
        platform: Platform,
        override: str | None,
    ) -> AcceleratorChoice:
        """Resolve one serving slice from a model's resource compatibility and a CLI choice."""
        hint = model.resource_hint
        if override:
            choice = _parse_override(override, self)
            if hint.gpu and choice.platform is not Platform.GPU:
                raise ValueError(f"model {model.name!r} requires GPU; accelerator override {override!r} selects TPU")
            return replace(choice, geometry=serving_geometry(model.serve, choice, model.resource_hint))
        if hint.gpu:
            if platform is not Platform.GPU:
                raise ValueError(f"model {model.name!r} requires GPU; launch with --platform gpu")
            choice = _select_required_gpu(model, self)
            return replace(choice, geometry=serving_geometry(model.serve, choice, model.resource_hint))
        if hint.hbm_gb is None:
            raise ValueError(
                f"model {model.name!r} sets neither resource_hint.hbm_gb nor resource_hint.gpu; " "cannot size a slice"
            )
        if platform is Platform.GPU:
            choice = _select_gpu(hint.hbm_gb, self)
        else:
            choice = _select_tpu(hint.hbm_gb, self)
        return replace(choice, geometry=serving_geometry(model.serve, choice, model.resource_hint))


def default_platform(model: ModelConfig) -> Platform:
    """Choose GPU when the model or its serving mode requires it."""
    if model.resource_hint.gpu or model.serve.speculative is not None:
        return Platform.GPU
    return Platform.TPU


def supports_request_seed(platform: Platform, backend: ServeBackend) -> bool:
    """Whether the served endpoint accepts a per-request seed on sampled requests.

    TPU vLLM rejects a request that combines a seed with a temperature above zero.
    """
    return not (platform is Platform.TPU and backend is ServeBackend.VLLM)


def _select_tpu(hbm_gb: int, policy: HardwarePolicy) -> AcceleratorChoice:
    for name in policy.tpu_slices:
        family = tpu_family(name)
        capacity_gb = tpu_hbm_capacity_bytes(name) / _BYTES_PER_GIB
        if capacity_gb * policy.utilization >= hbm_gb:
            return AcceleratorChoice(
                platform=Platform.TPU,
                tpu_type=name,
                region=policy.tpu_family_regions[family],
            )
    raise ValueError(
        f"no provisioned single-host TPU slice fits {hbm_gb} GB HBM at "
        f"{policy.utilization:.0%} utilization; use --platform gpu"
    )


def _select_gpu(hbm_gb: int, policy: HardwarePolicy) -> AcceleratorChoice:
    for gpu_type in policy.gpu_preference:
        profile = policy.gpu_profiles[gpu_type]
        count = 1
        while count <= profile.max_count:
            if profile.hbm_gb * count * policy.utilization >= hbm_gb:
                return AcceleratorChoice(
                    platform=Platform.GPU,
                    gpu_type=gpu_type,
                    gpu_count=count,
                    target_cluster=profile.cluster,
                )
            count *= 2
    raise ValueError(f"no GPU slice fits {hbm_gb} GB HBM at {policy.utilization:.0%} utilization")


def _select_required_gpu(model: ModelConfig, policy: HardwarePolicy) -> AcceleratorChoice:
    hint = model.resource_hint
    unknown = set(hint.gpu) - policy.gpu_profiles.keys()
    if unknown:
        raise ValueError(f"model {model.name!r} requires GPU types absent from this fleet: {sorted(unknown)}")
    for gpu_type in policy.gpu_preference:
        count = hint.gpu.get(gpu_type)
        if count is None:
            continue
        profile = policy.gpu_profiles[gpu_type]
        if count > profile.max_count:
            raise ValueError(
                f"model {model.name!r} requires {gpu_type}x{count}, but this fleet supports at most "
                f"{gpu_type}x{profile.max_count}"
            )
        return AcceleratorChoice(
            platform=Platform.GPU,
            gpu_type=gpu_type,
            gpu_count=count,
            target_cluster=profile.cluster,
        )
    raise ValueError(f"model {model.name!r} has no GPU resource hint compatible with this fleet")


def serving_geometry(serve: ServeConfig, choice: AcceleratorChoice, hint: ResourceHint) -> ServingGeometry | None:
    """Lay a server's GPU ranks over Iris tasks of the selected size, leaving unset TP to the worker.

    The TP x DP ranks must fill a whole number of tasks of the same accelerator. Ranks span several tasks
    only when the model's ``resource_hint.gpu`` names the selected shape, so a smaller override or HBM-sized
    choice is an error rather than a gang.
    """
    if serve.pipeline_parallel_size > 1 and choice.platform is not Platform.GPU:
        raise ValueError("pipeline parallelism requires a GPU accelerator")
    if choice.platform is not Platform.GPU:
        return None
    if serve.backend is ServeBackend.LEVANTER:
        expert = (serve.levanter_config or LevanterEngineConfig()).expert_parallel_size
        tensor = serve.tensor_parallel_size or 1
        data = levanter_data_parallel_size(choice.gpu_count, tensor, expert)
        requested_data = serve.data_parallel_size if serve.tensor_parallel_size is not None else None
        if requested_data is not None and requested_data != data:
            raise ValueError(
                f"Levanter tensor_parallel_size={tensor}, expert_parallel_size={expert} and "
                f"data_parallel_size={requested_data} do not fit {choice.label}"
            )
        return None
    if serve.tensor_parallel_size is None:
        return None
    ranks = serve.tensor_parallel_size * (serve.data_parallel_size or 1)
    shape = (
        f"configures tensor_parallel_size={serve.tensor_parallel_size} and "
        f"data_parallel_size={serve.data_parallel_size or 1}, requiring {ranks} GPUs"
    )
    if ranks % choice.gpu_count:
        raise ValueError(f"{shape}, which is not a whole number of {choice.label} tasks")
    if ranks > choice.gpu_count and hint.gpu.get(choice.gpu_type or "") != choice.gpu_count:
        raise ValueError(f"{shape}; a server spans tasks only when resource_hint.gpu names {choice.label}")
    return ServingGeometry(
        tensor_parallel_size=serve.tensor_parallel_size,
        data_parallel_size=serve.data_parallel_size or 1,
        pipeline_parallel_size=serve.pipeline_parallel_size,
        gpus_per_task=choice.gpu_count,
    )


def _parse_override(override: str, policy: HardwarePolicy) -> AcceleratorChoice:
    text = override.strip()
    match = _GPU_OVERRIDE.match(text)
    if match:
        gpu_type = match["type"].upper()
        if gpu_type not in policy.gpu_profiles:
            raise ValueError(f"unknown GPU type {gpu_type!r} in accelerator override {override!r}")
        profile = policy.gpu_profiles[gpu_type]
        count = int(match["count"])
        if count <= 0 or count & (count - 1) or count > profile.max_count:
            raise ValueError(
                f"GPU count in accelerator override {override!r} must be a positive power of two no larger "
                f"than {profile.max_count}"
            )
        return AcceleratorChoice(
            platform=Platform.GPU,
            gpu_type=gpu_type,
            gpu_count=count,
            target_cluster=profile.cluster,
        )
    tpu_hbm_capacity_bytes(text)
    if text not in policy.tpu_slices and get_tpu_topology(text).vm_count == 1:
        raise ValueError(
            f"accelerator override {text!r} is not a servable single-host TPU; choose one of "
            f"{', '.join(policy.tpu_slices)}"
        )
    return AcceleratorChoice(
        platform=Platform.TPU,
        tpu_type=text,
        region=policy.tpu_family_regions[tpu_family(text)],
    )
