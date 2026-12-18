# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Native PPO rank observations for SkyRL's worker telemetry."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from rigging import telemetry
from skyrl_train.telemetry import SHUTDOWN_TIMEOUT_SECONDS, WORKER_ROLE, record_event
from skyrl_train.timing_observability import PhaseBreakdown


def _identity(rank: int, step: int) -> dict[str, str]:
    return {"backend": "levanter", "rank": str(rank), "role": WORKER_ROLE, "step": str(step)}


@contextmanager
def ppo_timing(*, rank: int, step: int, enabled: bool) -> Iterator[PhaseBreakdown]:
    """Measure rank-local wall time, including the existing device and collective waits."""
    timing = PhaseBreakdown("ppo_train", enabled=enabled)
    outcome = "failure"
    try:
        yield timing
        outcome = "success"
    finally:
        timing.publish(clock_domain="rank_wall", attributes={**_identity(rank, step), "outcome": outcome})
        if enabled and outcome == "failure":
            # Once the parent reads the error frame it can immediately kill this worker.
            telemetry.flush(timeout=SHUTDOWN_TIMEOUT_SECONDS)
    telemetry.record_runtime_health()


def record_ppo_memory(
    *, rank: int, step: int, gpu_uuid: str, stats: Mapping[str, int], device_memory: tuple[int, int] | None
) -> None:
    """Report JAX allocator usage and the device-wide free memory at successful update exit."""
    fields: dict[str, str | int | float | bool | None] = {
        "allocated_bytes": stats.get("bytes_in_use"),
        "peak_allocated_bytes": stats["peak_bytes_in_use"],
    }
    if device_memory is not None:
        free, total = device_memory
        fields.update(device_free_bytes=free, device_total_bytes=total)
    record_event(
        "cuda_memory_observation",
        fields,
        attributes={
            **_identity(rank, step),
            "worker_role": "policy",
            "phase": "ppo_train",
            "boundary": "exit",
            "outcome": "success",
            "allocator_backend": "jax",
            "peak_scope": "process_lifetime",
            "cuda_device": "0",
            "gpu_uuid": gpu_uuid,
        },
    )
