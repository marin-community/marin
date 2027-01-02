# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Environment-profiling substage of Stage 3: measure and stamp every sandbox's sizing.

A taskcompendium TaskSpec carries an agent environment and, when the grader runs on its own
machine, a grader environment. Neither declares cpus, memory, disk, network or timeouts: a
runtime that finds those unset falls back to a deployment default. This substage removes that
fallback from TaskSpec conversion, so a source's sandboxes carry the sizes their control
submissions actually need.

Profiling draws a deterministic seeded sample of one source's tasks and grid-searches what
both sandboxes need: the smallest resource point at which the sampled golden controls still
pass and the sampled negative controls still fail, with the network denied unless a point
passes only when the task may reach it during setup. The selected sizes are written onto every
task of the source, and the search's evidence (grid, sample, per-point outcome, selection)
travels with the stage receipt. A machine-bearing environment that is still unsized after
profiling fails the stage instead of falling back to a default.
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Any, Protocol

from shellbox.machine import NetworkPolicy
from shellbox.requirements import MachineRequirements
from taskcompendium.models import (
    EnvironmentRequirements,
    GraderMachine,
    grader_environment,
)
from taskcompendium.models import (
    TaskSpec as TaskCompendiumSpec,
)

from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    AtlasError,
    ControlMode,
    TaskSpec,
    seeded_sample,
)

DEFAULT_PROFILE_SAMPLE_SIZE = 8
PROFILE_SAMPLE_SEED = 0
STARTUP_TIMEOUT_SAFETY_FACTOR = 3.0
"""A control trial measures a cold sandbox start on a warmed image, so the stamp keeps headroom."""
TURN_TIMEOUT_SAFETY_FACTOR = 1.5

IMAGE_SIZING_FIELDS: tuple[str, ...] = ("cpus", "memory_mb", "storage_mb", "network")
"""The per-environment fields a machine-bearing image environment must declare."""

HOST_SIZING_FIELDS: tuple[str, ...] = ("cpus", "memory_mb", "network")
"""The fields a host or package-lock environment must declare: its backend allocates no disk."""

TASK_TIMEOUT_FIELDS: tuple[str, ...] = ("declared_startup_timeout", "declared_turn_timeout")
"""The per-task fields a machine-bearing task must declare."""

MACHINE_REQUIREMENT_FIELDS: tuple[str, ...] = (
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


class SandboxRole(StrEnum):
    """Which of a task's two sandboxes one profile sizes."""

    AGENT = "agent"
    GRADER = "grader"


class SizingBasis(StrEnum):
    """What a role's selection was measured against."""

    CONTROLS = "controls"
    """A positive (golden) control passed and the negative controls still failed."""
    NEGATIVE_ONLY = "negative_only"
    """No positive control exists: the negatives failed cleanly and one grid step of headroom was added."""


@dataclass(frozen=True)
class ResourcePoint:
    """One point of the cpus/memory/disk grid, in the units a machine request declares."""

    cpus: int
    memory_mb: int
    storage_mb: int | None = None

    def to_dict(self) -> dict[str, int | None]:
        return asdict(self)


# The grid starts at 1 vCPU / 2 GiB / 2 GiB and stays inside Daytona's per-sandbox maximum
# (4 vCPU / 8 GiB / 10 GiB, ``PER_SANDBOX_MAXIMUM`` in shellbox.backends.daytona.usage_cli).
RESOURCE_GRID: tuple[ResourcePoint, ...] = (
    ResourcePoint(cpus=1, memory_mb=2048, storage_mb=2048),
    ResourcePoint(cpus=1, memory_mb=2048, storage_mb=4096),
    ResourcePoint(cpus=2, memory_mb=4096, storage_mb=4096),
    ResourcePoint(cpus=2, memory_mb=4096, storage_mb=10240),
    ResourcePoint(cpus=4, memory_mb=8192, storage_mb=10240),
)

STARTUP_TIMEOUT_GRID: tuple[float, ...] = (60.0, 180.0, 600.0, 1800.0)
TURN_TIMEOUT_GRID: tuple[float, ...] = (60.0, 180.0, 600.0, 1800.0)
NETWORK_GRID: tuple[NetworkPolicy, ...] = (NetworkPolicy.DENY, NetworkPolicy.ALLOW)
"""Network is denied first; the enabled phase is a fallback for a task that breaks without it."""


@dataclass(frozen=True)
class SandboxSizing:
    """The sizing one sandbox role is profiled to and every task of the source then carries."""

    resources: ResourcePoint
    network: NetworkPolicy
    offline_after_setup: bool
    startup_timeout: float
    turn_timeout: float

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.resources.to_dict(),
            "network": self.network.value,
            "offline_after_setup": self.offline_after_setup,
            "startup_timeout": self.startup_timeout,
            "turn_timeout": self.turn_timeout,
        }


@dataclass(frozen=True)
class TaskSizingGap:
    """One machine-bearing environment (or the task around it) that declares no size."""

    task_id: str
    role: SandboxRole | None
    missing: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "role": self.role.value if self.role is not None else None,
            "missing": list(self.missing),
        }


class UnsizedSandboxError(AtlasError):
    """TaskSpec conversion found a sandbox with no measured size; it never guesses one."""

    def __init__(self, source_id: str, gaps: Sequence[TaskSizingGap]) -> None:
        self.source_id = source_id
        self.gaps = tuple(gaps)
        shown = "; ".join(
            f"{gap.task_id}:{gap.role.value if gap.role is not None else 'task'} missing {','.join(gap.missing)}"
            for gap in self.gaps[:8]
        )
        super().__init__(
            f"{source_id}: {len(self.gaps)} unsized sandbox(es) after TaskSpec conversion ({shown}); "
            "declare sizes or profile them"
        )


class EnvironmentProfileFailedError(AtlasError):
    """No grid point made the sampled controls pass, so the stage has no size to stamp."""

    def __init__(self, source_id: str, role: SandboxRole, attempts: Sequence["ProfileAttempt"]) -> None:
        self.source_id = source_id
        self.role = role
        self.attempts = tuple(attempts)
        last = self.attempts[-1].outcome.detail if self.attempts else "no probe ran"
        super().__init__(
            f"{source_id}: no {role.value} sandbox grid point passed the sampled controls "
            f"after {len(self.attempts)} probe(s); last detail: {last}"
        )


@dataclass(frozen=True)
class ProbeRequest:
    """One candidate sizing to measure against the sampled tasks of one role."""

    role: SandboxRole
    tasks: tuple[TaskSpec, ...]
    sizing: SandboxSizing


@dataclass(frozen=True)
class ProbeOutcome:
    """What one probe measured: the control results at one grid point and how long a task took."""

    golden_passed: int = 0
    golden_tested: int = 0
    negative_failed: int = 0
    negative_tested: int = 0
    infra_failures: int = 0
    trial_seconds_per_task: float = 0.0
    """One sampled task's control trial: machine start, setup, oracle and grading across the sample."""
    detail: str = ""

    def satisfied(self, *, require_positive: bool) -> bool:
        """Whether this point ran clean: every tested golden scored one and every negative scored zero.

        ``require_positive`` demands that a golden control actually ran. A source without one is
        sized negative-only, where the negatives alone must fail cleanly: no infrastructure
        failure, no timeout, no full disk.
        """
        negatives_clean = (
            self.negative_tested > 0 and self.negative_failed == self.negative_tested and self.infra_failures == 0
        )
        golden_clean = self.golden_passed == self.golden_tested and (self.golden_tested > 0 or not require_positive)
        return negatives_clean and golden_clean

    @property
    def passed(self) -> bool:
        """A point passes the ruling's control criterion: a positive control ran and the negatives failed."""
        return self.satisfied(require_positive=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "golden_passed": self.golden_passed,
            "golden_tested": self.golden_tested,
            "negative_failed": self.negative_failed,
            "negative_tested": self.negative_tested,
            "infra_failures": self.infra_failures,
            "trial_seconds_per_task": self.trial_seconds_per_task,
            "detail": self.detail[:500],
        }


class SandboxProbe(Protocol):
    """Runs the sampled controls for a candidate sizing and reports what they measured."""

    def probe(self, request: ProbeRequest) -> ProbeOutcome: ...


def sandbox_snapshot_names(request: ProbeRequest) -> tuple[str, ...]:
    """The Daytona account snapshots a probe of this request boots, for image-backed machines only.

    Daytona builds each distinct (image, cpus, memory, disk) into a named snapshot that persists
    against the account's quota, so a grid search mints one per probed point. Naming them here lets
    a backfill delete exactly the snapshots it created and nothing else.
    """
    from shellbox.backends.daytona.snapshot import snapshot_request_for_spec  # noqa: PLC0415
    from shellbox.machine import UnsupportedMachineSpec  # noqa: PLC0415
    from shellbox.requirements import machine_spec  # noqa: PLC0415

    names: set[str] = set()
    for task in request.tasks:
        spec = embedded_taskcompendium_spec(task)
        if spec is None:
            continue
        for role in SandboxRole:
            environment = sandbox_environment(spec, role)
            if environment is None or not image_backed(environment):
                continue
            try:
                names.add(snapshot_request_for_spec(machine_spec(environment)).name)
            except UnsupportedMachineSpec:
                continue
    return tuple(sorted(names))


@dataclass(frozen=True)
class ProfileAttempt:
    """One probed grid point of one role."""

    role: SandboxRole
    sizing: SandboxSizing
    outcome: ProbeOutcome

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role.value, "sizing": self.sizing.to_dict(), "outcome": self.outcome.to_dict()}


@dataclass(frozen=True)
class RoleProfile:
    """The attempts made for one role and the sizing it settled on, if any."""

    role: SandboxRole
    sample_task_ids: tuple[str, ...]
    selected: SandboxSizing | None
    attempts: tuple[ProfileAttempt, ...] = ()
    basis: SizingBasis = SizingBasis.CONTROLS
    headroom_steps: int = 0
    controls_missing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "sample_task_ids": list(self.sample_task_ids),
            "selected": self.selected.to_dict() if self.selected is not None else None,
            "sizing_basis": self.basis.value,
            "headroom_steps": self.headroom_steps,
            "controls_missing": self.controls_missing,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }


@dataclass(frozen=True)
class EnvironmentProfile:
    """The evidence one profiling pass records on its stage receipt."""

    sample_size: int
    sample_task_ids: tuple[str, ...]
    roles: tuple[RoleProfile, ...]

    def selected(self, role: SandboxRole) -> SandboxSizing | None:
        for profile in self.roles:
            if profile.role is role:
                return profile.selected
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_size": self.sample_size,
            "sample_task_ids": list(self.sample_task_ids),
            "resource_grid": [point.to_dict() for point in RESOURCE_GRID],
            "startup_timeout_grid": list(STARTUP_TIMEOUT_GRID),
            "turn_timeout_grid": list(TURN_TIMEOUT_GRID),
            "network_order": [policy.value for policy in NETWORK_GRID],
            "roles": [profile.to_dict() for profile in self.roles],
        }


def image_backed(environment: MachineRequirements) -> bool:
    """Whether the environment runs a container image, the only case a backend allocates disk for."""
    return environment.docker_image is not None or environment.docker_build is not None


def required_sizing_fields(environment: MachineRequirements) -> tuple[str, ...]:
    """The fields this environment must declare; a host environment has no disk quota."""
    return IMAGE_SIZING_FIELDS if image_backed(environment) else HOST_SIZING_FIELDS


def requires_machine(environment: MachineRequirements) -> bool:
    """Whether an environment asks for a sandbox or machine at all."""
    return any(getattr(environment, name) not in (None, (), [], {}) for name in MACHINE_REQUIREMENT_FIELDS)


def embedded_taskcompendium_spec(task: TaskSpec) -> TaskCompendiumSpec | None:
    """The canonical taskcompendium TaskSpec a stage-3 row embeds, when it has one."""
    raw = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
    if not isinstance(raw, Mapping):
        return None
    return TaskCompendiumSpec.model_validate(raw)


def sandbox_environment(spec: TaskCompendiumSpec, role: SandboxRole) -> EnvironmentRequirements | None:
    """The environment one role runs in, or ``None`` when that role needs no machine."""
    environment = spec.environment_requirements if role is SandboxRole.AGENT else grader_environment(spec.grader)
    if environment is None or not requires_machine(environment):
        return None
    return environment


def sizing_gaps(task: TaskSpec) -> list[TaskSizingGap]:
    """Every size a task's machine-bearing environments and task-level timeouts still lack."""
    spec = embedded_taskcompendium_spec(task)
    if spec is None:
        return []
    gaps: list[TaskSizingGap] = []
    roles = [role for role in SandboxRole if sandbox_environment(spec, role) is not None]
    for role in roles:
        environment = sandbox_environment(spec, role)
        assert environment is not None
        missing = tuple(name for name in required_sizing_fields(environment) if getattr(environment, name) is None)
        if missing:
            gaps.append(TaskSizingGap(task_id=task.task_id, role=role, missing=missing))
    if roles:
        missing_timeouts = tuple(name for name in TASK_TIMEOUT_FIELDS if getattr(task, name) is None)
        if missing_timeouts:
            gaps.append(TaskSizingGap(task_id=task.task_id, role=None, missing=missing_timeouts))
    return gaps


def require_sized_sandboxes(tasks: Sequence[TaskSpec], *, source_id: str) -> None:
    """Fail TaskSpec conversion when any machine-bearing sandbox still has no explicit size.

    A task with no agent machine and no grading machine declares neither environment and needs
    no resources, timeouts or machine-role calibration; it stays exempt.
    """
    gaps = [gap for task in tasks for gap in sizing_gaps(task)]
    if gaps:
        raise UnsizedSandboxError(source_id, gaps)


def needs_profiling(tasks: Sequence[TaskSpec]) -> bool:
    """Whether any task still lacks a size or a timeout that profiling could measure."""
    return any(sizing_gaps(task) for task in tasks)


def _sized_environment(environment: EnvironmentRequirements, sizing: SandboxSizing) -> EnvironmentRequirements:
    sized = {
        **environment.model_dump(mode="json"),
        "cpus": sizing.resources.cpus,
        "memory_mb": sizing.resources.memory_mb,
        "network": sizing.network.value,
        "offline_after_setup": sizing.offline_after_setup,
    }
    if sizing.resources.storage_mb is not None:
        sized["storage_mb"] = sizing.resources.storage_mb
    return EnvironmentRequirements.model_validate(sized)


def stamp_sandbox_sizing(task: TaskSpec, sizing_by_role: Mapping[SandboxRole, SandboxSizing]) -> TaskSpec:
    """Write one source's selected sizes onto a task's agent and grader environments.

    The task-level startup and per-turn timeouts come from the agent profile when the task has
    an agent machine, and from the grader profile for a grader-only task.
    """
    spec = embedded_taskcompendium_spec(task)
    if spec is None:
        return task
    agent_sizing = sizing_by_role.get(SandboxRole.AGENT)
    grader_sizing = sizing_by_role.get(SandboxRole.GRADER)

    updates: dict[str, Any] = {}
    if agent_sizing is not None and sandbox_environment(spec, SandboxRole.AGENT) is not None:
        updates["environment_requirements"] = _sized_environment(spec.environment_requirements, agent_sizing)

    grader = spec.grader
    if grader_sizing is not None and sandbox_environment(spec, SandboxRole.GRADER) is not None:
        placement = grader.placement
        assert isinstance(placement, GraderMachine)
        grader = grader.model_copy(
            update={
                "placement": placement.model_copy(
                    update={"environment": _sized_environment(placement.environment, grader_sizing)}
                )
            }
        )
    updates["grader"] = grader
    stamped_spec = spec.model_copy(update=updates)

    timeouts = agent_sizing or grader_sizing
    assert timeouts is not None
    grader_config = dict(task.grader_config)
    grader_config[TASKCOMPENDIUM_SPEC_KEY] = stamped_spec.model_dump(mode="json")
    return replace(
        task,
        grader_config=grader_config,
        declared_startup_timeout=timeouts.startup_timeout,
        declared_turn_timeout=timeouts.turn_timeout,
    )


def _profile_role(
    *,
    role: SandboxRole,
    sample: Sequence[TaskSpec],
    probe: "SandboxProbe",
    source_id: str,
    require_positive: bool,
    start: "_DeclaredSizing | None" = None,
) -> RoleProfile:
    """Measure one role: smallest clean resource point and network, then timeouts from the measurement.

    Resources and the network policy reach the machine a control trial boots, so each point is
    probed for real from the smallest up, denying the network until a point needs it for setup.
    The trial's duration then bounds the timeouts: the smallest grid value that clears the
    measured per-task time by its safety factor. That derived size is probed again, because a
    shorter timeout can fail a trial the longer one completed; a failing derivation escalates
    through the larger timeout pairs before the role fails.

    A source with no positive control is sized negative-only: the smallest point whose negatives
    fail cleanly, plus one grid step of headroom, and the evidence says so.
    """
    attempts: list[ProfileAttempt] = []
    phases = NETWORK_GRID if start is None or start.network is NetworkPolicy.DENY else (NetworkPolicy.ALLOW,)
    measured = _probe_role_resources(
        role=role,
        sample=sample,
        probe=probe,
        start=start,
        phases=phases,
        attempts=attempts,
        image_backed_role=image_backed(_role_environment(sample[0], role)),
    )
    if measured is None:
        raise EnvironmentProfileFailedError(source_id, role, attempts)
    resources, network, outcome = measured
    # A declared positive control can still yield no golden test (its callable returns None for
    # this task), so the outcome decides the basis, never the declaration.
    positive_ran = require_positive and outcome.golden_tested > 0
    basis = SizingBasis.CONTROLS if positive_ran else SizingBasis.NEGATIVE_ONLY
    headroom = 0 if positive_ran else 1
    if headroom:
        resources = _headroom_point(resources, sample=sample, role=role)
    selected = _derived_timeouts(outcome)
    for startup_timeout, turn_timeout in (selected, *_timeouts_above(selected)):
        sizing = SandboxSizing(
            resources=resources,
            network=network,
            offline_after_setup=network is NetworkPolicy.ALLOW,
            startup_timeout=startup_timeout,
            turn_timeout=turn_timeout,
        )
        if _probe_once(role=role, sample=sample, probe=probe, sizing=sizing, attempts=attempts).satisfied(
            require_positive=positive_ran
        ):
            return RoleProfile(
                role=role,
                sample_task_ids=tuple(task.task_id for task in sample),
                selected=sizing,
                attempts=tuple(attempts),
                basis=basis,
                headroom_steps=headroom,
                controls_missing=not positive_ran,
            )
    raise EnvironmentProfileFailedError(source_id, role, attempts)


def _headroom_point(point: ResourcePoint, *, sample: Sequence[TaskSpec], role: SandboxRole) -> ResourcePoint:
    """One grid step above a clean point, or the largest point the grid offers."""
    points = _role_resource_points(
        _DeclaredSizing(resources=point, network=NetworkPolicy.DENY),
        image_backed_role=image_backed(_role_environment(sample[0], role)),
    )
    ordered = sorted(points, key=lambda candidate: (candidate.cpus, candidate.memory_mb, candidate.storage_mb or 0))
    for candidate in ordered:
        if (candidate.cpus, candidate.memory_mb, candidate.storage_mb or 0) > (
            point.cpus,
            point.memory_mb,
            point.storage_mb or 0,
        ):
            return candidate
    return points[-1]


def _probe_once(
    *,
    role: SandboxRole,
    sample: Sequence[TaskSpec],
    probe: "SandboxProbe",
    sizing: SandboxSizing,
    attempts: list[ProfileAttempt],
) -> ProbeOutcome:
    """Probe one sizing against the stamped sampled tasks and record the attempt.

    The role under test carries the candidate sizing. The other role, when the task has one,
    carries the largest grid point so a control trial that also boots that machine (a grader
    collecting from the agent's, or a grader running in it) can start.
    """
    stamped = tuple(
        stamp_sandbox_sizing(task, _probe_sizings(role, sizing, _other_role_environment(task, role))) for task in sample
    )
    outcome = probe.probe(ProbeRequest(role=role, tasks=stamped, sizing=sizing))
    attempts.append(ProfileAttempt(role=role, sizing=sizing, outcome=outcome))
    return outcome


def _role_environment(task: TaskSpec, role: SandboxRole) -> EnvironmentRequirements:
    """The environment one task's role runs in; the caller knows the role needs a machine."""
    spec = embedded_taskcompendium_spec(task)
    assert spec is not None
    environment = sandbox_environment(spec, role)
    assert environment is not None
    return environment


def _other_role(role: SandboxRole) -> SandboxRole:
    """The role paired with this one on the same task."""
    return SandboxRole.GRADER if role is SandboxRole.AGENT else SandboxRole.AGENT


def _other_role_environment(task: TaskSpec, role: SandboxRole) -> EnvironmentRequirements | None:
    """The environment the paired role runs in, or None when that role needs no machine."""
    spec = embedded_taskcompendium_spec(task)
    if spec is None:
        return None
    return sandbox_environment(spec, _other_role(role))


def _probe_sizings(
    role: SandboxRole, sizing: SandboxSizing, other_environment: EnvironmentRequirements | None
) -> dict[SandboxRole, SandboxSizing]:
    """The candidate sizing for the probed role and a non-limiting one for the paired role."""
    sizings = {role: sizing}
    if other_environment is not None:
        # The paired role only has to boot for the trial, so it takes the smallest grid point that
        # covers its declared resources, while keeping the network policy its environment needs.
        image_backed_other = image_backed(other_environment)
        minimum = ResourcePoint(
            cpus=RESOURCE_GRID[0].cpus,
            memory_mb=RESOURCE_GRID[0].memory_mb,
            storage_mb=RESOURCE_GRID[0].storage_mb if image_backed_other else None,
        )
        other_network = other_environment.network or NetworkPolicy.DENY
        sizings[_other_role(role)] = SandboxSizing(
            resources=ResourcePoint(
                cpus=max(minimum.cpus, other_environment.cpus or 0),
                memory_mb=max(minimum.memory_mb, other_environment.memory_mb or 0),
                storage_mb=(
                    max(minimum.storage_mb or 0, other_environment.storage_mb or 0) if image_backed_other else None
                ),
            ),
            network=other_network,
            offline_after_setup=other_network is NetworkPolicy.ALLOW and bool(other_environment.offline_after_setup),
            startup_timeout=STARTUP_TIMEOUT_GRID[-1],
            turn_timeout=TURN_TIMEOUT_GRID[-1],
        )
    return sizings


def _probe_role_resources(
    *,
    role: SandboxRole,
    sample: Sequence[TaskSpec],
    probe: "SandboxProbe",
    start: "_DeclaredSizing | None",
    phases: Sequence[NetworkPolicy],
    attempts: list[ProfileAttempt],
    image_backed_role: bool,
) -> tuple[ResourcePoint, NetworkPolicy, ProbeOutcome] | None:
    """Probe each resource point from the smallest up, at the largest timeouts so the trial can finish."""
    for network in phases:
        for resources in _role_resource_points(start, image_backed_role=image_backed_role):
            sizing = SandboxSizing(
                resources=resources,
                network=network,
                offline_after_setup=network is NetworkPolicy.ALLOW,
                startup_timeout=STARTUP_TIMEOUT_GRID[-1],
                turn_timeout=TURN_TIMEOUT_GRID[-1],
            )
            outcome = _probe_once(role=role, sample=sample, probe=probe, sizing=sizing, attempts=attempts)
            # A clean point is one whose sampled negatives all failed and whose sampled goldens,
            # where any ran, all passed. Whether a positive control ran decides the basis later.
            if outcome.satisfied(require_positive=False):
                return resources, network, outcome
    return None


def _derived_timeouts(outcome: ProbeOutcome) -> tuple[float, float]:
    """The smallest grid timeouts that clear the measured per-task trial time."""
    return (
        _smallest_covering(STARTUP_TIMEOUT_GRID, outcome.trial_seconds_per_task * STARTUP_TIMEOUT_SAFETY_FACTOR),
        _smallest_covering(TURN_TIMEOUT_GRID, outcome.trial_seconds_per_task * TURN_TIMEOUT_SAFETY_FACTOR),
    )


def _smallest_covering(grid: Sequence[float], required: float) -> float:
    """The smallest grid value at or above ``required``; the largest when the grid cannot cover it."""
    for value in grid:
        if value >= required:
            return value
    return grid[-1]


def _timeouts_above(selected: tuple[float, float]) -> list[tuple[float, float]]:
    """Every grid timeout pair above a selection, smallest first."""
    start_index = STARTUP_TIMEOUT_GRID.index(selected[0])
    turn_index = TURN_TIMEOUT_GRID.index(selected[1])
    pairs: list[tuple[float, float]] = []
    for startup in STARTUP_TIMEOUT_GRID[start_index:]:
        for turn in TURN_TIMEOUT_GRID[turn_index:]:
            if (startup, turn) != selected:
                pairs.append((startup, turn))
    return pairs


@dataclass(frozen=True)
class _DeclaredSizing:
    """The point a role's sampled environments already declare, which a profile never shrinks."""

    resources: ResourcePoint
    network: NetworkPolicy


def _role_resource_points(start: "_DeclaredSizing | None", *, image_backed_role: bool) -> Sequence[ResourcePoint]:
    """The points to probe, at or above any declared size, without a disk for a host environment."""
    points = RESOURCE_GRID if start is None else _covering_points(start.resources)
    if image_backed_role:
        return points
    diskless: list[ResourcePoint] = []
    for point in points:
        diskless_point = ResourcePoint(cpus=point.cpus, memory_mb=point.memory_mb)
        if diskless_point not in diskless:
            diskless.append(diskless_point)
    return tuple(diskless)


def _covering_points(declared: ResourcePoint) -> Sequence[ResourcePoint]:
    """Grid points at or above a declared size, or the declared point itself when the grid cannot cover it."""
    covering = tuple(
        point
        for point in RESOURCE_GRID
        if point.cpus >= declared.cpus
        and point.memory_mb >= declared.memory_mb
        and (declared.storage_mb is None or (point.storage_mb or 0) >= declared.storage_mb)
    )
    return covering or (declared,)


def _declared_sizing(sample: Sequence[TaskSpec], role: SandboxRole) -> "_DeclaredSizing | None":
    """The per-field largest size a role's sampled environments already declare, or None when any is unsized."""
    cpus, memory_mb, storage_mb = 0, 0, 0
    allow = False
    for task in sample:
        spec = embedded_taskcompendium_spec(task)
        assert spec is not None
        environment = sandbox_environment(spec, role)
        assert environment is not None
        if any(getattr(environment, name) is None for name in required_sizing_fields(environment)):
            return None
        assert environment.cpus is not None
        assert environment.memory_mb is not None
        cpus = max(cpus, environment.cpus)
        memory_mb = max(memory_mb, environment.memory_mb)
        if environment.storage_mb is not None:
            storage_mb = max(storage_mb, environment.storage_mb)
        allow = allow or environment.network is NetworkPolicy.ALLOW
    return _DeclaredSizing(
        resources=ResourcePoint(
            cpus=cpus,
            memory_mb=memory_mb,
            storage_mb=storage_mb if image_backed(environment) else None,
        ),
        network=NetworkPolicy.ALLOW if allow else NetworkPolicy.DENY,
    )


@dataclass(frozen=True)
class ProfileSelection:
    """The stamped tasks of one source and the evidence that selected their sizes."""

    tasks: list[TaskSpec] = field(default_factory=list)
    profile: EnvironmentProfile | None = None


def profile_source_environments(
    *,
    source_id: str,
    tasks: Sequence[TaskSpec],
    probe: SandboxProbe | None,
    positive_controls: bool = True,
    sample_size: int = DEFAULT_PROFILE_SAMPLE_SIZE,
) -> ProfileSelection:
    """Profile a seeded sample of one source and stamp its selected sizes on every task.

    A source whose tasks already carry complete sizing keeps it; only a machine-bearing
    environment without a size, or a machine-bearing task without a timeout, is profiled, and
    a source with no machine-bearing environment is returned untouched.

    ``positive_controls`` says whether the caller could supply a positive submission (a reference
    solution or a passing rollout). Without one the roles are sized negative-only, with
    ``controls_missing`` recorded and one grid step of headroom over the smallest clean point.
    """
    if sample_size <= 0:
        raise ValueError(f"Profiling requires a positive sample size, got {sample_size}")
    if not needs_profiling(tasks):
        return ProfileSelection(tasks=list(tasks))
    if probe is None:
        require_sized_sandboxes(tasks, source_id=source_id)
        return ProfileSelection(tasks=list(tasks))

    sample = seeded_sample(list(tasks), n=min(sample_size, len(tasks)), seed=PROFILE_SAMPLE_SEED)
    sample_ids = tuple(task.task_id for task in sample)
    timeouts_missing = any(gap.role is None for task in tasks for gap in sizing_gaps(task))
    roles: list[RoleProfile] = []
    for role in SandboxRole:
        role_sample = [
            task
            for task in sample
            if (spec := embedded_taskcompendium_spec(task)) is not None and sandbox_environment(spec, role) is not None
        ]
        if not role_sample:
            roles.append(RoleProfile(role=role, sample_task_ids=(), selected=None))
            continue
        start = _declared_sizing(role_sample, role)
        if start is not None and not timeouts_missing:
            # The role is already sized and every task declares its timeouts: nothing to measure.
            roles.append(
                RoleProfile(role=role, sample_task_ids=tuple(task.task_id for task in role_sample), selected=None)
            )
            continue
        roles.append(
            _profile_role(
                role=role,
                sample=role_sample,
                probe=probe,
                source_id=source_id,
                require_positive=positive_controls,
                start=start,
            )
        )

    sizing_by_role = {profile.role: profile.selected for profile in roles if profile.selected is not None}
    stamped = [stamp_sandbox_sizing(task, sizing_by_role) for task in tasks]
    require_sized_sandboxes(stamped, source_id=source_id)
    profile = EnvironmentProfile(sample_size=len(sample), sample_task_ids=sample_ids, roles=tuple(roles))
    return ProfileSelection(tasks=stamped, profile=profile)


class ControlsSandboxProbe:
    """Measure a candidate sizing with a source's own golden and negative controls.

    ``run_controls`` is ``taskcompendium.pipeline.controls``' entry point as bound by the
    caller. The sampled tasks arrive already stamped with the candidate sizing, so every
    machine a control trial boots carries it; the trial's wall clock bounds the timeouts the
    profile then stamps.
    """

    def __init__(self, run_controls: "ControlTrial", *, backend: str, max_concurrency: int) -> None:
        self._run_controls = run_controls
        self._backend = backend
        self._max_concurrency = max_concurrency

    def probe(self, request: ProbeRequest) -> ProbeOutcome:
        started = time.monotonic()
        result = self._run_controls(
            tasks=list(request.tasks),
            env_output={},
            backend=self._backend,
            max_concurrency=self._max_concurrency,
            control_mode=PROBE_CONTROL_MODE,
        )
        elapsed = time.monotonic() - started
        per_task_seconds = elapsed / max(len(request.tasks), 1)
        golden_failures = sum(1 for failure in result.failures if failure.control_kind == "oracle")
        infra_failures = sum(1 for failure in result.failures if failure.control_kind == "infra")
        golden_tested = result.oracle_tested
        golden_passed = golden_tested - golden_failures
        negative_tested = result.controls_tested
        negative_failed = negative_tested - result.noop_false_positives
        detail = "; ".join(
            f"{failure.task_id}/{failure.control_kind}: {failure.stderr[:200]}" for failure in result.failures[:3]
        )
        print(
            f"[profile] role={request.role.value} sizing={request.sizing.to_dict()} "
            f"controls={result.controls_tested} oracle={result.oracle_tested} noop_fp={result.noop_false_positives} "
            f"infra={infra_failures} failures={len(result.failures)} elapsed={elapsed:.1f}s detail={detail[:300]}",
            flush=True,
        )
        return ProbeOutcome(
            golden_passed=max(golden_passed, 0),
            golden_tested=golden_tested,
            negative_failed=max(negative_failed, 0),
            negative_tested=negative_tested,
            infra_failures=infra_failures,
            trial_seconds_per_task=per_task_seconds,
            detail=detail or json.dumps(result.summary(), sort_keys=True)[:200],
        )


class ControlTrial(Protocol):
    """One control trial over the sampled tasks, as Stage 6's runner executes it."""

    def __call__(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> "ControlTrialResult": ...


class ControlTrialResult(Protocol):
    """The control outcome counts one trial reports for its sampled tasks."""

    @property
    def controls_tested(self) -> int: ...

    @property
    def noop_false_positives(self) -> int: ...

    @property
    def oracle_tested(self) -> int: ...

    @property
    def failures(self) -> Sequence[Any]: ...

    def summary(self) -> dict[str, Any]: ...


PROBE_CONTROL_MODE = ControlMode.NOOP_AND_ORACLE
"""Every probe runs both controls, because a point is selected by both outcomes."""
