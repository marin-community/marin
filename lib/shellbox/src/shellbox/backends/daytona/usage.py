# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate organization headroom from sandbox inventory and supplied quotas."""

import asyncio
import logging
import math
from collections import Counter
from contextlib import aclosing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import NotRequired, TypedDict

from daytona import AsyncDaytona, AsyncSandbox, ListSandboxesQuery, SandboxListSortDirection, SandboxListSortField
from daytona_api_client_async import SandboxDesiredState, SandboxState

from shellbox.backends.daytona.connection import DaytonaConnection

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 30.0
INVENTORY_PAGE_SIZE = 100
# The provider occasionally repeats an ID across pagination boundaries; re-read the
# whole inventory a bounded number of times with a short backoff before failing closed.
INVENTORY_READ_ATTEMPTS = 3
INVENTORY_RETRY_BACKOFF_SECONDS = (1.0, 2.0)
DEFAULT_HEADROOM = 0.2
GB_TO_GIB = 10**9 / 2**30
# Provider quota rules: daytonaio/daytona@b5a5d9e, apps/api/src/organization/constants/.
COMPUTE_CHARGED_STATES = frozenset(
    (
        SandboxState.CREATING,
        SandboxState.RESTORING,
        SandboxState.STARTED,
        SandboxState.STARTING,
        SandboxState.STOPPING,
        SandboxState.PENDING_BUILD,
        SandboxState.BUILDING_SNAPSHOT,
        SandboxState.UNKNOWN,
        SandboxState.PULLING_SNAPSHOT,
        SandboxState.FORKING,
        SandboxState.PAUSING,
        SandboxState.RESUMING,
    )
)
CONDITIONAL_COMPUTE_CHARGED_STATES = frozenset((SandboxState.RESIZING, SandboxState.SNAPSHOTTING))
DISK_CHARGED_STATES = (
    COMPUTE_CHARGED_STATES
    | CONDITIONAL_COMPUTE_CHARGED_STATES
    | frozenset(
        (
            SandboxState.STOPPED,
            SandboxState.PAUSED,
            SandboxState.ARCHIVING,
        )
    )
)


class CapacityReport(TypedDict):
    quota: float
    used: float
    remaining: float
    available: float


class LimitsReport(TypedDict):
    cpu: int
    memory_gb: int
    disk_gb: int
    per_sandbox: dict[str, int]


class SandboxCounts(TypedDict):
    total: int
    started: int
    compute_charged: int
    disk_charged: int
    by_state: dict[str, int]


class ConcurrencyReport(TypedDict):
    profile: dict[str, int]
    by_resource: dict[str, int]
    exceeds_per_sandbox_maximum: list[str]
    limit: int


class UsageReport(TypedDict):
    organization_id: str | None
    observed_at: str
    usage_source: str
    org_limits: LimitsReport
    headroom_fraction: float
    compute_charged_states: list[str]
    conditional_compute_charged_states: list[str]
    conditional_compute_desired_state: str
    disk_charged_states: list[str]
    resources: dict[str, CapacityReport]
    sandboxes: SandboxCounts
    max_concurrency: NotRequired[ConcurrencyReport]


def validate_headroom(headroom: float) -> None:
    if not 0 <= headroom < 1:
        raise ValueError("Headroom must be in [0, 1)")


@dataclass(frozen=True)
class SandboxProfile:
    """Declared per-sandbox allocations in vCPU and whole GiB."""

    cpu: int
    memory_gib: int
    disk_gib: int

    def __post_init__(self) -> None:
        if min(self.cpu, self.memory_gib, self.disk_gib) <= 0:
            raise ValueError("Sandbox allocations must be positive")


@dataclass(frozen=True)
class OrganizationLimits:
    """Owner-supplied organization limits in vCPU and decimal GB."""

    cpu: int
    memory_gb: int
    disk_gb: int
    per_sandbox: SandboxProfile


@dataclass(frozen=True)
class ResourceCapacity:
    quota: float
    used: float

    @property
    def remaining(self) -> float:
        return max(self.quota - self.used, 0.0)

    def available(self, headroom: float) -> float:
        return max(self.quota * (1 - headroom) - self.used, 0.0)


@dataclass(frozen=True)
class AccountUsage:
    """One full inventory reading; an empty inventory has no organization ID."""

    organization_id: str | None
    limits: OrganizationLimits
    cpu: ResourceCapacity
    memory_gib: ResourceCapacity
    disk_gib: ResourceCapacity
    compute_sandboxes: int
    disk_sandboxes: int
    sandbox_states: tuple[tuple[str, int], ...]
    observed_at: str


class RepeatedSandboxIdError(ValueError):
    """One whole-inventory pagination pass yielded a sandbox ID twice."""


async def _read_inventory_once(client: AsyncDaytona) -> list[AsyncSandbox]:
    sandboxes = []
    seen = set()
    query = ListSandboxesQuery(
        limit=INVENTORY_PAGE_SIZE, sort=SandboxListSortField.CREATEDAT, order=SandboxListSortDirection.ASC
    )
    # Activity and names can move rows between pages. Use immutable creation
    # order, and close the instrumented SDK generator in this task on rejection.
    async with aclosing(client.list(query=query, request_timeout=REQUEST_TIMEOUT_SECONDS)) as inventory:
        async for sandbox in inventory:
            if sandbox.id in seen:
                raise RepeatedSandboxIdError(f"Repeated sandbox ID {sandbox.id} in paginated inventory")
            seen.add(sandbox.id)
            sandboxes.append(sandbox)
    return sandboxes


async def inventory_sandboxes(client: AsyncDaytona) -> list[AsyncSandbox]:
    """Read every sandbox across all SDK result pages and account regions.

    Re-reads the whole inventory up to ``INVENTORY_READ_ATTEMPTS`` times with a short
    backoff when one pass repeats a sandbox ID, and fails closed with the original
    error if every pass does.
    """
    failure: RepeatedSandboxIdError | None = None
    for attempt, backoff in enumerate((0.0, *INVENTORY_RETRY_BACKOFF_SECONDS), start=1):
        if backoff:
            await asyncio.sleep(backoff)
        try:
            return await _read_inventory_once(client)
        except RepeatedSandboxIdError as error:
            failure = error
            logger.warning(
                "Daytona sandbox inventory read %d/%d repeated a sandbox ID; re-reading",
                attempt,
                INVENTORY_READ_ATTEMPTS,
            )
    raise ValueError("Repeated sandbox ID in paginated inventory; retry the reading") from failure


async def account_usage_from_client(client: AsyncDaytona, limits: OrganizationLimits) -> AccountUsage:
    """Aggregate allocations using provider compute and disk quota rules."""
    sandboxes = await inventory_sandboxes(client)
    organization_ids = {sandbox.organization_id for sandbox in sandboxes}
    if len(organization_ids) > 1 or (sandboxes and not all(organization_ids)):
        raise ValueError("Sandbox inventory must identify exactly one organization")
    for sandbox in sandboxes:
        if sandbox.state is None or sandbox.state == SandboxState.UNKNOWN_DEFAULT_OPEN_API:
            raise ValueError(f"Sandbox {sandbox.id} has an unclassified state")
        if sandbox.state in CONDITIONAL_COMPUTE_CHARGED_STATES and sandbox.desired_state in (
            None,
            SandboxDesiredState.UNKNOWN_DEFAULT_OPEN_API,
        ):
            raise ValueError(f"Sandbox {sandbox.id} lacks the desired state needed to account for compute")
    compute = [
        sandbox
        for sandbox in sandboxes
        if sandbox.state in COMPUTE_CHARGED_STATES
        or (sandbox.state in CONDITIONAL_COMPUTE_CHARGED_STATES and sandbox.desired_state == SandboxDesiredState.STARTED)
    ]
    disk = [sandbox for sandbox in sandboxes if sandbox.state in DISK_CHARGED_STATES]
    for sandbox in disk:
        for value in (sandbox.cpu, sandbox.memory, sandbox.disk):
            if value is None or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Quota-charged sandbox {sandbox.id} lacks a positive resource allocation")
    states = Counter(sandbox.state.value if sandbox.state else "unknown" for sandbox in sandboxes)
    return AccountUsage(
        organization_id=next(iter(organization_ids), None),
        limits=limits,
        cpu=ResourceCapacity(limits.cpu, sum(sandbox.cpu for sandbox in compute)),
        memory_gib=ResourceCapacity(limits.memory_gb * GB_TO_GIB, sum(sandbox.memory for sandbox in compute)),
        disk_gib=ResourceCapacity(limits.disk_gb * GB_TO_GIB, sum(sandbox.disk for sandbox in disk)),
        compute_sandboxes=len(compute),
        disk_sandboxes=len(disk),
        sandbox_states=tuple(sorted(states.items())),
        observed_at=datetime.now(UTC).isoformat(),
    )


async def account_usage(connection: DaytonaConnection, limits: OrganizationLimits) -> AccountUsage:
    """Aggregate allocations from the selected account's full sandbox inventory."""
    async with connection.client_factory()() as client:
        return await account_usage_from_client(client, limits)


def usage_report(
    usage: AccountUsage, profile: SandboxProfile | None = None, *, headroom: float = DEFAULT_HEADROOM
) -> UsageReport:
    """Return inventory usage and additional capacity below a total-quota reserve."""
    validate_headroom(headroom)
    resources = {"cpu": usage.cpu, "memory_gib": usage.memory_gib, "disk_gib": usage.disk_gib}
    states = dict(usage.sandbox_states)
    report: UsageReport = {
        "organization_id": usage.organization_id,
        "observed_at": usage.observed_at,
        "usage_source": "sandbox_inventory",
        "org_limits": {
            "cpu": usage.limits.cpu,
            "memory_gb": usage.limits.memory_gb,
            "disk_gb": usage.limits.disk_gb,
            "per_sandbox": asdict(usage.limits.per_sandbox),
        },
        "headroom_fraction": headroom,
        "compute_charged_states": sorted(state.value for state in COMPUTE_CHARGED_STATES),
        "conditional_compute_charged_states": sorted(state.value for state in CONDITIONAL_COMPUTE_CHARGED_STATES),
        "conditional_compute_desired_state": SandboxDesiredState.STARTED.value,
        "disk_charged_states": sorted(state.value for state in DISK_CHARGED_STATES),
        "resources": {
            name: {
                "quota": capacity.quota,
                "used": capacity.used,
                "remaining": capacity.remaining,
                "available": capacity.available(headroom),
            }
            for name, capacity in resources.items()
        },
        "sandboxes": {
            "total": sum(states.values()),
            "started": states.get("started", 0),
            "compute_charged": usage.compute_sandboxes,
            "disk_charged": usage.disk_sandboxes,
            "by_state": states,
        },
    }
    if profile is not None:
        requested = asdict(profile)
        maxima = asdict(usage.limits.per_sandbox)
        exceeded = [name for name, value in requested.items() if value > maxima[name]]
        per_resource = {
            name: math.floor(capacity.available(headroom) / requested[name]) for name, capacity in resources.items()
        }
        report["max_concurrency"] = {
            "profile": requested,
            "by_resource": per_resource,
            "exceeds_per_sandbox_maximum": exceeded,
            "limit": 0 if exceeded else min(per_resource.values()),
        }
    return report
