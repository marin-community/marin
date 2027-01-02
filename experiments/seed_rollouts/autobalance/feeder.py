# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Feed seed-rollout teacher queues from regional Interactive Iris CPU jobs."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

import httpx
import pyarrow.parquet as pq
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from daytona import DaytonaError, DaytonaTimeoutError
from finelog.client.log_client import LogClient
from iris.client.client import IrisClient, iris_ctx
from iris.client.workload import JobStatus
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import Entrypoint, JobName, ResourceSpec
from iris.resources.state import JobState, TaskState, is_job_finished
from iris.rpc import controller_pb2, job_pb2
from iris.runtime import telemetry as iris_telemetry
from marin.rollouts.shard_queue import QueueEntry, TeacherQueue
from marin.rollouts.shard_sizing import TARGET_TASKS_PER_SHARD
from marin.rollouts.shards import ShardRow
from rigging import telemetry
from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.distributed_lock import DistributedLease, LeaseLostError, create_lock, lease_refresh
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from rigging.task_errors import RetryDisposition
from rigging.telemetry.serialization import EventBody
from rigging.timing import ExponentialBackoff
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, DAYTONA_TARGET, Account, DaytonaConnection
from shellbox.backends.daytona.errors import daytona_error_identity
from shellbox.backends.daytona.inventory import InventoryChangedError
from shellbox.backends.daytona.machine import OFFLINE_DISCARD_EVENT
from shellbox.backends.daytona.usage import CapacityReport, RegionCounts, SandboxProfile, account_usage, usage_report
from shellbox.backends.daytona.usage_cli import ACCOUNT_LIMITS

from experiments.seed_rollouts.agentic.daytona_discards import DISCARD_RUNNER, read_discards
from experiments.seed_rollouts.agentic.queue_runner import (
    CUA_DESKTOP_SOURCE,
    SANDBOX_ACCOUNTS_BY_SOURCE,
    SourcePin,
    TrialScheduling,
    canonical_claim_order,
    covered_queue_shards,
    read_matrix_source_priority,
    sandbox_demand_path,
    should_skip,
    stop_marker,
)
from experiments.seed_rollouts.agentic.runner import (
    SANDBOX_CLAIMANT_LABEL,
    SANDBOX_CPUS,
    SANDBOX_DISK_MB,
    SANDBOX_MEMORY_MB,
    TOGETHER_JUDGE_HOST,
    sandbox_claimant_id,
)
from experiments.seed_rollouts.agentic.sandbox_admission import (
    SandboxBudget,
    SizedShardWindow,
    cache_task_budgets,
    price_window,
)
from experiments.seed_rollouts.autobalance.autoscaler import (
    DEFAULT_CONFIG,
    RECOVERY_KV_LIMIT,
    VERIFIED_SEQUENCE_LIMITS,
    AliasLoad,
    TelemetrySnapshot,
    UnqueuedLoad,
    _log_server_url,
    observed_vllm_versions,
    probe_vllm,
)
from experiments.seed_rollouts.autobalance.queue_build import (
    FACET_SOURCE,
    hublot_remainder_rows,
    read_active_slots,
    read_pool,
    read_reserved_task_keys,
    root_running,
    select_rows,
)
from experiments.seed_rollouts.launch_streams import queue_entrypoint

logger = logging.getLogger(__name__)
OWNER = "benfeuer"
RNO_CLUSTER = "cw-rno2a"
CLUSTER_REGIONS = {
    RNO_CLUSTER: "RNO2A",
    "cw-us-east-02a": "US-EAST-02A",
    "cw-us-east-08a": "US-EAST-08A",
    "cw-us-west-01a": "US-WEST-01A",
}
BATCH_CLUSTERS = frozenset({"cw-us-west-01a", "cw-us-east-08a"})
HUBLOT_ROUTE = "/benfeuer/hublot-155/hublot-155"
HUBLOT_ROOT = "/benfeuer/hublot-155-main-overlay"
HUBLOT_CANONICAL_PREFIX = "/benfeuer/hublot-155-canonical-production-"
HANDOFF_188_FILE = "handoff-188.json"
HANDOFF_RL_FILE = "handoff-rl.json"
R13_JOB_PREFIX = f"/{OWNER}/sft2-rl-mochi-r13"
RL_PROJECT_CPU_LIMIT = 3000
RL_R13_CPU_RESERVE = 1200
DATA_USAGE_FRACTION = 0.85
DATA_QUOTA = {"cpu": 2000, "memory_gib": 4096, "disk_gib": 10240}
EVAL_RESERVE = 0.20
HUBLOT_SAMPLE_FILE = "hublot.json"
FLEET_FILE = "fleet.json"
CONTROLLER_OWNER_FILE = "controller-owner.json"
CONTROLLER_LOCK_FILE = "controller.json"
DISPATCH_LOCK_FILE = "dispatch.json"
ADMISSION_LOCK_FILE = "admission.json"
TASK_SIZE_ADMISSION_FILE = "task-sized-admission-v1.json"
ENGINE_SEQUENCE_LIMITS_FILE = "verified-engine-sequence-limits-20270102.json"
PROFILE = SandboxProfile(SANDBOX_CPUS, SANDBOX_MEMORY_MB // 1024, SANDBOX_DISK_MB // 1024)
STANDARD_BUDGET = SandboxBudget(PROFILE.cpu, PROFILE.memory_gib, PROFILE.disk_gib)
REFILL_HOURS = 3
HUBLOT_REFILL_HOURS = 2
HUBLOT_REFILL_BATCH_KEYS = 4096
HUBLOT_RELEASE_PREFIX = "hublot-v"
POSTGRES_HOLD_SOURCE = "birdsql/six-gym-pg-1.5"
HUBLOT_STOCK_DIR = "canonical-shards"
HIGH_KV = 0.90
ADMISSION_TARGET_KV = 0.70
ADMISSION_WAITING_PER_ENGINE = 1.0
ADMISSION_GROWTH = 1.5
CONTROLLER_INTERVAL_SECONDS = 60
QUEUE_RECONCILE_INTERVAL = 240
CONCURRENT_CLAIMANT_SUBMITS = 8
SATURATION_RECOVERY_PASSES = 3
DISCARD_WINDOW = 30 * 60
CLAIMANT_WARMUP = 5 * 60
DISCARD_SPIKE = 6
INVENTORY_ATTEMPTS = 3
REGIONAL_RESERVATION_TTL = 15 * 60
CONTROLLER_LOCK_RETRY = 15
FEEDER_TELEMETRY_NAMESPACE = "telemetry_v1.seed155_feeder"
FEEDER_ACTION_TELEMETRY_SERVICE = "seed155-feeder-actions"
ACCOUNT_PATTERN = "|".join(Account)
CLAIMANT_ACCOUNT = re.compile(
    rf"/{re.escape(OWNER)}/feeder-[^/]+/feeder-(?P<route>[^/]+)-"
    rf"(?P<account>{ACCOUNT_PATTERN})-[0-9a-f]{{12}}(?:/|$)"
)
AUTH_ERRORS = {Code.UNAUTHENTICATED, Code.PERMISSION_DENIED}
ACTIVE_STATES = (JobState.PENDING, JobState.BUILDING, JobState.RUNNING)


@dataclass(frozen=True)
class ApprovedManifest:
    release: str
    manifest: str
    source: str


@dataclass(frozen=True)
class Route:
    name: str
    teacher: str
    cluster: str
    endpoint: str
    running_per_worker: int
    concurrency: int
    handoff: bool = False
    queue_receipt: str | None = None
    pi_bundle: str | None = None
    opencode_bundle: str | None = None
    fallback_min_concurrency: int | None = None
    max_starts_per_pass: int = 1
    priced_window_keys: int | None = None
    admission_kv_limit: float | None = None
    adaptive_admission: bool = False
    shards_per_claimant: int = 1
    trial_scheduling: TrialScheduling = TrialScheduling.BATCHED

    def __post_init__(self) -> None:
        if self.admission_kv_limit is not None and not 0 < self.admission_kv_limit <= HIGH_KV:
            raise ValueError(f"{self.name} admission KV limit must be above zero and at most {HIGH_KV}")
        if self.max_starts_per_pass < 1:
            raise ValueError(f"{self.name} must allow at least one start per pass")
        if self.priced_window_keys is not None and self.priced_window_keys < self.concurrency:
            raise ValueError(f"{self.name} must price at least one full width of keys")
        if self.shards_per_claimant < 1:
            raise ValueError(f"{self.name} must allow at least one shard per claimant")
        minimum = self.fallback_min_concurrency
        if minimum is not None and not 2 <= minimum < self.concurrency:
            raise ValueError(f"{self.name} fallback concurrency must be at least two and below its standard width")

    @property
    def prefix(self) -> str:
        return f"feeder-{self.name}-"

    @property
    def queue_key(self) -> str:
        return self.name if self.queue_receipt else self.teacher


@dataclass(frozen=True)
class RateSample:
    refreshed_at: str
    indexed: dict[str, int]
    graded: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DaytonaCapacity:
    """Provider headroom and the charged allocations matching claimant labels."""

    headroom: int
    counts: RegionCounts
    charged: Mapping[str, SandboxProfile]
    resources: Mapping[str, CapacityReport] = field(default_factory=dict)
    charged_sandboxes: Mapping[str, int] = field(default_factory=dict)


class DaytonaInventoryUnavailable(RuntimeError):
    """The current pass has no usable, fresh provider inventory."""


def reservation_credit(reservations: dict[str, int], charged_sandboxes: Mapping[str, int]) -> int:
    """Credit each compute-charged sandbox once, independent of its size."""
    return sum(min(reserved, charged_sandboxes.get(claimant, 0)) for claimant, reserved in reservations.items())


@dataclass(frozen=True)
class ControllerOwnership:
    """The regional admission owner and the roots still finishing existing claims."""

    active: str
    retiring: tuple[str, ...] = ()


def next_controller_owner(
    current: ControllerOwnership | None, parent: str, predecessor: str | None, running: set[str]
) -> ControllerOwnership:
    """Transfer admissions after an exact handoff while preserving retiring parents."""
    if current is None:
        if predecessor is not None:
            raise ValueError("The predecessor has not registered regional ownership")
        return ControllerOwnership(parent)
    retiring = tuple(root for root in current.retiring if root in running)
    if parent == current.active or parent in retiring:
        return ControllerOwnership(current.active, retiring)
    if predecessor is not None and predecessor != current.active:
        raise ValueError(f"The regional admission owner is {current.active}, expected {predecessor}")
    if current.active in running:
        if predecessor is None:
            return ControllerOwnership(current.active, retiring)
        retiring = (*retiring, current.active)
    return ControllerOwnership(parent, retiring)


@dataclass(frozen=True)
class StreamDecision:
    reason: str
    start: Account | None = None
    fence: tuple[str, ...] = ()
    concurrency: int | None = None


@dataclass(frozen=True)
class QueueRunway:
    queue: str
    root: str
    coverage_receipt: str
    sources: tuple[str, ...]
    source_pins: tuple[SourcePin, ...]
    unclaimed: int
    leased: int
    all_leases: int
    unclaimed_tasks: int
    rows_per_hour: float | None
    unclaimed_hours: float | None
    unclaimed_archive_resumes: int = 0
    release_prefix: str | None = None
    canonical_shards: str | None = None
    unclaimed_sources: tuple[str, ...] = ()


@dataclass
class QueueAdmissionSnapshot:
    """Previously verified queue stock for lightweight admission passes between reconciliations."""

    refreshed_at: int = 0
    eligible_config: str = ""
    reports: dict[str, QueueRunway] = field(default_factory=dict)
    ready: dict[str, list[QueueEntry]] = field(default_factory=dict)
    prices: dict[tuple[str, str], SandboxBudget] = field(default_factory=dict)

    def current(self, now: int, eligible_config: str) -> bool:
        return (
            0 <= now - self.refreshed_at < QUEUE_RECONCILE_INTERVAL
            and self.eligible_config == eligible_config
            and any(self.ready.values())
        )

    def available(self) -> dict[str, QueueRunway]:
        return {
            key: replace(
                runway,
                unclaimed=len(entries),
                unclaimed_tasks=sum(len(entry.row["task_keys"]) for entry in entries),
                unclaimed_sources=tuple(dict.fromkeys(str(entry.row["source"]) for entry in entries)),
            )
            for key, runway in self.reports.items()
            for entries in (self.ready.get(key, []),)
        }

    def consume(self, offered: set[tuple[str, str]]) -> None:
        for key, runway in self.reports.items():
            if key in self.ready:
                self.ready[key] = [entry for entry in self.ready[key] if (runway.root, entry.shard_id) not in offered]


def one_waiting_request_below_half_load(route: Route, load: AliasLoad) -> bool:
    """Recognize a single queued request on a lightly loaded multi-worker route."""
    return (
        load.workers > 1
        and load.waiting == 1
        and load.broker_queue == 0
        and load.kv_cache_usage < RECOVERY_KV_LIMIT
        and 2 * load.running < route.running_per_worker * load.workers
    )


def spare_on_unqueued_workers(route: Route, load: AliasLoad) -> float:
    """Bound the headroom available to the request router during local queueing."""
    if load.waiting <= 0 or load.broker_queue > 0 or load.kv_cache_usage >= HIGH_KV:
        return 0.0
    if load.unqueued is not None:
        return max(0.0, load.unqueued.workers * route.running_per_worker - load.unqueued.running)
    if load.kv_cache_usage >= RECOVERY_KV_LIMIT:
        return 0.0
    # Charge each queued request to a different worker and every running request to the workers left.
    unqueued_workers = load.workers - math.ceil(load.waiting)
    return max(0.0, unqueued_workers * route.running_per_worker - load.running)


def measured_saturation(route: Route, load: AliasLoad | None) -> float | None:
    """Use queue pressure to calibrate once a full stream's worth of requests is running."""
    if load is None or load.workers <= 0 or load.waiting <= 0 or load.running < route.concurrency:
        return None
    if spare_on_unqueued_workers(route, load) >= route.concurrency or one_waiting_request_below_half_load(route, load):
        return None
    return load.running / load.workers


@dataclass(frozen=True)
class SaturationEstimate:
    running_per_worker: float
    recovery_passes: int = 0
    average_waiting: float = 0.0
    average_broker_queue: float = 0.0
    average_kv_cache_usage: float | None = None


def update_saturation(route: Route, load: AliasLoad | None, previous: SaturationEstimate | None) -> SaturationEstimate:
    """Estimate a safe serving target from the most recent load."""
    if route.adaptive_admission and load is not None and load.workers:
        observed = load.running / load.workers
        baseline = max(observed, route.running_per_worker, route.concurrency / load.workers)
        growth_limit = math.ceil(baseline * ADMISSION_GROWTH)
        kv = load.average_kv_cache_usage
        if kv is None:
            previous_kv = previous.average_kv_cache_usage if previous else None
            kv = (load.kv_cache_usage + previous_kv) / 2 if previous_kv is not None else load.kv_cache_usage
        kv_target = baseline * ADMISSION_TARGET_KV / kv if kv else growth_limit
        sequence_limit = load.sequence_capacity / load.workers if load.sequence_capacity is not None else growth_limit
        target = min(sequence_limit, growth_limit, max(route.concurrency / load.workers, kv_target))
        waiting = load.average_waiting
        if waiting is None:
            waiting = (load.waiting + (previous.average_waiting if previous else 0.0)) / 2
        broker_queue = load.average_broker_queue
        if broker_queue is None:
            broker_queue = (load.broker_queue + (previous.average_broker_queue if previous else 0.0)) / 2
        return SaturationEstimate(
            target, average_waiting=waiting, average_broker_queue=broker_queue, average_kv_cache_usage=kv
        )
    measured = measured_saturation(route, load)
    if measured is not None:
        return SaturationEstimate(measured)
    target = previous or SaturationEstimate(route.running_per_worker)
    if load is not None and load.workers > 0 and not has_serving_pressure(load):
        # A healthy observation demonstrates capacity above the configured startup target.
        observed_running = load.running / load.workers
        if observed_running > max(route.running_per_worker, target.running_per_worker):
            return SaturationEstimate(observed_running)
    if (
        load is None
        or load.workers <= 0
        or target.running_per_worker >= route.running_per_worker
        or load.waiting > 0
        or load.broker_queue > 0
        or load.kv_cache_usage >= RECOVERY_KV_LIMIT
        or load.running < target.running_per_worker * load.workers - route.concurrency / 2
    ):
        return SaturationEstimate(target.running_per_worker)
    passes = target.recovery_passes + 1
    if passes < SATURATION_RECOVERY_PASSES:
        return replace(target, recovery_passes=passes)
    widened = target.running_per_worker + route.concurrency / load.workers
    return SaturationEstimate(min(route.running_per_worker, widened))


def has_serving_pressure(load: AliasLoad) -> bool:
    return load.kv_cache_usage >= HIGH_KV or load.waiting > 0 or load.broker_queue > 0


def adaptive_start_gap(load: AliasLoad, target: float) -> int:
    """Count the request slots that can be refilled without sustained serving pressure."""
    waiting = load.average_waiting if load.average_waiting is not None else load.waiting
    broker_queue = load.average_broker_queue if load.average_broker_queue is not None else load.broker_queue
    kv = load.average_kv_cache_usage if load.average_kv_cache_usage is not None else load.kv_cache_usage
    if kv >= ADMISSION_TARGET_KV or waiting + broker_queue >= ADMISSION_WAITING_PER_ENGINE * load.workers:
        return 0
    return max(0, int(load.workers * target - load.running))


def adaptive_stream(
    width: int,
    headroom: Mapping[Account, int],
    account_priority: tuple[Account, ...],
    *,
    reason: str,
) -> StreamDecision:
    """Fill the requested capacity from one account without borrowing from another."""
    accounts = tuple((account, min(width, headroom.get(account, 0))) for account in account_priority)
    account, actual = max(accounts, key=lambda item: item[1], default=(None, 0))
    if not actual or account is None:
        return StreamDecision("daytona_reserve")
    return StreamDecision(reason, start=account, concurrency=actual)


def decide_streams(
    route: Route,
    load: AliasLoad | None,
    roots: tuple[str, ...],
    *,
    starting: bool,
    unclaimed_tasks: int,
    headroom: dict[Account, int],
    handed_off: bool,
    draining: bool = False,
    measured_running_per_worker: float | None = None,
    closed_account_roots: tuple[str, ...] = (),
    account_priority: tuple[Account, ...] = (Account.DATA, Account.EVAL),
) -> StreamDecision:
    """Make at most one load adjustment between observations, or drain a handed-off route."""
    if handed_off:
        return StreamDecision("handoff", fence=roots)
    if closed_account_roots:
        return StreamDecision("daytona_account_handoff", fence=closed_account_roots)
    if load is None:
        return StreamDecision("metrics_unavailable")
    if route.admission_kv_limit is not None and load.kv_cache_usage >= route.admission_kv_limit:
        return StreamDecision("kv_admission_limit")
    if route.adaptive_admission:
        if starting:
            return StreamDecision("claimant_starting")
        if unclaimed_tasks <= 0:
            return StreamDecision("queue_drained")
        target = measured_running_per_worker or route.running_per_worker
        width = min(route.concurrency, adaptive_start_gap(load, target), unclaimed_tasks)
        if width < 1:
            return StreamDecision("serving_pressure")
        return adaptive_stream(width, headroom, account_priority, reason="spare_serving_capacity")
    unqueued_spare = spare_on_unqueued_workers(route, load)
    has_pressure = has_serving_pressure(load)
    if has_pressure and unqueued_spare < route.concurrency:
        if draining and load.kv_cache_usage < HIGH_KV:
            return StreamDecision("serving_pressure_draining")
        if starting or one_waiting_request_below_half_load(route, load):
            return StreamDecision("serving_pressure")
        return StreamDecision("serving_pressure", fence=roots[-1:])
    if starting:
        return StreamDecision("claimant_starting")
    if unclaimed_tasks <= 0:
        return StreamDecision("queue_drained")
    target = measured_running_per_worker or route.running_per_worker
    spare = unqueued_spare if has_pressure else load.workers * target - load.running
    if spare < route.concurrency / 2:
        return StreamDecision("near_saturation")
    account = next(
        (candidate for candidate in account_priority if headroom.get(candidate, 0) >= route.concurrency), None
    )
    if account is None:
        return StreamDecision("daytona_reserve")
    return StreamDecision("spare_serving_capacity", start=account)


def extra_stream_accounts(
    route: Route,
    load: AliasLoad,
    running_per_worker: float,
    unclaimed_shards: int,
    headroom: Mapping[Account, int],
    account_priority: tuple[Account, ...],
) -> tuple[Account, ...]:
    """Fit extra full-width streams after charging the route's first admission against measured load."""
    spare = (
        spare_on_unqueued_workers(route, load)
        if has_serving_pressure(load)
        else load.workers * running_per_worker - load.running
    )
    extra = min(route.max_starts_per_pass - 1, unclaimed_shards)
    available = dict(headroom)
    accounts = []
    for index in range(extra):
        if not spare >= (index + 2) * route.concurrency:
            break
        account = next((org for org in account_priority if available.get(org, 0) >= route.concurrency), None)
        if account is None:
            break
        available[account] -= route.concurrency
        accounts.append(account)
    return tuple(accounts)


def decide_fallback_stream(
    route: Route,
    load: AliasLoad,
    decision: StreamDecision,
    headroom: Mapping[Account, int],
    account_priority: tuple[Account, ...],
    *,
    measured_running_per_worker: float,
    active_fallback_slots: Mapping[Account, int],
) -> StreamDecision:
    """Fit a bounded shard alongside the remaining demand of earlier bounded shards."""
    minimum = route.fallback_min_concurrency
    if minimum is None or decision.reason != "daytona_reserve":
        return decision
    measured_unqueued = load.unqueued is not None and load.broker_queue == 0 and load.kv_cache_usage < RECOVERY_KV_LIMIT
    low_load_limit = load.workers * route.running_per_worker / 2
    if not measured_unqueued and load.running > low_load_limit:
        if load.workers > 1 or load.kv_cache_usage >= RECOVERY_KV_LIMIT:
            return decision
    if load.waiting > 0:
        serving_spare = int(spare_on_unqueued_workers(route, load))
    else:
        serving_spare = int(load.workers * measured_running_per_worker - load.running)
    for account in account_priority:
        bounded_spare = route.concurrency - 1 - active_fallback_slots.get(account, 0)
        concurrency = min(bounded_spare, serving_spare, headroom.get(account, 0))
        if concurrency >= minimum:
            return StreamDecision("bounded_spare_capacity", start=account, concurrency=concurrency)
    return decision


def admission_priority(
    route: Route, load: AliasLoad | None, runway: QueueRunway | None, active_streams: int, last_launch: int
) -> tuple[bool, bool, bool, float, float, int]:
    """Favor archive recovery and then serving headroom per replica."""
    has_work = runway is not None and runway.unclaimed_tasks > 0
    resumes = has_work and runway is not None and runway.unclaimed_archive_resumes > 0
    if load is None or load.workers <= 0:
        return not resumes, active_streams > 0, True, float("inf"), float("inf"), last_launch
    idle = has_work and load.running == 0 and load.waiting == 0
    utilization = load.running / (load.workers * max(1, route.running_per_worker))
    return not resumes, active_streams > 0, not idle, utilization, active_streams / load.workers, last_launch


def rate_between(previous: RateSample | None, current: RateSample) -> dict[str, float]:
    """Measure index growth across distinct Hublot refreshes, using refresh time."""
    if previous is None:
        return {}
    elapsed = (
        datetime.fromisoformat(current.refreshed_at) - datetime.fromisoformat(previous.refreshed_at)
    ).total_seconds()
    if elapsed <= 0:
        return {}
    return {
        teacher: (count - previous.indexed[teacher]) * 3600 / elapsed
        for teacher, count in current.indexed.items()
        if teacher in previous.indexed and count >= previous.indexed[teacher]
    }


def next_refill(
    backlog: tuple[ApprovedManifest, ...], published: set[str], tasks: int, rows_per_hour: float | None
) -> ApprovedManifest | None:
    """Offer the first pending approved manifest when fewer than three hours remain."""
    if tasks and (not rows_per_hour or tasks >= REFILL_HOURS * rows_per_hour):
        return None
    return next((entry for entry in backlog if entry.release not in published), None)


def queue_candidates(config: dict, route: Route, sources: frozenset[str]) -> tuple[Route, ...]:
    """Reuse existing lease namespaces when an approved pool was already published separately."""
    if route.teacher in (config["feeder"].get("canonical_refill") or {}).get("teachers", ()):
        return (replace(route, queue_receipt=None),)
    backlog = config["feeder"]["queues"][route.teacher]["backlog"]
    approved = tuple(
        replace(route, name=f"{route.teacher}:{pool['release']}", queue_receipt=pool["receipt"])
        for pool in backlog
        if "receipt" in pool
        and pool["cluster"] == route.cluster
        and pool["receipt"] != route.queue_receipt
        and (not sources or pool["source"] in sources)
    )
    if route.queue_receipt:
        return route, *approved, replace(route, queue_receipt=None)
    return (*approved, route)


def read_approved_fleet(config: dict, shared: StoragePath) -> dict:
    """Read the approved queue catalog while retaining the deployed regional routes."""
    current = read_shared_snapshot(shared / FLEET_FILE)
    if current is None:
        return config
    feeder = config["feeder"]
    updated = current["feeder"]
    if (
        current["queue_root"] != config["queue_root"]
        or updated["coverage_receipt"] != feeder["coverage_receipt"]
        or updated["out_root"] != feeder["out_root"]
        or {teacher: entry["queue"] for teacher, entry in updated["queues"].items()}
        != {teacher: entry["queue"] for teacher, entry in feeder["queues"].items()}
    ):
        raise ValueError("A fleet catalog update must use the deployed queues and coverage receipt")
    catalog = {**feeder, "queues": updated["queues"]}
    if "canonical_refill" in updated:
        catalog["canonical_refill"] = updated["canonical_refill"]
    return {**config, "feeder": catalog}


def publish_approved_fleet(config: dict, shared: StoragePath, cluster: str) -> None:
    """Replace the shared catalog once per change and preserve concurrent approvals."""
    path = shared / FLEET_FILE
    catalog = conditional_object(str(path))
    previous = catalog.read()
    if previous is not None and json.loads(previous.data) == config:
        logger.info("Fleet catalog is already published")
        return
    try:
        catalog.write((json.dumps(config) + "\n").encode(), expected_version=previous.version if previous else None)
    except ConditionalWriteError:
        current = catalog.read()
        if current is None or json.loads(current.data) != config:
            raise
        return
    record(shared / cluster, "actions", {"action": "publish_fleet", "path": str(path)}, dry_run=False)


def rl_headroom(capacity: DaytonaCapacity) -> int:
    """Bound new RL sandboxes by physical quota, r13 headroom, and charged rollout CPUs."""
    free_cpu = capacity.resources["cpu"]["remaining"]
    project_cpu = sum(allocation.cpu for allocation in capacity.charged.values())
    return max(
        0,
        min(
            capacity.headroom,
            int((free_cpu - RL_R13_CPU_RESERVE) // PROFILE.cpu),
            (RL_PROJECT_CPU_LIMIT - project_cpu) // PROFILE.cpu,
        ),
    )


def resource_headroom(account: Account, capacity: DaytonaCapacity) -> SandboxBudget:
    """Return the existing account limits without rounding them down to standard sandboxes."""
    cpu = capacity.resources["cpu"]["available"]
    if account is Account.RL:
        billed = sum(allocation.cpu for allocation in capacity.charged.values())
        cpu = min(cpu, capacity.resources["cpu"]["remaining"] - RL_R13_CPU_RESERVE, RL_PROJECT_CPU_LIMIT - billed)
    return SandboxBudget(
        cpu, capacity.resources["memory_gib"]["available"], capacity.resources["disk_gib"]["available"]
    ).nonnegative()


def pending_resource_demand(
    counts: Mapping[str, int], costs: Mapping[str, SandboxBudget], capacity: DaytonaCapacity
) -> SandboxBudget:
    """Reserve unobserved starts, crediting a sized claimant by the resources Daytona bills."""
    pending = SandboxBudget()
    for claimant, count in counts.items():
        cost = costs.get(claimant)
        if cost is None:
            pending += STANDARD_BUDGET * max(0, count - capacity.charged_sandboxes.get(claimant, 0))
            continue
        billed = capacity.charged.get(claimant)
        credit = SandboxBudget(billed.cpu, billed.memory_gib, billed.disk_gib) if billed else SandboxBudget()
        pending += (cost - credit).nonnegative()
    return pending


def standard_slots(budget: SandboxBudget) -> int:
    return int(min(budget.cpu / PROFILE.cpu, budget.memory_gib / PROFILE.memory_gib, budget.disk_gib / PROFILE.disk_gib))


def r13_drain_requested(client: IrisClient, shared: StoragePath, cluster: str, *, dry_run: bool) -> bool:
    """Share a training hold from the peer hosting r13 until that peer sees its root end."""
    directory = shared / "r13-training"
    status_path = directory / f"{cluster}.json"
    previous = (read_shared_snapshot(status_path) or {}).get("roots", [])
    observed = client.list_jobs(prefix=R13_JOB_PREFIX)
    by_root = {str(job.job_id): job for job in observed if job.job_id.is_root}
    running = {
        "/" + "/".join(str(job.job_id).strip("/").split("/")[:2])
        for job in observed
        if job.state is JobState.RUNNING
        and job.resources.device is not None
        and job.task_state_counts.get(TaskState.RUNNING, 0) > 0
    }
    held = sorted(
        root for root in running.union(previous) if root not in by_root or not is_job_finished(by_root[root].state)
    )
    if held != previous and not dry_run:
        directory.mkdirs()
        status_path.write_text(json.dumps({"roots": held}))
    return bool(held) or any(
        (read_shared_snapshot(directory / f"{peer}.json") or {}).get("roots")
        for peer in CLUSTER_REGIONS
        if peer != cluster
    )


def data_capacity(capacity: DaytonaCapacity) -> DaytonaCapacity:
    """Size DATA admissions below the approved ceilings and physical quota."""
    resources = {
        name: {
            **resource,
            "available": max(0.0, min(resource["quota"], DATA_QUOTA[name] * DATA_USAGE_FRACTION) - resource["used"]),
        }
        for name, resource in capacity.resources.items()
    }
    profile = asdict(PROFILE)
    headroom = min(math.floor(resource["available"] / profile[name]) for name, resource in resources.items())
    return replace(capacity, headroom=headroom, resources=resources)


async def daytona_capacity(accounts: tuple[Account, ...]) -> dict[Account, DaytonaCapacity]:
    async def read(account: Account) -> tuple[Account, DaytonaCapacity]:
        connection = DaytonaConnection(api_key=require_secret(ACCOUNT_KEY_ENVS[account]))
        backoff = ExponentialBackoff(initial=1.0, maximum=5.0, jitter=0.25)
        for attempt in range(INVENTORY_ATTEMPTS):
            try:
                usage = await account_usage(connection, ACCOUNT_LIMITS[account], allocation_label=SANDBOX_CLAIMANT_LABEL)
            except (InventoryChangedError, DaytonaError) as error:
                reason = type(error).__name__
                if isinstance(error, DaytonaError):
                    identity = daytona_error_identity(error, operation="inventory")
                    if identity.provider_status_code is not None:
                        reason = f"{reason} HTTP {identity.provider_status_code}"
                    retryable_timeout = (
                        isinstance(error, DaytonaTimeoutError)
                        and identity.retry_disposition is not RetryDisposition.PERMANENT
                    )
                    if identity.retry_disposition is not RetryDisposition.TRANSIENT and not retryable_timeout:
                        raise RuntimeError(f"Daytona inventory rejected for {account} ({reason})") from None
                if attempt + 1 == INVENTORY_ATTEMPTS:
                    raise DaytonaInventoryUnavailable(
                        f"Daytona inventory unavailable for {account} ({reason})"
                    ) from None
                delay = backoff.next_interval()
                logger.warning("Retrying Daytona inventory for %s (%s) in %.2f seconds", account, reason, delay)
                await asyncio.sleep(delay)
            else:
                reserve = EVAL_RESERVE if account is Account.EVAL else 0.0
                report = usage_report(usage, PROFILE, headroom=reserve)["regions"][DAYTONA_TARGET]
                region = next(region for region in usage.regions if region.region == DAYTONA_TARGET)
                capacity = DaytonaCapacity(
                    headroom=report["max_concurrency"]["limit"],
                    counts=report["sandboxes"],
                    charged=region.labelled_compute,
                    resources=report["resources"],
                    charged_sandboxes=region.labelled_compute_counts,
                )
                if account is Account.RL:
                    capacity = replace(capacity, headroom=rl_headroom(capacity))
                if account is Account.DATA:
                    capacity = data_capacity(capacity)
                return account, capacity
        raise AssertionError("Inventory attempts exhausted")

    return dict(await asyncio.gather(*(read(account) for account in accounts)))


def hublot_sample() -> RateSample | None:
    endpoints = iris_ctx().resolver.resolve(HUBLOT_ROUTE).endpoints
    canonical = [ep for ep in endpoints if ep.metadata.get("job_id", "").startswith(HUBLOT_CANONICAL_PREFIX)]
    legacy = [ep for ep in endpoints if ep.metadata.get("job_id") == HUBLOT_ROOT]
    failure = None
    for endpoint in (*canonical, *legacy):
        try:
            result = httpx.get(endpoint.url.rstrip("/") + "/api/overview?mode=agentic", timeout=30)
            result.raise_for_status()
        except httpx.TransportError as error:
            failure = error
            continue
        payload = result.json()
        if refreshed_at := payload["refresh"]["last_refresh_at"]:
            return RateSample(
                refreshed_at,
                {row["teacher"]: row["indexed_rows"] for row in payload["teachers"]},
                {row["teacher"]: row["graded_rows"] for row in payload["teachers"]},
            )
    if failure is not None:
        raise failure
    return None


def refresh_hublot(shared: StoragePath, *, dry_run: bool) -> RateSample | None:
    """Sample the regional Hublot endpoint and publish its snapshot for other controllers."""
    sample = hublot_sample()
    if sample is not None and not dry_run:
        (shared / HUBLOT_SAMPLE_FILE).write_text(json.dumps(asdict(sample)))
    return sample


def read_shared_snapshot(path: StoragePath) -> dict | None:
    """Read a mutable snapshot with one whole-object request."""
    # A ranged read pins an ETag that can change when another controller updates the snapshot.
    fs, key = url_to_fs(str(path))
    try:
        return json.loads(fs.cat_file(key))
    except FileNotFoundError:
        return None


def update_throughput(
    shared: StoragePath, rate_window: list[RateSample], sample: RateSample | None, *, dry_run: bool
) -> dict[str, float]:
    """Share a prefetched Hublot sample and measure between distinct index refreshes."""
    path = shared / HUBLOT_SAMPLE_FILE
    published = read_shared_snapshot(path)
    if sample is not None and (published is None or sample.refreshed_at > published["refreshed_at"]):
        if not dry_run:
            path.write_text(json.dumps(asdict(sample)))
    elif published is not None:
        sample = RateSample(**published)
    if sample is not None and (not rate_window or sample.refreshed_at > rate_window[-1].refreshed_at):
        rate_window[:] = [*rate_window[-1:], sample]
    return rate_between(*rate_window) if len(rate_window) == 2 else {}


@dataclass(frozen=True)
class DiscardSummary:
    per_runner: dict[str, float]
    per_account: Counter[Account]
    per_route: dict[str, Counter[Account]]

    def backoff(self, route: Route) -> frozenset[Account]:
        return frozenset(
            account for account, count in self.per_route.get(route.name, {}).items() if count >= DISCARD_SPIKE
        )

    def eligible_accounts(self, route: Route, accounts: tuple[Account, ...]) -> tuple[Account, ...]:
        """Prefer the account with fewer recent discards on this route."""
        counts = self.per_route.get(route.name, {})
        blocked = self.backoff(route)
        return tuple(sorted((account for account in accounts if account not in blocked), key=lambda a: counts.get(a, 0)))


def offline_discards(log: LogClient, now: int, receipt_root: StoragePath) -> DiscardSummary:
    """Count distinct offline sandboxes across claimant telemetry and retained logs."""
    start = (now - DISCARD_WINDOW) * 1000
    discards = {
        event.sandbox_id: (event.runner_id, event.job_id) for event in read_discards(receipt_root, start, now * 1000)
    }
    if any(namespace.namespace == FEEDER_TELEMETRY_NAMESPACE for namespace in log.list_namespaces()):
        events = log.query(
            f"""
            SELECT job_id, body_json FROM "{FEEDER_TELEMETRY_NAMESPACE}"
            WHERE timestamp_ms >= {start} AND timestamp_ms < {now * 1000}
              AND name = '{OFFLINE_DISCARD_EVENT}' AND job_id LIKE '/{OWNER}/%'
            """
        ).to_pylist()
        for event in events:
            body = json.loads(event["body_json"])
            discards[body["sandbox_id"]] = (body["runner_id"], event["job_id"])
    rows = log.query(
        f"""
        SELECT DISTINCT "key", epoch_ms, data
        FROM "log"
        WHERE epoch_ms >= {start} AND epoch_ms < {now * 1000}
          AND ("key" LIKE '/{OWNER}/feeder-%' OR "key" LIKE '/{OWNER}/seed-roster-queue-%')
          AND data LIKE '%Discarding offline Daytona sandbox=%'
        """
    ).to_pylist()
    for row in rows:
        if match := DISCARD_RUNNER.search(str(row["data"])):
            discards.setdefault(match[1], (match[2], row["key"]))
    counts: Counter[str] = Counter()
    accounts: Counter[Account] = Counter()
    routes: dict[str, Counter[Account]] = defaultdict(Counter)
    for runner, owner in discards.values():
        counts[runner] += 1
        if claimant := CLAIMANT_ACCOUNT.match(owner):
            account = Account(claimant["account"])
            accounts[account] += 1
            routes[claimant["route"]][account] += 1
    return DiscardSummary({runner: count * 3600 / DISCARD_WINDOW for runner, count in counts.items()}, accounts, routes)


def registered_sequence_limits(
    log: LogClient,
    registrations: list[controller_pb2.Controller.Endpoint],
    models: Mapping[str, str],
    audited: Mapping[str, int],
    verified: dict[str, int],
) -> dict[str, int]:
    """Associate direct vLLM probes and telemetry with the same live engine limit."""
    aliases = {
        JobName.from_string(ep.task_id).parent: models[ep.name]
        for ep in registrations
        if ep.task_id and ep.name in models
    }
    model_addresses: dict[str, set[str]] = defaultdict(set)
    for ep in registrations:
        if ep.name in models and ep.address:
            model_addresses[ep.address].add(models[ep.name])
    tasks = {}
    for ep in registrations:
        if not ep.task_id:
            continue
        task = JobName.from_string(ep.task_id)
        candidates = model_addresses.get(ep.address, set())
        model = next(iter(candidates)) if len(candidates) == 1 else models.get(ep.name)
        if model is None and ep.name.endswith("-auxiliary"):
            model = next((label for parent, label in aliases.items() if parent and parent.is_ancestor_of(task)), None)
        if model is not None:
            tasks[ep.task_id] = (task, model, ep.endpoint_id)
    pending = {
        name
        for name, (task, _, identity) in tasks.items()
        if identity not in verified and str(task.parent) not in audited
    }
    versions = observed_vllm_versions(log, pending)
    limits = dict(audited)
    for name, (task, model, identity) in tasks.items():
        job = str(task.parent)
        limit = (
            audited.get(job) or verified.get(identity) or VERIFIED_SEQUENCE_LIMITS.get((model, versions.get(name, "")))
        )
        if limit is not None:
            verified[identity] = limit
            limits[name] = limits[job] = limit
    return limits


def read_route_load(
    log: LogClient,
    route: Route,
    now: int,
    registrations: list[controller_pb2.Controller.Endpoint],
    sequence_limits: Mapping[str, int] | None = None,
) -> AliasLoad | None:
    aliases: dict[JobName, set[str]] = defaultdict(set)
    worker_endpoints: list[tuple[JobName, str]] = []
    address_limits: dict[str, int] = {}
    for instance in registrations:
        if not instance.task_id or not instance.address:
            continue
        task = JobName.from_string(instance.task_id)
        if task.parent is not None and sequence_limits and (limit := sequence_limits.get(str(task.parent))):
            address_limits[instance.address] = limit
        if instance.name == route.endpoint:
            # An autoscaler can own sibling serving jobs for different teachers.
            if (service := task.parent) is not None:
                aliases[service].add(instance.address)
        elif instance.name.endswith("-auxiliary"):
            worker_endpoints.append((task, instance.address))
    if not aliases:
        return None

    auxiliaries = {
        service: {address for task, address in worker_endpoints if service.is_ancestor_of(task)} for service in aliases
    }
    roots = {str(service) for service in aliases}
    telemetry = TelemetrySnapshot(log, route.cluster, (), now * 1000, sequence_limits)
    series = (
        telemetry.load_for_roots(roots, regional=True, per_engine=True)
        if route.adaptive_admission
        else telemetry.load_for_roots(roots, regional=True)
    )
    # A complete set of broker roots can still omit workers behind those brokers.
    registered_workers = sum(len(auxiliaries[root] or addresses) for root, addresses in aliases.items())
    if (
        series is not None
        and series.observed_roots == len(roots)
        and series.workers >= registered_workers
        and (not route.adaptive_admission or series.sequence_capacity is not None or not address_limits)
    ):
        return series

    loads = []
    for root, addresses in aliases.items():
        options = {"per_engine": True, "sequence_limits": address_limits} if route.adaptive_admission else {}
        load = probe_vllm(sorted(auxiliaries[root]), **options) if auxiliaries[root] else None
        load = load or probe_vllm(sorted(addresses), **options)
        if load is not None:
            loads.append(load)
    if not loads:
        return series

    unqueued = [load.unqueued for load in loads if load.unqueued is not None]
    direct = AliasLoad(
        workers=sum(load.workers for load in loads),
        running=sum(load.running for load in loads),
        waiting=sum(load.waiting for load in loads),
        kv_cache_usage=max(load.kv_cache_usage for load in loads),
        broker_queue=0.0,
        queue_time_share=0.0,
        generated_tokens=0.0,
        observed_roots=len(loads),
        sequence_capacity=(
            sum(load.sequence_capacity or 0 for load in loads)
            if all(load.sequence_capacity is not None for load in loads)
            else None
        ),
        unqueued=(
            UnqueuedLoad(sum(group.workers for group in unqueued), sum(group.running for group in unqueued))
            if len(unqueued) == len(loads)
            else None
        ),
    )
    if series is None:
        return direct
    preferred = max((direct, series), key=lambda load: (load.observed_roots, load.workers))
    # Carry forward pressure and use worker details only from a sample that observed it.
    waiting = max(direct.waiting, series.waiting)
    return replace(
        preferred,
        waiting=waiting,
        unqueued=preferred.unqueued if preferred.waiting == waiting else None,
        kv_cache_usage=max(direct.kv_cache_usage, series.kv_cache_usage),
        broker_queue=series.broker_queue,
        average_waiting=series.average_waiting if series.workers == preferred.workers else None,
        average_broker_queue=series.average_broker_queue,
        average_kv_cache_usage=series.average_kv_cache_usage if series.workers == preferred.workers else None,
        sequence_capacity=preferred.sequence_capacity
        or (
            series.sequence_capacity
            if series.observed_roots == preferred.observed_roots == len(roots) and series.workers == preferred.workers
            else None
        ),
    )


def owned_jobs(jobs: list[JobStatus], route: Route, parent: JobName) -> list[tuple[JobStatus, Account]]:
    """Recognize only this controller's direct claimant children for the route."""
    pattern = re.compile(re.escape(f"{parent}/{route.prefix}") + rf"({ACCOUNT_PATTERN})-[0-9a-f]{{12}}")
    result = []
    for job in jobs:
        match = pattern.fullmatch(str(job.job_id))
        if match:
            result.append((job, Account(match[1])))
    return sorted(result, key=lambda pair: pair[0].submitted_at.epoch_ms() if pair[0].submitted_at else 0)


def active_streams(
    client: IrisClient, routes: tuple[Route, ...], parent: JobName
) -> dict[Route, list[tuple[JobStatus, Account]]]:
    jobs = [job for state in ACTIVE_STATES for job in client.list_jobs(prefix=f"{parent}/", state=state)]
    return {route: owned_jobs(jobs, route, parent) for route in routes}


def claimant_reservations(
    regional_streams: list[dict[Route, list[tuple[JobStatus, Account]]]],
    previous: Mapping[Account, Mapping[str, int]],
) -> dict[Account, dict[str, int]]:
    """Carry over live claimants' launch allowances when the route concurrency changes."""
    reservations: dict[Account, dict[str, int]] = defaultdict(dict)
    for streams in regional_streams:
        for route, active in streams.items():
            for job, account in active:
                claimant = sandbox_claimant_id(str(job.job_id))
                reservations[account][claimant] = previous.get(account, {}).get(claimant, route.concurrency)
    return reservations


def claimant_demand(
    regional_streams: list[dict[Route, list[tuple[JobStatus, Account]]]],
    widths: Mapping[Account, Mapping[str, int]],
    out_root: str,
) -> dict[Account, dict[str, int]]:
    """Keep only the width that a claimant can use on its current shard."""
    demands = {account: dict(slots) for account, slots in widths.items()}
    active_jobs = [
        (str(job.job_id), account) for streams in regional_streams for jobs in streams.values() for job, account in jobs
    ]
    if not active_jobs:
        return demands

    def observe(item: tuple[str, Account]) -> tuple[Account, str, int | None]:
        root, account = item
        claimant = sandbox_claimant_id(root)
        fs, key = url_to_fs(str(sandbox_demand_path(out_root, root)))
        try:
            pending = int(fs.cat_file(key))
        except FileNotFoundError:
            pending = None
        return account, claimant, pending

    with ThreadPoolExecutor(max_workers=16) as readers:
        for account, claimant, pending in readers.map(observe, active_jobs):
            if pending is not None and 0 <= pending <= demands[account][claimant]:
                demands[account][claimant] = pending
    return demands


def check_admission(lease: DistributedLease | None) -> None:
    """Check the holder without racing the background heartbeat's conditional writes."""
    if lease is not None and create_lock(lease.lock_path).active_holder_id() != lease.worker_id:
        raise LeaseLostError(f"Lost regional admission lease at {lease.lock_path}")


def fence_streams(
    directory: StoragePath,
    out_root: str,
    route: Route,
    roots: tuple[str, ...],
    reason: str,
    *,
    dry_run: bool,
    lease: DistributedLease | None = None,
) -> None:
    """Drain these owned streams after their current shards."""
    for root in roots:
        if not dry_run:
            check_admission(lease)
            marker = stop_marker(out_root, root)
            marker.parent.mkdirs()
            marker.write_text(reason + "\n")
        record(
            directory,
            "actions",
            {"action": "fence", "root": root, "route": route.name, "reason": reason},
            dry_run=dry_run,
        )


def start_stream(
    client: IrisClient,
    name: str,
    route: Route,
    account: Account,
    common: dict,
    sources: tuple[str, ...],
    handoff: str | None,
    *,
    shard_count: int | None = 1,
) -> str:
    continuous = route.trial_scheduling == TrialScheduling.CONTINUOUS and shard_count is None
    command = queue_entrypoint(
        {
            **common,
            "name": name,
            "region": route.cluster,
            "endpoint": route.endpoint,
            "concurrency": route.concurrency,
            "sandbox_org": account,
            "only_sources": sources,
            "pi_bundle": route.pi_bundle,
            "opencode_bundle": route.opencode_bundle,
            "prioritize_sources": True,
            "route_stop_marker": handoff,
            "max_shards": shard_count,
            "shards_in_flight": 1 if continuous else shard_count,
            "trial_scheduling": TrialScheduling.CONTINUOUS if continuous else TrialScheduling.BATCHED,
            "report_sandbox_demand": True,
        },
    )
    priority_band = job_pb2.PRIORITY_BAND_BATCH if route.cluster in BATCH_CLUSTERS else job_pb2.PRIORITY_BAND_INTERACTIVE
    child = client.submit(
        Entrypoint.from_command(*command),
        name,
        ResourceSpec(cpu=8, memory="32GB", disk="100GB"),
        priority_band=priority_band,
        egress_allow=(f"{TOGETHER_JUDGE_HOST}:443",),
        description=f"#155 queue claimant for {route.endpoint} in {route.cluster}",
    )
    return str(child.job_id)


def record(directory: StoragePath, kind: str, data: dict, *, dry_run: bool) -> None:
    payload = {"time": datetime.now(UTC).isoformat(), **data}
    if not dry_run:
        path = directory / kind / f"{payload['time']}-{uuid4().hex}.json"
        path.parent.mkdirs()
        path.write_text(json.dumps(payload, sort_keys=True) + "\n")
        if kind == "actions":
            fields = {key: value for key, value in payload.items() if isinstance(value, str | int | float | bool)}
            telemetry.event("seed155_feeder_action", EventBody({**fields, "receipt_uri": str(path)}))
        payload["receipt_uri"] = str(path)
    print(json.dumps({"kind": kind, "dry_run": dry_run, **payload}, sort_keys=True), flush=True)


def claim_controller(
    client: IrisClient,
    regional: StoragePath,
    parent: JobName,
    predecessor: str | None,
    admission: DistributedLease,
    directory: StoragePath,
    config: dict,
) -> ControllerOwnership | None:
    """Elect a regional admission owner under the existing shared admission lease."""
    path = regional / CONTROLLER_OWNER_FILE
    snapshot = read_shared_snapshot(path)
    if snapshot is None:
        proposed = next_controller_owner(None, str(parent), predecessor, set())
        legacy = create_lock(str(regional / CONTROLLER_LOCK_FILE))
        if not legacy.try_acquire():
            return None
        try:
            check_admission(admission)
            path.write_text(json.dumps(asdict(proposed)) + "\n")
        finally:
            legacy.release()
        return proposed

    current = ControllerOwnership(snapshot["active"], tuple(snapshot["retiring"]))
    running = {root for root in (current.active, *current.retiring) if root_running(client, root)}
    proposed = next_controller_owner(current, str(parent), predecessor, running)
    if proposed.active != current.active and current.active in running:
        request_claimant_drain(client, config, JobName.from_string(current.active), directory, lease=admission)
    if proposed != current:
        check_admission(admission)
        path.write_text(json.dumps(asdict(proposed)) + "\n")
    if proposed.active != current.active:
        record(
            directory,
            "actions",
            {"action": "controller_handoff", "root": proposed.active, "previous_root": current.active},
            dry_run=False,
        )
    return proposed


def request_claimant_drain(
    client: IrisClient,
    config: dict,
    parent: JobName,
    directory: StoragePath,
    *,
    lease: DistributedLease | None = None,
) -> bool:
    """Stop new claims by this controller's children and report whether any are still running."""
    feeder = config["feeder"]
    routes = tuple(Route(**entry) for entry in feeder["routes"])
    out_root = feeder["out_root"]
    streams = active_streams(client, routes, parent)
    for route, jobs in streams.items():
        roots = tuple(str(job.job_id) for job, _ in jobs if not stop_marker(out_root, str(job.job_id)).exists())
        fence_streams(directory, out_root, route, roots, "controller_handoff", dry_run=False, lease=lease)
    return any(streams.values())


def drain_controller(client: IrisClient, config: dict, parent: JobName, directory: StoragePath) -> None:
    """Keep a retired parent alive while its own claimants finish their current shards."""
    while request_claimant_drain(client, config, parent, directory):
        time.sleep(CONTROLLER_LOCK_RETRY)


def wait_for_pass_or_handoff(regional: StoragePath, parent: JobName, delay: float) -> None:
    """Wake a retiring controller promptly so it can drain its own children."""
    deadline = time.monotonic() + delay
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(remaining, CONTROLLER_LOCK_RETRY))
        owner = read_shared_snapshot(regional / CONTROLLER_OWNER_FILE)
        if owner is not None and str(parent) in owner["retiring"]:
            return


def teacher_sources(sources: list[str], teachers: set[str]) -> dict[str, frozenset[str]]:
    """Resolve common or teacher-qualified source selections for these queues."""
    common: set[str] = set()
    qualified: dict[str, set[str]] = {}
    for value in sources:
        teacher, separator, source = value.partition("=")
        if not separator:
            common.add(value)
            continue
        if teacher not in teachers or not source:
            raise ValueError(f"Invalid teacher-qualified source {value!r}")
        qualified.setdefault(teacher, set()).add(source)
    return {teacher: frozenset(qualified.get(teacher, common)) for teacher in teachers}


def retired_owner_is_terminal(
    client: IrisClient,
    owner: str,
    manifest: str,
    teacher: str,
    stream: int,
    region: str | None,
    receipt: dict,
    *,
    observer_cluster: str,
) -> bool:
    """Accept a matching regional terminal receipt when the owner is outside the local controller."""
    if receipt["owner"] != owner or receipt["manifest"] != manifest:
        raise ValueError("Legacy handoff receipt does not match its owner and manifest")
    if not receipt["task_terminal"]:
        return False
    try:
        return is_job_finished(client.job_state(JobName.from_string(owner)))
    except ConnectError as error:
        if error.code is not Code.NOT_FOUND:
            raise
        return (
            region in CLUSTER_REGIONS
            and region != observer_cluster
            and receipt.get("region") == region
            and receipt.get("teacher") == teacher
            and int(receipt.get("stream", -1)) == stream
            and bool(receipt.get("pack_receipt"))
        )


def hublot_reserved_keys(config: dict, route: Route, queue: TeacherQueue, client: IrisClient) -> set[str] | None:
    """Read standing ownership before deriving fresh stock from the index."""
    settings = config["feeder"]["canonical_refill"]
    unavailable = set()
    inventory = read_shared_snapshot(StoragePath(settings["active_slots"]))
    if inventory is None:
        logger.warning("No current legacy ownership inventory for canonical refill of %s", queue.teacher)
        return None
    if isinstance(inventory, dict) and "roots" in inventory:
        slots = [
            (row["manifest"], row["teacher"], int(row["stream"]), row["root"], row["region"])
            for row in inventory["roots"]
        ]
    else:
        slots = [(*slot, None) for slot in read_active_slots(settings["active_slots"], None, only_live_roots=False)]
    for slot, teacher, stream, owner, region in slots:
        if teacher not in (route.teacher, queue.teacher):
            continue
        protected_shards = None
        retirement_path = settings.get("retirement_receipts", {}).get(owner)
        if owner and retirement_path:
            retirement = json.loads(StoragePath(retirement_path).read_text())
            if retired_owner_is_terminal(
                client, owner, slot, teacher, stream, region, retirement, observer_cluster=route.cluster
            ):
                protected_shards = retirement["protected_shards"]
                unavailable.update(retirement.get("packed_task_keys", ()))
        unavailable.update(
            read_reserved_task_keys(slot, queue.teacher, stream, region=region, shard_ids=protected_shards)
        )

    # Every existing plan is a reservation, including standalone releases in other regions.
    queue_roots = {queue.root}
    teacher_config = config["feeder"]["queues"][route.teacher]
    receipts = [row["receipt"] for row in teacher_config["backlog"] if "receipt" in row]
    receipts.extend(
        row["queue_receipt"]
        for row in config["feeder"]["routes"]
        if row["teacher"] == route.teacher and row.get("queue_receipt")
    )
    queue_roots.update(json.loads(StoragePath(receipt).read_text())["queue"] for receipt in receipts)
    for root in queue_roots - {queue.root}:
        queue_plan = TeacherQueue(root, queue.teacher)
        unavailable.update(key for entry in queue_plan.entries() for key in entry.row.get("task_keys", ()))

    if excluded := settings.get("excluded_key_parquets", ()):
        for uri in excluded:
            with StoragePath(uri).open("rb") as handle:
                unavailable.update(pq.read_table(handle, columns=["POOL_TASK_KEY"]).column(0).to_pylist())
    return unavailable


def hublot_pending_work(
    url: str, teacher: str, version: int, rows: list[dict], available_keys: set[str]
) -> tuple[dict, set[str]] | None:
    """Read work and its key coverage from one completed Hublot refresh."""
    indexed: set[str] = set()
    try:
        with httpx.Client(timeout=30) as client:
            response = client.get(
                f"{url}/api/claimable-agentic-shards",
                params={"teacher": teacher, "manifest_version": version},
            )
            response.raise_for_status()
            work = response.json()
            ready = {shard["shard_id"] for shard in work["shards"]}
            candidates = sorted(
                {key for row in rows if row["shard_id"] in ready for key in row["task_keys"]} & available_keys
            )
            for start in range(0, len(candidates), HUBLOT_REFILL_BATCH_KEYS):
                response = client.post(
                    f"{url}/api/task-coverage",
                    json={"teacher": teacher, "keys": candidates[start : start + HUBLOT_REFILL_BATCH_KEYS]},
                )
                response.raise_for_status()
                coverage = response.json()
                if coverage["refreshed_at"] != work["refreshed_at"]:
                    logger.info("Hublot refreshed during %s stock reconciliation", teacher)
                    return None
                indexed.update(coverage["indexed_keys"])
    except httpx.HTTPError as error:
        logger.warning("Could not read the canonical Hublot work list for %s: %s", teacher, error)
        return None

    return work, indexed


def publish_hublot_stock(
    config: dict,
    route: Route,
    queue: TeacherQueue,
    selection: frozenset[str],
    directory: StoragePath,
    *,
    dry_run: bool,
    lease: DistributedLease | None,
) -> tuple[str, ...]:
    """Reconcile v96 rows against Hublot and current queue and legacy ownership."""
    settings = config["feeder"]["canonical_refill"]
    target = config["feeder"].get("canonical_tasks_per_shard", {}).get(route.teacher, TARGET_TASKS_PER_SHARD)
    manifest = settings["manifest"]
    version = settings["manifest_version"]
    context = iris_ctx()
    endpoints = context.resolver.resolve(HUBLOT_ROUTE).endpoints
    canonical = next((ep for ep in endpoints if ep.metadata.get("job_id", "").startswith(HUBLOT_CANONICAL_PREFIX)), None)
    if canonical is None:
        logger.warning("Canonical Hublot has no registered endpoint for %s", queue.teacher)
        return ()
    url = canonical.url.rstrip("/")
    preferred_sources, held_sources = read_matrix_source_priority(config["feeder"]["out_root"])
    holds = set(settings["held_sources"]) | {CUA_DESKTOP_SOURCE, FACET_SOURCE, POSTGRES_HOLD_SOURCE} | held_sources
    holds.update(settings["teacher_holds"].get(route.teacher, ()))
    unavailable = hublot_reserved_keys(config, route, queue, context.client)
    if unavailable is None:
        return ()
    with StoragePath(settings["assignments"]).open("rb") as handle:
        assigned = set(
            pq.read_table(handle, columns=["pool_task_key"], filters=[("teacher", "=", queue.teacher)])
            .column(0)
            .to_pylist()
        )
    rows = [
        row
        for row in read_pool(manifest, queue.teacher)
        if not should_skip(row) and row["source"] not in holds and (not selection or row["source"] in selection)
    ]
    pending = hublot_pending_work(url, queue.teacher, version, rows, assigned - unavailable)
    if pending is None:
        return ()
    work, indexed = pending
    canonical_work = sorted(work["shards"], key=lambda shard: shard["source"] not in preferred_sources)

    existing = queue.entries()
    blocked = unavailable | indexed
    canonical_rows = {row["shard_id"]: row for row in rows}
    key_order = {
        (row["source"], row["pool_revision"], key): order
        for order, shard in enumerate(canonical_work)
        if (row := canonical_rows.get(shard["shard_id"])) is not None and row["source"] == shard["source"]
        for key in row["task_keys"]
        if key in assigned and key not in blocked
    }
    unavailable_shards = queue.terminal_shard_ids() | set(queue.live_claims())
    allowed = []
    for entry in existing:
        row = entry.row
        keys = [(row["source"], row.get("pool_revision"), key) for key in row.get("task_keys", ())]
        if keys and entry.shard_id not in unavailable_shards and all(key in key_order for key in keys):
            allowed.append((min(key_order[key] for key in keys), entry.shard_id, row["source"]))
    allowed.sort()
    shard_sizes = {entry.shard_id: len(entry.row["task_keys"]) for entry in existing}
    chosen = []
    task_count = 0
    for candidate in allowed:
        size = shard_sizes[candidate[1]]
        if chosen and task_count + size > HUBLOT_REFILL_BATCH_KEYS:
            break
        chosen.append(candidate)
        task_count += size
    if not dry_run:
        check_admission(lease)
        stock = StoragePath(config["log_root"]) / "feeder" / HUBLOT_STOCK_DIR / queue.teacher
        snapshot = {
            "queue": queue.root,
            "teacher": queue.teacher,
            "digest": queue.plan.digest,
            "shards": [shard for _, shard, _ in chosen],
            "partial_shards": [shard for order, shard, _ in chosen if canonical_work[order]["state"] == "partial"],
            "sources": list(dict.fromkeys(source for _, _, source in chosen)),
        }
        payload = json.dumps(snapshot, sort_keys=True)
        path = stock / f"{hashlib.sha256(payload.encode()).hexdigest()}.json"
        latest = stock / "latest.json"
        pointer = {"snapshot": str(path)}
        if read_shared_snapshot(latest) != pointer:
            path.parent.mkdirs()
            path.write_text(payload)
            latest.write_text(json.dumps(pointer))
            record(
                directory,
                "actions",
                {"action": "select_canonical_shards", "teacher": route.teacher, **snapshot, "path": str(path)},
                dry_run=False,
            )

    planned = {key for entry in existing for key in entry.row.get("task_keys", ())}
    remaining = hublot_remainder_rows(
        rows,
        canonical_work,
        assigned_keys=assigned,
        unavailable_keys=blocked | planned,
        held_sources=holds,
        target=target,
    )
    if not remaining:
        return ()
    # Queue a bounded slab. The next pass can reconsider the remaining canonical rows.
    remaining = remaining[: HUBLOT_REFILL_BATCH_KEYS // target]
    release_id = hashlib.sha256("\n".join(row["shard_id"] for row in remaining).encode()).hexdigest()[:12]
    release = f"{HUBLOT_RELEASE_PREFIX}{version}-{release_id}"
    sources = tuple(dict.fromkeys(row["source"] for row in remaining))
    action = {
        "action": "publish",
        "teacher": route.teacher,
        "release": release,
        "manifest": manifest,
        "hublot_refreshed_at": work["refreshed_at"],
        "sources": sources,
        "tasks": sum(len(row["task_keys"]) for row in remaining),
        "tasks_per_shard": target,
    }
    if not dry_run:
        check_admission(lease)
        action["receipt"] = asdict(queue.append(remaining, release=release, source=manifest))
    record(directory, "actions", action, dry_run=dry_run)
    return sources


def read_hublot_shard_snapshot(config: dict, queue: TeacherQueue) -> tuple[str | None, dict]:
    """Load the latest canonical selection that belongs to this queue plan."""
    stock = StoragePath(config["log_root"]) / "feeder" / HUBLOT_STOCK_DIR / queue.teacher
    pointer = read_shared_snapshot(stock / "latest.json")
    if pointer is None:
        return None, {}
    path = pointer["snapshot"]
    snapshot = json.loads(StoragePath(path).read_text())
    if (
        snapshot["queue"] != queue.root
        or snapshot["teacher"] != queue.teacher
        or snapshot["digest"] != queue.plan.digest
    ):
        raise ValueError("Hublot snapshot and controller queue differ")
    return path, snapshot


def publish_approved_manifest(
    queue: TeacherQueue,
    manifest: ApprovedManifest,
    directory: StoragePath,
    lease: DistributedLease | None,
    *,
    dry_run: bool,
) -> None:
    """Append a signed-off legacy manifest with the current admission lease."""
    action = {"action": "publish", "teacher": queue.teacher, **asdict(manifest)}
    if not dry_run:
        rows, _ = select_rows(
            [
                row
                for row in read_pool(manifest.manifest, queue.teacher)
                if row["source"] == manifest.source and not should_skip(row)
            ],
            finished=set(),
            started=set(),
            reserved=set(),
        )
        check_admission(lease)
        action["receipt"] = asdict(queue.append(rows, release=manifest.release, source=manifest.manifest))
    record(directory, "actions", action, dry_run=dry_run)


def reconcile_queues(
    config: dict,
    routes: tuple[Route, ...],
    handed_off: set[Route],
    rates: dict[str, float],
    directory: StoragePath,
    *,
    dry_run: bool,
    source_selection: dict[str, frozenset[str]],
    lease: DistributedLease | None,
    claim_executor: Executor | None = None,
    held_sources: frozenset[str] = frozenset(),
    queue_readers: dict[tuple[str, str], TeacherQueue] | None = None,
    ready_by_queue: dict[str, list[QueueEntry]] | None = None,
    stock_publications: list[Callable[[DistributedLease | None], object]] | None = None,
) -> dict[str, QueueRunway]:
    """Read approved queue runway and publish a pending manifest when work runs low."""
    feeder = config["feeder"]
    shared_receipt = feeder["coverage_receipt"]
    shared_coverage = (
        json.loads(StoragePath(shared_receipt).read_text()) if any(not r.queue_receipt for r in routes) else {}
    )
    queue_routes: dict[str, list[Route]] = {}
    for route in routes:
        queue_routes.setdefault(route.queue_key, []).append(route)
    queue_reports: dict[str, QueueRunway] = {}
    completion_snapshots: dict[str, set[str]] = {}
    if queue_readers is None:
        queue_readers = {}
    preferred, _ = read_matrix_source_priority(feeder["out_root"]) if ready_by_queue is not None else ((), ())
    for queue_key, assignments in queue_routes.items():
        route = assignments[0]
        teacher = route.teacher
        entry = feeder["queues"][teacher]
        canonical_base = (
            teacher in (feeder.get("canonical_refill") or {}).get("teachers", ()) and not route.queue_receipt
        )
        release_prefix = HUBLOT_RELEASE_PREFIX if canonical_base else None
        coverage_receipt = route.queue_receipt or shared_receipt
        coverage = json.loads(StoragePath(coverage_receipt).read_text()) if route.queue_receipt else shared_coverage
        queue_root = coverage["queue"] if route.queue_receipt else config["queue_root"]
        identity = (queue_root, entry["queue"])
        current = TeacherQueue(*identity)
        if not current.has_plan():
            queue_readers.pop(identity, None)
            logger.warning("Teacher %s has no published queue", teacher)
            continue
        queue = queue_readers.get(identity)
        if queue is None or queue.plan != current.plan:
            queue = queue_readers[identity] = current
        covered = covered_queue_shards(queue, coverage, route.cluster)
        snapshot_path = None
        snapshot = {}
        canonical_shards: set[str] = set()
        if canonical_base:
            snapshot_path, snapshot = read_hublot_shard_snapshot(config, queue)
            canonical_shards.update(snapshot.get("shards", ()))
            sources = tuple(
                dict.fromkeys(
                    (
                        *snapshot.get("sources", ()),
                        *(
                            str(item.row["source"])
                            for item in queue.entries()
                            if (item.plan_release or "").startswith(HUBLOT_RELEASE_PREFIX)
                        ),
                    )
                )
            )
            backlog = ()
            published = {}
        elif route.queue_receipt:
            sources = (coverage["source"],)
            backlog = ()
            published = {}
        else:
            backlog = tuple(ApprovedManifest(**item) for item in entry["backlog"] if "manifest" in item)
            published = {plan.release: plan.source for plan in queue.appended_plans()}
            sources = (
                *(pool["source"] for pool in entry["backlog"] if "release" not in pool),
                *(item.source for item in backlog if published.get(item.release) == item.manifest),
            )

        if selected := source_selection[teacher]:
            sources = tuple(source for source in sources if source in selected)
            backlog = tuple(item for item in backlog if item.source in selected)

        pins = (
            {}
            if canonical_base
            else {source: SourcePin(source, **pin) for source, pin in entry.get("source_pins", {}).items()}
        )
        accepted = set(sources)

        def capture_ready(entries: list[QueueEntry], *, current_snapshot: dict, key=queue_key) -> None:
            if ready_by_queue is not None:
                partial_shards = set(current_snapshot.get("partial_shards", ()))
                order = canonical_claim_order(list(current_snapshot.get("shards", ())), partial_shards)
                ready_by_queue[key] = sorted(
                    entries,
                    key=lambda ready: (
                        ready.row["source"] not in preferred,
                        order.get(
                            ready.shard_id,
                            len(order) if ready.row.get("hublot_state") == "partial" else 2 * len(order) + 1,
                        ),
                    ),
                )

        def eligible(
            row: QueueEntry,
            valid_sources=accepted,
            fully_covered=covered,
            source_pins=pins,
            prefix=release_prefix,
            allowed_shards=canonical_shards,
            region=route.cluster,
        ) -> bool:
            source = str(row.row.get("source") or "")
            pin = source_pins.get(source)
            return (
                row.shard_id not in fully_covered
                and source in valid_sources
                and (prefix is None or row.shard_id in allowed_shards or (row.plan_release or "").startswith(prefix))
                and (pin is None or pin.matches(row))
                and not should_skip(row.row, region=region, held_sources=held_sources)
            )

        queue_report = queue.report(
            eligible=eligible,
            completion_snapshots=completion_snapshots,
            claim_executor=claim_executor,
            on_ready=partial(capture_ready, current_snapshot=snapshot) if ready_by_queue is not None else None,
        )
        rate = rates.get(queue.teacher)
        total_unclaimed = queue_report.unclaimed_tasks + sum(
            report.unclaimed_tasks for report in queue_reports.values() if report.queue == queue.teacher
        )
        can_publish = any(candidate not in handed_off for candidate in assignments)
        if (
            canonical_base
            and route.cluster == RNO_CLUSTER
            and can_publish
            and total_unclaimed < max(1, (rate or 0) * HUBLOT_REFILL_HOURS)
        ):
            publish_stock = partial(
                publish_hublot_stock, config, route, queue, source_selection[teacher], directory, dry_run=dry_run
            )
            if stock_publications is not None:
                stock_publications.append(lambda current_lease, publish=publish_stock: publish(lease=current_lease))
            else:
                next_sources = publish_stock(lease=lease)
                if not dry_run:
                    snapshot_path, snapshot = read_hublot_shard_snapshot(config, queue)
                    canonical_shards.clear()
                    canonical_shards.update(snapshot.get("shards", ()))
                    sources = tuple(dict.fromkeys((*snapshot.get("sources", ()), *sources, *next_sources)))
                    accepted.update(sources)
                    queue_report = queue.report(
                        eligible=eligible,
                        completion_snapshots=completion_snapshots,
                        claim_executor=claim_executor,
                        on_ready=(
                            partial(capture_ready, current_snapshot=snapshot) if ready_by_queue is not None else None
                        ),
                    )
        refill = next_refill(backlog, set(published), total_unclaimed, rate)
        if refill is not None and can_publish and stock_publications is not None:
            stock_publications.append(partial(publish_approved_manifest, queue, refill, directory, dry_run=dry_run))
        elif refill is not None and can_publish:
            publish_approved_manifest(queue, refill, directory, lease, dry_run=dry_run)
            if not dry_run:
                accepted.add(refill.source)
                sources = tuple(dict.fromkeys((*sources, refill.source)))
                queue_report = queue.report(
                    eligible=eligible,
                    completion_snapshots=completion_snapshots,
                    claim_executor=claim_executor,
                    on_ready=partial(capture_ready, current_snapshot=snapshot) if ready_by_queue is not None else None,
                )
        hours = queue_report.unclaimed_tasks / rate if rate else None
        queue_reports[queue_key] = QueueRunway(
            queue.teacher,
            queue_root,
            coverage_receipt,
            sources,
            tuple(pin for source, pin in pins.items() if source in sources),
            queue_report.unclaimed,
            queue_report.claimed,
            queue_report.live_leases,
            queue_report.unclaimed_tasks,
            rate,
            0.0 if queue_report.unclaimed_tasks == 0 else hours,
            queue_report.unclaimed_archive_resumes,
            release_prefix,
            snapshot_path,
            queue_report.unclaimed_sources,
        )
    return queue_reports


def prefetch_task_prices(
    route_queues: Mapping[Route, str],
    loads: Mapping[Route, AliasLoad | None],
    ready: Mapping[str, list[QueueEntry]],
    accounts: tuple[Account, ...],
    saturation: Mapping[str, SaturationEstimate],
    prices: dict[tuple[str, str], SandboxBudget],
) -> None:
    """Warm the prices for the serving gaps before taking the shared admission lease."""
    needed: Counter[str] = Counter()
    for route, queue in route_queues.items():
        load = loads[route]
        if load is None or not load.workers or not ready.get(queue):
            continue
        if route.admission_kv_limit is not None and load.kv_cache_usage >= route.admission_kv_limit:
            continue
        if route.adaptive_admission:
            target = update_saturation(route, load, saturation.get(route.name))
            observed = replace(
                load,
                average_waiting=target.average_waiting,
                average_broker_queue=target.average_broker_queue,
                average_kv_cache_usage=target.average_kv_cache_usage,
            )
            starts = math.ceil(adaptive_start_gap(observed, target.running_per_worker) / route.concurrency)
        else:
            starts = route.max_starts_per_pass
        needed[queue] += starts * (route.priced_window_keys or route.concurrency * 3)

    entries = {}
    for queue, limit in needed.items():
        if not limit:
            continue
        for account in accounts:
            tasks = 0
            for entry in ready[queue]:
                allowed = SANDBOX_ACCOUNTS_BY_SOURCE.get(str(entry.row["source"]))
                if allowed and account not in allowed:
                    continue
                entries[queue, entry.shard_id] = entry
                keys = entry.row["task_keys"]
                assert isinstance(keys, list | tuple)
                tasks += len(keys)
                if tasks >= limit:
                    break
    cache_task_budgets([ShardRow.model_validate(entry.row) for entry in entries.values()], STANDARD_BUDGET, prices)


AcquireAdmission = Callable[[], AbstractContextManager[tuple[DistributedLease, ControllerOwnership, float]]]


def run_pass(
    client: IrisClient,
    log: LogClient,
    config: dict,
    routes: tuple[Route, ...],
    directory: StoragePath,
    rate_window: list[RateSample],
    saturation: dict[str, SaturationEstimate],
    *,
    dry_run: bool,
    cluster: str,
    parent: JobName,
    retiring: tuple[str, ...],
    shared: StoragePath,
    source_selection: dict[str, frozenset[str]],
    legacy_reserved: dict[Account, int],
    lease: DistributedLease | None,
    shard_limit: int | None = None,
    throughput_sample: RateSample | None = None,
    queue_readers: dict[tuple[str, str], TeacherQueue] | None = None,
    verified_engine_limits: dict[str, int] | None = None,
    queue_snapshot: QueueAdmissionSnapshot | None = None,
    hublot_sample_duration: float = 0.0,
    acquire_admission: AcquireAdmission | None = None,
    dispatch_lease: DistributedLease | None = None,
) -> list[str]:
    if acquire_admission is not None:
        assert dispatch_lease is not None
    pass_started = time.monotonic()
    now = int(time.time())
    rates = update_throughput(shared, rate_window, throughput_sample, dry_run=dry_run or acquire_admission is not None)
    feeder = config["feeder"]
    approved_legacy_rl_slots = (feeder.get("canonical_refill") or {}).get("legacy_rl_slots", 0)
    if type(approved_legacy_rl_slots) is not int or approved_legacy_rl_slots < 0:
        raise ValueError("The approved legacy RL reservation must be a nonnegative integer")
    legacy_reserved = Counter(legacy_reserved)
    legacy_reserved[Account.RL] = max(legacy_reserved[Account.RL], approved_legacy_rl_slots)
    accounts = tuple(Account(account) for account in feeder["sandbox_accounts"])
    rl_enabled = Account.RL in accounts
    size_starts = (shared / TASK_SIZE_ADMISSION_FILE).exists() and shard_limit is None
    ready_by_queue: dict[str, list[QueueEntry]] | None = {} if size_starts else None
    discard_root = directory / "offline-discards"
    accept_observed_egress = feeder.get("accept_observed_egress", False)
    discards = DiscardSummary({}, Counter(), {}) if accept_observed_egress else offline_discards(log, now, discard_root)
    out_root = feeder["out_root"]
    all_routes = tuple(Route(**entry) for entry in feeder["routes"])
    handoff_marker = shared / HANDOFF_188_FILE
    handed_off = {route for route in routes if route.handoff} if handoff_marker.exists() else set()
    candidates = {route: queue_candidates(config, route, source_selection[route.teacher]) for route in routes}
    reconciliation_routes = tuple(candidate for route in routes for candidate in candidates[route])
    reconciliation_sources = source_selection.copy()
    if cluster == RNO_CLUSTER and routes and shard_limit is None:
        configured = set((feeder.get("canonical_refill") or {}).get("teachers", ()))
        for route in all_routes:
            if route.teacher in configured and route.teacher not in reconciliation_sources and not route.handoff:
                reconciliation_sources[route.teacher] = frozenset()
                reconciliation_routes += (replace(route, cluster=RNO_CLUSTER, queue_receipt=None),)
    preferred_sources, held_sources = read_matrix_source_priority(out_root)
    eligible_config = json.dumps(
        [
            feeder["queues"],
            feeder.get("canonical_refill"),
            sorted(route.name for route in handed_off),
            sorted(preferred_sources),
            sorted(held_sources),
        ],
        sort_keys=True,
    )
    cache = queue_snapshot if size_starts and not dry_run else None
    fast_refill = cache is not None and cache.current(now, eligible_config)
    stock_publications: list[Callable[[DistributedLease | None], object]] | None = (
        [] if acquire_admission is not None else None
    )
    if fast_refill and cache is not None:
        queue_reports = cache.available()
        ready_by_queue = cache.ready
    else:
        with ThreadPoolExecutor(max_workers=8) as claim_executor:
            queue_reports = reconcile_queues(
                config,
                reconciliation_routes,
                {candidate for route in handed_off for candidate in candidates[route]}
                - {candidate for route in routes if route not in handed_off for candidate in candidates[route]},
                rates,
                directory,
                dry_run=dry_run,
                source_selection=reconciliation_sources,
                lease=lease,
                claim_executor=claim_executor,
                held_sources=held_sources,
                queue_readers=queue_readers,
                ready_by_queue=ready_by_queue,
                stock_publications=stock_publications,
            )
        if cache is not None and ready_by_queue is not None:
            cache.refreshed_at = int(time.time())
            cache.eligible_config = eligible_config
            cache.reports = queue_reports
            cache.ready = ready_by_queue
            cache.prices.clear()
    resume_queues = {key for key, runway in queue_reports.items() if runway.unclaimed_archive_resumes}
    route_queues: dict[Route, str] = {}
    for route, choices in candidates.items():
        unclaimed = [
            candidate.queue_key
            for candidate in choices
            if (runway := queue_reports.get(candidate.queue_key)) is not None and runway.unclaimed_tasks > 0
        ]
        fallback = unclaimed[0] if unclaimed else route.queue_key
        route_queues[route] = next((key for key in unclaimed if key in resume_queues), fallback)

    queue_duration = time.monotonic() - pass_started
    phase_started = time.monotonic()
    registrations = client.list_endpoints("/serve/") if routes else []
    endpoint_duration = time.monotonic() - phase_started
    phase_started = time.monotonic()
    sequence_limits = {}
    if any(route.adaptive_admission for route in routes):
        receipt = read_shared_snapshot(shared / ENGINE_SEQUENCE_LIMITS_FILE) or {}
        for job, evidence in receipt.get(cluster, {}).items():
            limit = evidence["max_num_seqs"]
            if type(limit) is not int or limit <= 0:
                raise ValueError("Verified vLLM sequence limits must be positive integers")
            sequence_limits[f"/{parent.user}/{job}"] = limit
        models = {
            route.endpoint: feeder["queues"][route.teacher]["queue"] for route in routes if route.adaptive_admission
        }
        sequence_limits = registered_sequence_limits(
            log,
            registrations,
            models,
            sequence_limits,
            verified_engine_limits if verified_engine_limits is not None else {},
        )
    with ThreadPoolExecutor(max_workers=8) as probes:
        loads = probes.map(
            lambda route: read_route_load(log, route, int(time.time()), registrations, sequence_limits), routes
        )
        route_loads = dict(zip(routes, loads, strict=True))
    load_duration = time.monotonic() - phase_started
    task_prices: dict[tuple[str, str], SandboxBudget] = cache.prices if cache is not None else {}
    price_prefetch_started = time.monotonic()
    if acquire_admission is not None and ready_by_queue is not None:
        prefetch_task_prices(route_queues, route_loads, ready_by_queue, accounts, saturation, task_prices)
    price_prefetch_duration = time.monotonic() - price_prefetch_started
    lock_started = time.monotonic()
    with acquire_admission() if acquire_admission is not None else nullcontext() as acquired:
        locked_at = time.monotonic()
        if acquired is not None:
            lease, ownership, locked_at = acquired
            retiring = ownership.retiring
            # Queue eligibility can change while regional controllers are planning.
            if (
                read_approved_fleet(config, shared) != config
                or read_matrix_source_priority(out_root) != (preferred_sources, held_sources)
                or (handoff_marker.exists() and any(route.handoff for route in routes)) != bool(handed_off)
                or (shard_limit is None and (shared / TASK_SIZE_ADMISSION_FILE).exists()) != size_starts
            ):
                raise AdmissionInputsChanged
            if throughput_sample is not None:
                update_throughput(shared, rate_window, throughput_sample, dry_run=False)

        r13_draining = rl_enabled and r13_drain_requested(client, shared, cluster, dry_run=dry_run)
        rl_closed = not rl_enabled or r13_draining or (shared / HANDOFF_RL_FILE).exists()
        eligible = tuple(account for account in accounts if account is not Account.RL or not rl_closed)
        jobs = active_streams(client, all_routes, parent)
        phase_started = time.monotonic()
        capacity = asyncio.run(daytona_capacity(accounts))
        inventory_duration = time.monotonic() - phase_started
        plan_started = time.monotonic()
        headroom = {account: limits.headroom for account, limits in capacity.items()}
        if rl_closed:
            headroom[Account.RL] = 0
        available = headroom.copy()
        now = int(time.time())
        reservation_path = shared / "reservations" / f"{cluster}.json"
        previous_reservation = read_shared_snapshot(reservation_path) or {}
        last_launch = dict(previous_reservation.get("last_launch", {}))
        regional_streams = [jobs, *(active_streams(client, all_routes, JobName.from_string(root)) for root in retiring)]
        if r13_draining:
            for streams in regional_streams:
                for route, active in streams.items():
                    roots = tuple(
                        str(job.job_id)
                        for job, account in active
                        if account is Account.RL and not stop_marker(out_root, str(job.job_id)).exists()
                    )
                    fence_streams(directory, out_root, route, roots, "r13_training", dry_run=dry_run, lease=lease)
        widths = claimant_reservations(
            regional_streams, previous_reservation.get("launch_widths", previous_reservation.get("claimants", {}))
        )
        demand = claimant_demand(regional_streams, widths, out_root)
        reserved = Counter({account: sum(slots.values()) for account, slots in demand.items()})
        claimants = {account: demand.get(account, {}) for account in accounts}
        price_tiers: dict[Account, dict[str, list[dict[str, float]]]] = {account: {} for account in accounts}
        local_costs: dict[Account, dict[str, SandboxBudget]] = {account: {} for account in accounts}
        scoped_shards: dict[Account, dict[str, list[tuple[str, str]]]] = {account: {} for account in accounts}
        for account, counts in claimants.items():
            previous_prices = previous_reservation.get("price_tiers", {}).get(account, {})
            previous_shards = previous_reservation.get("scoped_shards", {}).get(account, {})
            for claimant, count in counts.items():
                if tiers := previous_prices.get(claimant):
                    price_tiers[account][claimant] = tiers
                    local_costs[account][claimant] = SandboxBudget(**tiers[min(count, len(tiers) - 1)])
                    scoped_shards[account][claimant] = previous_shards.get(claimant, [])
        peers = CLUSTER_REGIONS.keys() if dry_run else CLUSTER_REGIONS.keys() - {cluster}
        all_claimants = {account: slots.copy() for account, slots in claimants.items()}
        all_costs = {account: costs.copy() for account, costs in local_costs.items()}
        total_reserved = reserved.copy()
        offered: set[tuple[str, str]] = {
            (root, shard) for rows in scoped_shards.values() for pairs in rows.values() for root, shard in pairs
        }
        for peer in peers:
            snapshot = read_shared_snapshot(reservation_path.parent / f"{peer}.json")
            if snapshot is None:
                continue
            fresh = now - snapshot["time"] < REGIONAL_RESERVATION_TTL
            for account in available:
                if not fresh and account is not Account.RL:
                    continue
                peer_claimants = snapshot.get("claimants", {}).get(account, {})
                if account is Account.RL:
                    # Keep actual RL commitments until the source region reconciles its live children.
                    total_reserved[account] += sum(peer_claimants.values())
                else:
                    total_reserved[account] += snapshot["slots"].get(account, 0)
                if account in all_claimants:
                    all_claimants[account].update(peer_claimants)
                    for claimant, pairs in snapshot.get("scoped_shards", {}).get(account, {}).items():
                        if claimant in peer_claimants:
                            offered.update((root, shard) for root, shard in pairs)
                    all_costs[account].update(
                        {
                            claimant: SandboxBudget(**cost)
                            for claimant, cost in snapshot.get("sized_demand", {}).get(account, {}).items()
                            if claimant in peer_claimants
                        }
                    )
        credited = {
            account: reservation_credit(all_claimants[account], limits.charged_sandboxes)
            for account, limits in capacity.items()
        }
        uncharged = {account: max(0, total_reserved[account] - credited.get(account, 0)) for account in accounts}
        for account in accounts:
            available[account] = max(0, headroom[account] - uncharged[account] - legacy_reserved[account])
        resource_budget: dict[Account, SandboxBudget] = {}
        if size_starts or any(all_costs.values()):
            for account, limits in capacity.items():
                untracked = max(0, total_reserved[account] - sum(all_claimants[account].values()))
                pending = pending_resource_demand(all_claimants[account], all_costs[account], limits)
                resource_budget[account] = (
                    resource_headroom(account, limits)
                    - pending
                    - STANDARD_BUDGET * (untracked + legacy_reserved[account])
                ).nonnegative()
                if rl_closed and account is Account.RL:
                    resource_budget[account] = SandboxBudget()
                available[account] = standard_slots(resource_budget[account])

        def save_reservation() -> None:
            if not dry_run:
                check_admission(lease)
                slots = dict(reserved)
                if not rl_enabled and cluster == RNO_CLUSTER:
                    slots[Account.RL] = ACCOUNT_LIMITS[Account.RL].regions[DAYTONA_TARGET].cpu
                reservation_path.write_text(
                    json.dumps(
                        {
                            "time": now,
                            "slots": slots,
                            "claimants": claimants,
                            "launch_widths": widths,
                            "price_tiers": price_tiers,
                            "scoped_shards": scoped_shards,
                            "sized_demand": {
                                account: {claimant: asdict(cost) for claimant, cost in costs.items()}
                                for account, costs in local_costs.items()
                            },
                            "last_launch": last_launch,
                        }
                    )
                )

        route_reports = []
        launched: list[str] = []
        pending_launches: list[tuple[dict, Callable[[], str]]] = []
        fallback_candidates: list[tuple[Route, QueueRunway, AliasLoad, SaturationEstimate, StreamDecision, dict]] = []
        extra_candidates: list[tuple[Route, QueueRunway, AliasLoad, SaturationEstimate, tuple[Account, ...], dict]] = []
        queue_starts: Counter[tuple[str, str]] = Counter()
        windows: dict[Route, dict[Account, SizedShardWindow]] = {}
        price_window_duration = 0.0

        def fit_windows(route: Route, queue_key: str, choices: tuple[Account, ...]) -> dict[Account, SizedShardWindow]:
            nonlocal price_window_duration
            if ready_by_queue is None or queue_key not in ready_by_queue:
                return {}
            started = time.monotonic()
            runway = queue_reports[queue_key]
            key_target = route.priced_window_keys or route.concurrency * 3
            shard_limit = route.priced_window_keys or 12
            result = {}
            for account in choices:
                selected = []
                tasks = 0
                for entry in ready_by_queue[queue_key]:
                    allowed_accounts = SANDBOX_ACCOUNTS_BY_SOURCE.get(str(entry.row["source"]))
                    if (runway.root, entry.shard_id) in offered or (
                        allowed_accounts and account not in allowed_accounts
                    ):
                        continue
                    selected.append(entry)
                    keys = entry.row["task_keys"]
                    assert isinstance(keys, list | tuple)
                    tasks += len(keys)
                    if tasks >= key_target or len(selected) >= shard_limit:
                        break
                if selected:
                    result[account] = price_window(selected, route.concurrency, STANDARD_BUDGET, task_prices)
            price_window_duration += time.monotonic() - started
            return result

        def route_budget(route: Route) -> dict[Account, int]:
            if not size_starts:
                return available
            return {
                account: plan.slots(
                    resource_budget[account],
                    (
                        min(route.concurrency, len(plan.by_concurrency) - 1)
                        if route.adaptive_admission
                        else route.concurrency
                    ),
                )
                for account, plan in windows.get(route, {}).items()
            }

        def launch(route: Route, runway: QueueRunway, decision: StreamDecision) -> None:
            account = decision.start
            assert account is not None
            concurrency = decision.concurrency or route.concurrency
            window = windows.get(route, {}).get(account)
            assert not size_starts or window is not None
            queue_id = runway.root, runway.queue
            remaining_shards = runway.unclaimed - queue_starts[queue_id]
            shard_count = 1
            if shard_limit is None and runway.release_prefix is not None:
                shard_count = max(1, min(concurrency, route.shards_per_claimant, remaining_shards))
            continuous = (
                route.trial_scheduling == TrialScheduling.CONTINUOUS
                and shard_limit is None
                and runway.root == config["queue_root"]
            )
            if resource_budget:
                price = window.budget(concurrency) if window is not None else STANDARD_BUDGET * concurrency
                assert price.fits(resource_budget[account])
                resource_budget[account] -= price
                available[account] = standard_slots(resource_budget[account])
            else:
                available[account] -= concurrency
            if window is not None:
                offered.update((runway.root, shard_id) for shard_id in window.shard_ids)
                if cache is not None:
                    cache.consume(offered)
            queue_starts[queue_id] += shard_count
            action: dict = {
                "action": "launch",
                "route": route.name,
                "endpoint": route.endpoint,
                "region": route.cluster,
                "sources": runway.sources,
                "source_pins": [asdict(pin) for pin in runway.source_pins],
                "account": account,
                "concurrency": concurrency,
                "pi_bundle": route.pi_bundle,
                "shard_limit": None if continuous else shard_count,
                "trial_scheduling": TrialScheduling.CONTINUOUS if continuous else TrialScheduling.BATCHED,
                "leased_before_submit": runway.all_leases,
                "unclaimed_tasks": runway.unclaimed_tasks,
                "reason": decision.reason,
            }
            if window is not None:
                action["sandbox_budget"] = asdict(window.budget(concurrency))
                action["priced_shards"] = len(window.shard_ids)
            if dry_run:
                record(directory, "launch-plans", action, dry_run=True)
                record(directory, "actions", action, dry_run=True)
            else:
                name = f"{route.prefix}{account}-{uuid4().hex[:12]}"
                reserved[account] += concurrency
                claimant = sandbox_claimant_id(str(parent.child(name)))
                claimants[account][claimant] = concurrency
                widths[account][claimant] = concurrency
                if window is not None:
                    price_tiers[account][claimant] = [asdict(cost) for cost in window.by_concurrency[: concurrency + 1]]
                    local_costs[account][claimant] = window.budget(concurrency)
                    scoped_shards[account][claimant] = [(runway.root, shard_id) for shard_id in window.shard_ids]
                submit = partial(
                    start_stream,
                    client,
                    name,
                    replace(route, concurrency=concurrency, fallback_min_concurrency=None),
                    account,
                    {
                        "queue_root": runway.root,
                        "teacher": runway.queue,
                        "out_root": out_root,
                        "coverage_receipt": runway.coverage_receipt,
                        "source_pins": [(pin.source, pin.pool_revision, pin.shard_prefix) for pin in runway.source_pins],
                        "release_prefix": runway.release_prefix,
                        "canonical_shards": runway.canonical_shards,
                        "admitted_shards": window.shard_ids if window is not None else (),
                        "discard_receipt_root": str(discard_root),
                        "accept_observed_egress": accept_observed_egress,
                    },
                    runway.sources,
                    str(handoff_marker) if route.handoff else None,
                    shard_count=None if continuous else shard_count,
                )
                pending_launches.append((action, submit))
                last_launch[route.name] = now

        unfenced_by_route = {
            route: [(job, org) for job, org in jobs[route] if not stop_marker(out_root, str(job.job_id)).exists()]
            for route in routes
        }
        for route in sorted(
            routes,
            key=lambda route: admission_priority(
                route,
                route_loads[route],
                queue_reports.get(route_queues[route]),
                len(unfenced_by_route[route]),
                last_launch.get(route.name, 0),
            ),
        ):
            queue_key = route_queues[route]
            queue_state = queue_reports.get(queue_key)
            load = route_loads[route]
            target = update_saturation(route, load, saturation.get(route.name))
            saturation[route.name] = target
            if route.adaptive_admission and load is not None:
                load = replace(
                    load,
                    average_waiting=target.average_waiting,
                    average_broker_queue=target.average_broker_queue,
                    average_kv_cache_usage=target.average_kv_cache_usage,
                )
            active = jobs[route]
            unfenced = unfenced_by_route[route]
            spiking = discards.backoff(route)
            eligible_accounts = discards.eligible_accounts(route, eligible)
            if queue_state and queue_state.unclaimed_sources:
                eligible_accounts = tuple(
                    account
                    for account in eligible_accounts
                    if any(
                        source not in SANDBOX_ACCOUNTS_BY_SOURCE or account in SANDBOX_ACCOUNTS_BY_SOURCE[source]
                        for source in queue_state.unclaimed_sources
                    )
                )
            closed_roots = tuple(str(job.job_id) for job, org in unfenced if rl_closed and org == Account.RL)
            healthy_unfenced = [(job, org) for job, org in unfenced if org not in spiking]
            starting = any(
                job.state is not JobState.RUNNING
                or job.started_at is None
                or (
                    now * 1000 - job.started_at.epoch_ms() < CLAIMANT_WARMUP * 1000
                    and (org not in capacity or sandbox_claimant_id(str(job.job_id)) not in capacity[org].charged)
                )
                for job, org in healthy_unfenced
            )
            unclaimed_tasks = 0
            if queue_state is not None and queue_starts[queue_state.root, queue_state.queue] < queue_state.unclaimed:
                unclaimed_tasks = queue_state.unclaimed_tasks
            roots = tuple(str(job.job_id) for job, _ in unfenced)

            route_decision = partial(
                decide_streams,
                route,
                load,
                roots,
                starting=starting,
                draining=len(active) > len(unfenced),
                unclaimed_tasks=unclaimed_tasks,
                handed_off=route in handed_off,
                measured_running_per_worker=target.running_per_worker,
                closed_account_roots=closed_roots,
                account_priority=eligible_accounts,
            )

            admission_budget = available
            if size_starts:
                preflight = route_decision(headroom=dict.fromkeys(eligible_accounts, route.concurrency))
                if preflight.start is not None:
                    windows[route] = fit_windows(route, queue_key, eligible_accounts)
                admission_budget = route_budget(route)
            decision = route_decision(headroom=admission_budget)
            unfenced_jobs = {str(job.job_id) for job, _ in unfenced}
            backing_off = next(
                (
                    str(job.job_id)
                    for job, org in reversed(active)
                    if org in spiking and str(job.job_id) in unfenced_jobs
                ),
                None,
            )
            if backing_off and not closed_roots and route not in handed_off and len(active) == len(unfenced):
                decision = (
                    replace(decision, fence=(backing_off,))
                    if decision.start is not None
                    else StreamDecision("daytona_discard_spike", fence=(backing_off,))
                )
            fence_streams(directory, out_root, route, decision.fence, decision.reason, dry_run=dry_run, lease=lease)
            if decision.start is not None and queue_state is not None:
                launch(route, queue_state, decision)
            reported_decision = decision
            if decision.reason == "daytona_reserve" and any(
                admission_budget.get(account, 0) >= route.concurrency for account in spiking
            ):
                reported_decision = StreamDecision("daytona_org_backoff")
            report = {
                "name": route.name,
                "teacher": route.teacher,
                "queue_report": queue_key,
                "cluster": route.cluster,
                "endpoint": route.endpoint,
                "streams": len(unfenced) - len(decision.fence) + int(decision.start is not None),
                "draining": len(active) - len(unfenced) + len(decision.fence),
                "decision": asdict(reported_decision),
                "daytona_discard_backoff": sorted(spiking),
                "load": asdict(load) if load else None,
                "target_running_per_worker": target.running_per_worker,
                "admission_gap": (
                    adaptive_start_gap(load, target.running_per_worker) if route.adaptive_admission and load else None
                ),
                "admitted_slots": (decision.concurrency or route.concurrency) if decision.start is not None else 0,
                "open_serving_slots": (
                    max(
                        0,
                        int(load.workers * target.running_per_worker - load.running),
                        int(spare_on_unqueued_workers(route, load)),
                    )
                    if load
                    else None
                ),
            }
            route_reports.append(report)
            if (
                shard_limit is None
                and (route.max_starts_per_pass > 1 or route.adaptive_admission)
                and decision.start is not None
                and not decision.fence
                and queue_state is not None
                and load is not None
            ):
                extra_candidates.append((route, queue_state, load, target, eligible_accounts, report))
            if (
                shard_limit is None
                and route.fallback_min_concurrency is not None
                and decision.reason == "daytona_reserve"
                and queue_state is not None
                and load is not None
            ):
                fallback_candidates.append((route, queue_state, load, target, decision, report))

        fallback_starts: set[Account] = set()
        for route, runway, load, target, standard_decision, report in fallback_candidates:
            if queue_starts[runway.root, runway.queue] >= runway.unclaimed:
                continue
            active_fallback_slots: Counter[Account] = Counter()
            for streams in regional_streams:
                for job, account in streams[route]:
                    claimant = sandbox_claimant_id(str(job.job_id))
                    width = widths.get(account, {}).get(claimant, route.concurrency)
                    if width >= route.concurrency or stop_marker(out_root, str(job.job_id)).exists():
                        continue
                    # A one-shard claimant's demand receipt shrinks as its final tasks finish.
                    if route.shards_per_claimant == 1 and streams is jobs:
                        active_fallback_slots[account] += demand[account][claimant]
                    else:
                        active_fallback_slots[account] += route.concurrency - 1
            for account in fallback_starts:
                active_fallback_slots[account] = route.concurrency - 1
            fallback_accounts = discards.eligible_accounts(route, eligible)
            windows[route] = fit_windows(route, route_queues[route], fallback_accounts)
            decision = decide_fallback_stream(
                route,
                load,
                standard_decision,
                route_budget(route),
                fallback_accounts,
                measured_running_per_worker=target.running_per_worker,
                active_fallback_slots=active_fallback_slots,
            )
            if decision.start is not None:
                launch(route, runway, decision)
                fallback_starts.add(decision.start)
                report["streams"] += 1
                report["admitted_slots"] += decision.concurrency or route.concurrency
                report["decision"] = asdict(decision)
        for route, runway, load, target, account_priority, report in extra_candidates:
            if route.adaptive_admission:
                gap = adaptive_start_gap(load, target.running_per_worker)
                first_width = report["decision"]["concurrency"] or route.concurrency
                remaining = min(gap, runway.unclaimed_tasks) - first_width
                while remaining > 0 and queue_starts[runway.root, runway.queue] < runway.unclaimed:
                    if size_starts:
                        windows[route] = fit_windows(route, route_queues[route], account_priority)
                    budget = route_budget(route)
                    decision = adaptive_stream(
                        min(route.concurrency, remaining), budget, account_priority, reason="remaining_serving_capacity"
                    )
                    if decision.start is None or decision.concurrency is None:
                        break
                    launch(route, runway, decision)
                    report["streams"] += 1
                    report["admitted_slots"] += decision.concurrency
                    remaining -= decision.concurrency
                continue
            if size_starts:
                spare = (
                    spare_on_unqueued_workers(route, load)
                    if has_serving_pressure(load)
                    else load.workers * target.running_per_worker - load.running
                )
                for index in range(route.max_starts_per_pass - 1):
                    if spare < (index + 2) * route.concurrency:
                        break
                    windows[route] = fit_windows(route, route_queues[route], account_priority)
                    budget = route_budget(route)
                    account = next((org for org in account_priority if budget.get(org, 0) >= route.concurrency), None)
                    if account is None:
                        break
                    launch(route, runway, StreamDecision("remaining_serving_capacity", start=account))
                    report["streams"] += 1
                    report["admitted_slots"] += route.concurrency
                continue
            accounts = extra_stream_accounts(
                route,
                load,
                target.running_per_worker,
                runway.unclaimed - queue_starts[runway.root, runway.queue],
                route_budget(route),
                account_priority,
            )
            for account in accounts:
                if queue_starts[runway.root, runway.queue] >= runway.unclaimed:
                    break
                launch(route, runway, StreamDecision("remaining_serving_capacity", start=account))
                report["streams"] += 1
                report["admitted_slots"] += route.concurrency
        # Publish all task-size commitments before any other region can reserve resources.
        reservation_write_started = time.monotonic()
        save_reservation()
        reserved_at = time.monotonic()
    lock_hold = time.monotonic() - locked_at

    def dispatch(action: dict, submit: Callable[[], str]) -> str:
        check_admission(dispatch_lease if acquire_admission is not None else lease)
        record(directory, "launch-plans", action, dry_run=False)
        root = submit()
        record(directory, "actions", {**action, "root": root}, dry_run=False)
        return root

    submit_started = time.monotonic()
    if pending_launches:
        with ThreadPoolExecutor(max_workers=CONCURRENT_CLAIMANT_SUBMITS) as executor:
            futures = [
                executor.submit(copy_context().run, dispatch, action, submit) for action, submit in pending_launches
            ]
            launched.extend(future.result() for future in futures)
    launched_at = time.monotonic()
    if cache is not None:
        cache.consume(offered)
    record(
        directory,
        "passes",
        {
            "daytona_headroom": headroom,
            "daytona_inventory": {account: limits.counts for account, limits in capacity.items()},
            "daytona_resources": {account: limits.resources for account, limits in capacity.items()},
            "daytona_credited_slots": credited,
            "daytona_unobserved_demand": uncharged,
            "legacy_slots_reserved": legacy_reserved,
            "daytona_remaining_budget": available,
            "daytona_remaining_resources": {account: asdict(budget) for account, budget in resource_budget.items()},
            "daytona_offline_discards_per_hour": discards.per_runner,
            "daytona_org_discards_in_window": dict(discards.per_account),
            "daytona_org_backoff": sorted({account for route in routes for account in discards.backoff(route)}),
            "daytona_closed_accounts": [Account.RL] if rl_closed else [],
            "r13_training_hold": r13_draining,
            "daytona_runner_exclusion": "unsupported",
            "retiring_controllers": retiring,
            "teachers": {teacher: asdict(report) for teacher, report in queue_reports.items()},
            "routes": route_reports,
            "adaptive_routes_without_sequence_capacity": [
                route.name
                for route, load in route_loads.items()
                if route.adaptive_admission and (load is None or load.sequence_capacity is None)
            ],
            "queue_reconcile_mode": "refill" if fast_refill else "full",
            "queue_snapshot_age": int(time.time()) - cache.refreshed_at if cache is not None else None,
            "phase_seconds": {
                "hublot_sample": round(hublot_sample_duration, 3),
                "queue_reads": round(queue_duration, 3),
                "list_endpoints": round(endpoint_duration, 3),
                "route_loads": round(load_duration, 3),
                "daytona_capacity": round(inventory_duration, 3),
                "price_prefetch": round(price_prefetch_duration, 3),
                "price_windows": round(price_window_duration, 3),
                "reservation_write": round(reserved_at - reservation_write_started, 3),
                "plan_and_reserve": round(reserved_at - plan_started, 3),
                "submit": round(launched_at - submit_started, 3),
                "lock_wait": round(locked_at - lock_started, 3),
                "lock_hold": round(lock_hold, 3),
                "pass": round(time.monotonic() - pass_started, 3),
            },
            "hublot": [asdict(point) for point in rate_window],
        },
        dry_run=dry_run,
    )
    # Canonical stock publication is infrequent and may re-read durable custody. Give
    # normal admissions a chance to run before taking a separate lock for each writer.
    for publish in stock_publications or ():
        assert acquire_admission is not None
        started = time.monotonic()
        with acquire_admission() as (stock_lease, _, acquired_at):
            if read_approved_fleet(config, shared) != config:
                raise AdmissionInputsChanged
            publish(stock_lease)
        logger.info(
            "Canonical stock publication lock: waited %.3fs, held %.3fs",
            acquired_at - started,
            time.monotonic() - acquired_at,
        )
        if cache is not None:
            cache.refreshed_at = 0
    return launched


@contextmanager
def regional_lease(
    directory: StoragePath, *, dry_run: bool, wait: bool, filename: str = CONTROLLER_LOCK_FILE
) -> Iterator[DistributedLease | None]:
    """Give one controller or Hublot sampler ownership of this region."""
    if dry_run:
        yield None
        return
    lease = create_lock(str(directory / filename))
    while not lease.try_acquire():
        if not wait:
            raise RuntimeError("A feeder already owns this region")
        logger.info("Waiting for the previous regional controller lease to clear")
        time.sleep(CONTROLLER_LOCK_RETRY)
    try:
        with lease_refresh(lease):
            yield lease
    finally:
        lease.release()


def run_hublot_sampler(args: argparse.Namespace, shared: StoragePath) -> None:
    """Supply fresh shared throughput samples before RNO2A takes claimant routes."""
    with regional_lease(shared / args.cluster, dry_run=args.dry_run, wait=args.wait_for_controller):
        previous_refresh = None
        rl_reservation_active = False
        while True:
            if not args.dry_run and (shared / HANDOFF_RL_FILE).exists():
                reserve_closed_rl(shared)
                if not rl_reservation_active:
                    logger.info("RNO2A sampler is renewing the closed RL account reservation")
                    rl_reservation_active = True
            try:
                sample = refresh_hublot(shared, dry_run=args.dry_run)
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                if args.once or (isinstance(error, httpx.HTTPStatusError) and error.response.status_code < 500):
                    raise
                logger.warning("Hublot overview is temporarily unavailable")
                sample = None
            if sample is not None and sample.refreshed_at != previous_refresh:
                print(json.dumps(asdict(sample)), flush=True)
                previous_refresh = sample.refreshed_at
            if args.once:
                if sample is None:
                    raise RuntimeError("Hublot index snapshot is unavailable")
                return
            time.sleep(args.interval)


def reserve_closed_rl(shared: StoragePath) -> None:
    """Protect older regional deployments that still read the shared slot reservations."""
    capacity = ACCOUNT_LIMITS[Account.RL].regions[DAYTONA_TARGET].cpu
    reservation = shared / "reservations" / f"{RNO_CLUSTER}.json"
    reservation.parent.mkdirs()
    reservation.write_text(json.dumps({"time": int(time.time()), "slots": {Account.RL: capacity}}))


def publish_handoffs(args: argparse.Namespace, shared: StoragePath, fleet_routes: tuple[Route, ...]) -> None:
    """Publish the coordinator's handoffs while claimant admission is serialized."""
    admission = create_lock(str(shared / ADMISSION_LOCK_FILE))
    while not admission.try_acquire():
        time.sleep(CONTROLLER_LOCK_RETRY)
    try:
        with lease_refresh(admission):
            handoffs: list[tuple[str, dict[str, str | list[str]]]] = []
            if args.handoff_rl:
                reserve_closed_rl(shared)
                handoffs.append((HANDOFF_RL_FILE, {"action": "handoff_rl", "account": Account.RL}))
            if args.handoff_188:
                handoffs.append(
                    (HANDOFF_188_FILE, {"action": "handoff_188", "routes": [r.name for r in fleet_routes if r.handoff]})
                )
            for filename, action in handoffs:
                marker = shared / filename
                if not marker.exists():
                    marker.write_text(json.dumps(action) + "\n")
                    record(shared / args.cluster, "actions", action, dry_run=False)
    finally:
        admission.release()


class AdmissionInputsChanged(Exception):
    """The approved inputs changed while a feeder was preparing a pass."""


class ControllerRetiring(Exception):
    """The controller must drain its existing claimant jobs."""


class ControllerUnavailable(Exception):
    """Another controller owns the region."""


def run_controller(
    args: argparse.Namespace, config: dict, routes: tuple[Route, ...], parent: JobName, shared: StoragePath
) -> None:
    """Run admission passes while this parent owns the region."""
    directory = StoragePath(config["feeder"]["receipt_roots"][args.cluster]) / args.cluster
    regional = shared / args.cluster
    client = iris_ctx().client
    log = LogClient.connect(_log_server_url(client))
    source_selection = teacher_sources(args.source or [], {route.teacher for route in routes})

    @contextmanager
    def acquire_admission() -> Iterator[tuple[DistributedLease, ControllerOwnership, float]]:
        admission = create_lock(str(shared / ADMISSION_LOCK_FILE))
        while not admission.try_acquire():
            time.sleep(1)
        acquired_at = time.monotonic()
        try:
            with lease_refresh(admission):
                ownership = claim_controller(client, regional, parent, args.takeover_from, admission, directory, config)
                if ownership is not None and str(parent) in ownership.retiring:
                    raise ControllerRetiring
                if ownership is None or ownership.active != str(parent):
                    raise ControllerUnavailable
                yield admission, ownership, acquired_at
        finally:
            admission.release()

    def should_drain_after_admission() -> bool:
        """Run until this parent retires or completes a one-shot pass."""
        canary_root = None
        if args.canary:
            route = routes[0]
            prior = owned_jobs(client.list_jobs(prefix=f"{parent}/{route.prefix}"), route, parent)
            if prior:
                canary_root = prior[-1][0].job_id
        rate_window: list[RateSample] = []
        if args.hublot_checkpoint:
            checkpoint = json.loads(args.hublot_checkpoint.read_text())["end"]
            rate_window.append(
                RateSample(
                    checkpoint["refresh"],
                    {teacher: counts["indexed"] for teacher, counts in checkpoint["teachers"].items()},
                )
            )
        saturation: dict[str, SaturationEstimate] = {}
        queue_readers: dict[tuple[str, str], TeacherQueue] = {}
        verified_engine_limits: dict[str, int] = {}
        queue_snapshot = QueueAdmissionSnapshot()
        throughput_sample = None
        next_throughput_sample = 0.0
        while True:
            tick_started = time.monotonic()
            hublot_sample_duration = 0.0
            delay = args.interval
            try:
                if canary_root is not None:
                    state = client.job_status(canary_root).state
                    if is_job_finished(state):
                        if state is not JobState.SUCCEEDED:
                            raise RuntimeError(f"Canary {canary_root} ended in state {state.value}")
                        return False
                if args.cluster == RNO_CLUSTER and time.monotonic() >= next_throughput_sample:
                    try:
                        throughput_sample = hublot_sample()
                    except httpx.HTTPError:
                        logger.warning("Hublot overview is unavailable")
                        throughput_sample = None
                    hublot_sample_duration = time.monotonic() - tick_started
                    next_throughput_sample = time.monotonic() + args.interval
                # Reserve globally and submit regionally. A successor waits for this dispatch
                # lease to clear before it can replace the regional owner or drain its children.
                with regional_lease(
                    regional, dry_run=args.dry_run, wait=True, filename=DISPATCH_LOCK_FILE
                ) as dispatch_lease:
                    launched = run_pass(
                        client,
                        log,
                        read_approved_fleet(config, shared),
                        () if canary_root is not None else routes,
                        directory,
                        rate_window,
                        saturation,
                        dry_run=args.dry_run,
                        cluster=args.cluster,
                        parent=parent,
                        retiring=(),
                        shared=shared,
                        source_selection=source_selection,
                        legacy_reserved={
                            Account.RL: args.legacy_rl_slots,
                            Account.DATA: args.legacy_data_slots,
                            Account.EVAL: args.legacy_eval_slots,
                        },
                        lease=None,
                        shard_limit=1 if args.canary else None,
                        throughput_sample=throughput_sample,
                        queue_readers=queue_readers,
                        verified_engine_limits=verified_engine_limits,
                        queue_snapshot=queue_snapshot,
                        hublot_sample_duration=hublot_sample_duration,
                        acquire_admission=None if args.dry_run else acquire_admission,
                        dispatch_lease=dispatch_lease,
                    )
                if args.canary and launched:
                    canary_root = JobName.from_string(launched[0])
            except ControllerRetiring:
                return True
            except ControllerUnavailable as error:
                if not args.wait_for_controller or args.once:
                    raise RuntimeError(
                        "A feeder already owns this region. Use --takeover-from to transfer admissions."
                    ) from error
                logger.info("Waiting for regional controller ownership")
                delay = CONTROLLER_LOCK_RETRY
            except AdmissionInputsChanged:
                logger.info("Approved queue inputs changed during this pass")
                delay = CONTROLLER_LOCK_RETRY
            except ConnectError as error:
                if error.code in AUTH_ERRORS or args.once:
                    raise
                logger.warning("Feeder Iris/Finelog request failed (%s)", error.code)
            except LeaseLostError:
                if args.once:
                    raise
                logger.warning("Feeder admission ownership changed during this pass")
                delay = CONTROLLER_LOCK_RETRY
            except DaytonaInventoryUnavailable as error:
                if args.once:
                    raise
                logger.warning("%s. Deferring admission until the next pass", error)
            except httpx.TransportError:
                if args.once:
                    raise
                logger.warning("Feeder could not reach Hublot")
            if args.once:
                return False
            elapsed = time.monotonic() - tick_started
            wait_for_pass_or_handoff(regional, parent, max(CONTROLLER_LOCK_RETRY, delay - elapsed))

    try:
        if should_drain_after_admission():
            drain_controller(client, config, parent, directory)
    finally:
        log.close()
        telemetry.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--teacher", action="append", help="Limit ownership to agreed teacher nicknames.")
    parser.add_argument("--interval", type=float, default=CONTROLLER_INTERVAL_SECONDS)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--canary", action="store_true", help="Run one claimant on one shard and exit.")
    parser.add_argument("--handoff-188", action="store_true", help="Record the coordinator's #188 handoff signal.")
    parser.add_argument("--handoff-rl", action="store_true", help="Close the Daytona RL account to feeder admissions.")
    parser.add_argument("--publish-fleet", action="store_true", help="Publish fleet.json for running controllers.")
    parser.add_argument("--hublot-checkpoint", type=Path, help="Seed rates from a lead checkpoint's end snapshot.")
    parser.add_argument("--cluster", required=True, choices=CLUSTER_REGIONS)
    parser.add_argument("--route", action="append", help="Limit ownership to these fleet route names.")
    parser.add_argument(
        "--source", action="append", help="Limit claimants to approved sources, optionally formatted as teacher=source."
    )
    parser.add_argument(
        "--wait-for-controller", action="store_true", help="Wait for a previous regional controller lease to clear."
    )
    parser.add_argument("--takeover-from", help="Transfer regional admissions from this feeder controller root.")
    parser.add_argument("--legacy-rl-slots", type=int, default=0)
    parser.add_argument("--legacy-data-slots", type=int, default=0)
    parser.add_argument("--legacy-eval-slots", type=int, default=0)
    parser.add_argument("--hublot-only", action="store_true", help="Sample Hublot without taking claimant routes.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.takeover_from:
        predecessor = JobName.from_string(args.takeover_from)
        if not predecessor.is_root or not args.takeover_from.startswith(f"/{OWNER}/feeder-"):
            parser.error("Use an exact feeder controller root for --takeover-from")
        if any((args.dry_run, args.once, args.hublot_only, args.publish_fleet, args.handoff_188, args.handoff_rl)):
            parser.error("Use --takeover-from on a standing feeder controller")
    if min(args.legacy_rl_slots, args.legacy_data_slots, args.legacy_eval_slots) < 0:
        parser.error("Legacy reservations must be nonnegative")
    if args.interval <= 0:
        parser.error("Use a positive interval.")
    config = json.loads(args.config.read_text())
    fleet_routes = tuple(Route(**row) for row in config["feeder"]["routes"])
    routes = tuple(
        route
        for route in fleet_routes
        if route.cluster == args.cluster
        and (not args.teacher or route.teacher in args.teacher)
        and (not args.route or route.name in args.route)
    )
    if args.canary and (
        len(routes) != 1
        or any((args.dry_run, args.once, args.hublot_only, args.publish_fleet, args.handoff_188, args.handoff_rl))
    ):
        parser.error("Use --canary with exactly one live claimant route")
    job = get_job_info()
    if job is None or job.worker_region != CLUSTER_REGIONS[args.cluster]:
        parser.error(f"Run this feeder inside an Iris task in {CLUSTER_REGIONS[args.cluster]}")
    configure_coreweave_s3()
    shared = StoragePath(config["log_root"]) / "feeder"
    if args.publish_fleet:
        if args.cluster != RNO_CLUSTER or any(
            (args.dry_run, args.route, args.teacher, args.source, args.handoff_188, args.handoff_rl, args.hublot_only)
        ):
            parser.error("Publish the full fleet from RNO2A")
        iris_telemetry.configure(FEEDER_ACTION_TELEMETRY_SERVICE)
        try:
            publish_approved_fleet(config, shared, args.cluster)
        finally:
            telemetry.shutdown()
        return
    if args.hublot_only:
        if args.cluster != RNO_CLUSTER or args.handoff_188 or args.handoff_rl or args.route or args.teacher:
            parser.error("Run the Hublot sampler in RNO2A without a route selection or handoff")
        run_hublot_sampler(args, shared)
        return
    iris_telemetry.configure(FEEDER_ACTION_TELEMETRY_SERVICE)
    if args.handoff_188 or args.handoff_rl:
        if args.cluster != RNO_CLUSTER or args.dry_run or args.teacher or args.route:
            parser.error("Run the fleet-wide handoff in RNO2A without dry run or route selection")
        try:
            publish_handoffs(args, shared, fleet_routes)
        finally:
            telemetry.shutdown()
        return
    if not routes or (args.route and set(args.route) != {route.name for route in routes}):
        parser.error("Unknown teacher or route selection for this cluster")
    if not str(job.job_id).startswith(f"/{OWNER}/feeder-") or not job.job_id.is_root:
        parser.error(f"Use a feeder-prefixed controller job in the {OWNER} namespace")
    run_controller(args, config, routes, job.job_id, shared)


if __name__ == "__main__":
    main()
