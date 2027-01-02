# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one teacher's shared shard queue by claiming shards instead of walking a published stream.

This replaces the static per-stream deal: the queue leases one shard at a time to this root, a killed
root's lease goes stale and the next claimant takes it over, and a completion receipt records the root
that ran it. Shard work, ledger rows, archives and the rollout parquet all go through the same runner
path a static stream uses, so the two kinds of root are interchangeable mid-flight.

    uv run --no-sync python experiments/seed_rollouts/agentic/queue_runner.py \
      --queue-root s3://marin-rno2a/.../rollouts-20261222-autobalance --teacher deepseek-v4.1-flash-1214 \
      --region cw-rno2a --endpoint /serve/teacher-deepseek --concurrency 14 \
      --out-root s3://marin-rno2a/.../rollouts-20261222-agentic-v2
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import threading
from collections.abc import AsyncIterator, Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import ClientError
from iris.client.client import iris_ctx
from iris.runtime import telemetry as iris_telemetry
from marin.rollouts import shards
from marin.rollouts.shard_queue import Claim, QueueEntry, TeacherQueue
from marin.rollouts.shards import SWE_REBENCH_SOURCE
from rigging import telemetry
from rigging.filesystem.conditional_object import ConditionalObject, ConditionalWriteError, conditional_object
from rigging.filesystem.distributed_lock import default_worker_id
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents.bundle import register_bundle_loader
from rolloutengine.agents.opencode.agent import OPENCODE_INSTALL
from rolloutengine.agents.pi.install import register_pi_bundle
from shellbox.backends.daytona.connection import Account

from experiments.seed_rollouts.agentic.daytona_discards import record_discards
from experiments.seed_rollouts.agentic.runner import (
    CUA_DESKTOP_SOURCE,
    PI_INSTALL,
    QueueRow,
    resolve_endpoint,
    run_shard_row,
    run_shard_row_async,
    sandbox_claimant_id,
)
from experiments.seed_rollouts.agentic.teachers import Teacher, is_retired_teacher, teachers
from experiments.seed_rollouts.source_holds import (
    ROLLOUT_ADMISSION_BLOCKED_SOURCES,
    SILICONGYM_ATLAS_POOL_REVISION,
    SILICONGYM_SOURCE,
    includes_legacy_silicongym_tasks,
)

logger = logging.getLogger("seed-agentic-queue")
FEEDER_TELEMETRY_SERVICE = "seed155-feeder"
SANDBOX_ACCOUNTS_BY_SOURCE = {
    CUA_DESKTOP_SOURCE: frozenset({Account.DATA}),
    SWE_REBENCH_SOURCE: frozenset({Account.DATA, Account.RL}),
}
LEASE_REFRESH_SECONDS = 30.0
DIAGNOSTIC_SECONDS = 600.0
# A shard that seals with most of its tasks in infra_error is not finished work: the receipt counts as
# done forever, so the tasks it never wrote would never be retried. Return such a shard to its queue
# while it is under half written, at most this many times, so a shard with a permanently bad task
# cannot cycle.
# A shard from this source cannot start: its tool schema carries a format the guided-decoding backend
# cannot compile, so every attempt fails with HTTP 400 before writing a row. Sanitizing schemas fixes it
# forward; until that ships, skip these claims so claimants do not spend and record attempts on them.
# Each FACET-Terminal evaluation keeps its Docker-built Daytona sandbox through workspace verification, so a
# shard's whole concurrency hits the create path at once and the queue records sandbox creation refusals.
FACET_TERMINAL_SOURCE = "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
FACET_DAYTONA_CONCURRENCY = 2


def shard_concurrency_for(row, concurrency: int, backend: str) -> int:
    """The evaluations one shard may run at once, paced for the sources that hold their sandboxes."""
    if str(row.get("source") or "") == FACET_TERMINAL_SOURCE and backend == "daytona":
        return min(concurrency, FACET_DAYTONA_CONCURRENCY)
    return concurrency


CONVERSATIONAL_TOOL_USE_SOURCE = "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1"
CONVERSATIONAL_TOOL_USE_CANARY_REVISION = "1295ca85efd33b80d62a5d37a29afeb3ceb3feacb5dd0fda7050445d6843de59"
CONVERSATIONAL_TOOL_USE_CANARY_PREFIX = "hublot-v97-mistral-conversational-tool-use-canary-"
CONVERSATIONAL_TOOL_USE_CANARY_REGION = "cw-rno2a"
CONVERSATIONAL_TOOL_USE_REGIONAL_POOLS = {
    "cw-us-east-02a": (
        "s3://marin-us-east-02a/marin/scratch/seed155/conversational-tool-use/"
        f"{CONVERSATIONAL_TOOL_USE_CANARY_REVISION}/pool.parquet"
    ),
    # West 01a uses East 08a object storage through its configured CoreWeave cache.
    "cw-us-west-01a": (
        "s3://marin-us-east-08a/marin/scratch/seed155/conversational-tool-use/cw-us-west-01a/"
        f"{CONVERSATIONAL_TOOL_USE_CANARY_REVISION}/pool.parquet"
    ),
}
# The TikZ repair changes only the grader, so a repaired row and a broken row differ only in the pool they
# were built from. Rows from that source are skipped until they carry an accepted pool revision.
TIKZ_SOURCE = "Praha-Labs/tikz-qwen4-datikz-422k"
TIKZ_REPAIRED_POOL_REVISIONS: frozenset[str] = frozenset()
REPAIRED_HELD_POOLS = {
    "Goedel v3": "d059905cb07796f74dd57ffd1a7ac14092867fcc00e3ce35796315b15356e448",
}
TERMGRADE_SOURCE = "ai-and/termgrade-environments"
TERMGRADE_REGION = "cw-us-east-02a"
TERMGRADE_REVIEWED_REVISION = "06f989c2c265be98ccd7d27ea9744d47307fd2f39fc85bbf83ccd66a47e05534"
TERMGRADE_REVIEWED_POOL = (
    "s3://marin-us-east-02a/marin/scratch/seed155-lead-v2/termgrade-atlas-1010/"
    f"{TERMGRADE_REVIEWED_REVISION}/pool.parquet"
)
CUA_DESKTOP_POOL_REVISION = "446d2c2da3a4ff15b27677fbed9c2195e5b106c13775fb639f7ddd2a619bb4cf"
CUA_DESKTOP_POOLS = {
    "cw-rno2a": (
        "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/"
        f"control/cua-desktop-repair-0925/{CUA_DESKTOP_POOL_REVISION}/pool.parquet"
    ),
    "cw-us-east-02a": (
        "s3://marin-us-east-02a/marin/scratch/seed155-lead-v2/"
        f"cua-desktop-repair-0925/{CUA_DESKTOP_POOL_REVISION}/pool.parquet"
    ),
}
PARTIAL_RELEASE_FRACTION = 0.5


@dataclass(frozen=True)
class SourcePin:
    source: str
    pool_revision: str
    shard_prefix: str

    def matches(self, entry: QueueEntry) -> bool:
        """Match the repaired pool revision and shard family before taking a claim."""
        return entry.row.get("pool_revision") == self.pool_revision and entry.shard_id.startswith(self.shard_prefix)


def should_skip(
    row, *, allow_blocked: bool = False, region: str | None = None, held_sources: frozenset[str] = frozenset()
) -> bool:
    """True when this deployment cannot run the row or its regional pool is unavailable."""
    if is_retired_teacher(str(row.get("teacher") or "")):
        return True
    source = str(row.get("source") or "")
    revision = row.get("pool_revision")
    if source in ROLLOUT_ADMISSION_BLOCKED_SOURCES:
        return True
    if includes_legacy_silicongym_tasks(row.get("task_ids") or (), row.get("task_keys") or (), pool_revision=revision):
        return True
    # The matrix hold on SiliconGym covers the broken legacy pool. Its pinned replacement is regional.
    if source == SILICONGYM_SOURCE:
        return revision != SILICONGYM_ATLAS_POOL_REVISION or (region is not None and row.get("region") != region)
    if source == CUA_DESKTOP_SOURCE:
        shard_region = row.get("region")
        approved_pool = CUA_DESKTOP_POOLS.get(shard_region)
        return (
            approved_pool is None
            or revision != CUA_DESKTOP_POOL_REVISION
            or row.get("pool") != approved_pool
            or (region is not None and region != shard_region)
        )
    if source == TERMGRADE_SOURCE:
        return (
            revision != TERMGRADE_REVIEWED_REVISION
            or row.get("pool") != TERMGRADE_REVIEWED_POOL
            or row.get("region") != TERMGRADE_REGION
            or (region is not None and region != TERMGRADE_REGION)
        )
    if source in held_sources:
        # The source hold covers every build except its reviewed immutable replacement.
        approved = REPAIRED_HELD_POOLS.get(source)
        return not (
            approved and revision == approved and str(row.get("pool") or "").endswith(f"/{approved}/pool.parquet")
        )
    if allow_blocked:
        return False
    if source == TIKZ_SOURCE:
        return str(revision or "") not in TIKZ_REPAIRED_POOL_REVISIONS
    if source == CONVERSATIONAL_TOOL_USE_SOURCE:
        shard_region = row.get("region")
        regional_pool = CONVERSATIONAL_TOOL_USE_REGIONAL_POOLS.get(shard_region)
        return not (
            revision == CONVERSATIONAL_TOOL_USE_CANARY_REVISION
            and str(row.get("shard_id") or "").startswith(CONVERSATIONAL_TOOL_USE_CANARY_PREFIX)
            and row.get("teacher") == "mistral-5-flash-preview"
            and (
                shard_region == CONVERSATIONAL_TOOL_USE_CANARY_REGION
                or (regional_pool is not None and row.get("pool") == regional_pool)
            )
            and region in (None, shard_region)
            and 0 < len(row.get("task_keys") or ()) <= 4
        )
    return False


def should_release(entry: dict, tasks: int) -> bool:
    """True when a shard finished with so few rows that its queue should offer it again."""
    if entry.get("state") == "complete":
        return False
    return tasks > 0 and int(entry.get("rows_written") or 0) < tasks * PARTIAL_RELEASE_FRACTION


def log_diagnostics(stop: threading.Event, state: dict) -> None:
    """Log this root's own health while it runs, so a process that goes quiet explains itself."""
    while not stop.wait(DIAGNOSTIC_SECONDS):
        try:
            loop = asyncio.get_event_loop_policy().get_event_loop()
            tasks = len(asyncio.all_tasks(loop)) if loop.is_running() else 0
        except Exception:
            tasks = -1
        try:
            fds = len(os.listdir("/proc/self/fd"))
        except OSError:
            fds = -1
        rss_kb = -1
        try:
            with open("/proc/self/status") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        rss_kb = int(line.split()[1])
                        break
        except OSError:
            pass
        logger.info(
            "%s diagnostics: threads=%d loop_tasks=%d fds=%d rss_mb=%.0f claiming=%s",
            state.get("root", "?"),
            threading.active_count(),
            tasks,
            fds,
            rss_kb / 1024 if rss_kb > 0 else -1,
            sorted(state.get("shards", set())),
        )


def keep_claim_alive(claim: Claim, stop: threading.Event, refresh: Callable[[], None] | None = None) -> None:
    """Renew the claim's lease while its shard runs; the queue treats a stale claim as abandoned."""
    while not stop.wait(LEASE_REFRESH_SECONDS):
        try:
            (refresh or claim.refresh)()
        except Exception as error:  # a lost lease ends the shard's completion, not the process
            logger.warning("Lost the lease on %s while refreshing: %s", claim.shard_id, error)
            return


def stop_marker(out_root: str, root: str) -> StoragePath:
    """Return the existing per-root drain marker."""
    return StoragePath(out_root) / "control" / f"stop-{root.strip('/').replace('/', '-')}"


def sandbox_demand_path(out_root: str, root: str) -> StoragePath:
    """Locate the claimant's upper bound on remaining sandbox demand."""
    return StoragePath(out_root) / "control" / "sandbox-demand" / f"{sandbox_claimant_id(root)}.json"


@dataclass
class SandboxDemand:
    """Publish a decreasing sandbox allowance for a finite batch of shards."""

    pointer: ConditionalObject
    version: str
    worker_slots: list[int]
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def start(cls, path: StoragePath, worker_slots: tuple[int, ...]) -> "SandboxDemand | None":
        """Reserve this root for one execution, including across task retries."""
        pointer = conditional_object(str(path))
        try:
            version = pointer.write(str(sum(worker_slots)).encode(), expected_version=None)
        except ConditionalWriteError:
            return None
        return cls(pointer, version, list(worker_slots))

    async def report(self, worker: int, pending_trials: int) -> None:
        """Publish a decrease from a worker's event loop."""
        await asyncio.to_thread(self.release_unused, worker, pending_trials)

    def release_unused(self, worker: int, pending_trials: int) -> None:
        """Keep all workers' remaining allowances in one conditional object."""
        with self.lock:
            previous = self.worker_slots[worker]
            if pending_trials >= previous:
                return
            total = sum(self.worker_slots) - previous + pending_trials
            try:
                self.version = self.pointer.write(str(total).encode(), expected_version=self.version)
            except (ClientError, ConditionalWriteError, OSError) as error:
                logger.warning("Sandbox demand update failed (%s)", type(error).__name__)
                return
            self.worker_slots[worker] = pending_trials


def read_matrix_source_priority(out_root: str) -> tuple[frozenset[str], frozenset[str]]:
    """Read the current display-priority cohort and held sources."""
    path = StoragePath(out_root) / "control" / "matrix-source-priority.json"
    current = conditional_object(str(path)).read()
    if current is None:
        return frozenset(), frozenset()
    document = json.loads(current.data)
    return frozenset(document["preferred_sources"]), frozenset(document["held_sources"])


def stop_requested(arguments) -> bool:
    """Drain after the current shard when the claimant or route marker exists."""
    return stop_marker(arguments.out_root, str(iris_ctx().job_id)).exists() or (
        arguments.route_stop_marker is not None and StoragePath(arguments.route_stop_marker).exists()
    )


def covered_queue_shards(queue: TeacherQueue, receipt: dict, region: str) -> frozenset[str]:
    """Verify a coverage receipt or the publication receipt of a prefiltered queue."""
    if "queue_digest" in receipt:
        if (
            receipt["queue"] != queue.root
            or receipt["teacher"] != queue.teacher
            or receipt["region"] != region
            or receipt["queue_digest"] != queue.plan.digest
            or receipt["staged_manifest"] != queue.plan.source
        ):
            raise ValueError(f"Publication receipt does not match the active queue for {queue.teacher}")
        return frozenset()
    coverage = receipt[queue.teacher]
    if coverage["digest"] != queue.plan.digest:
        raise ValueError(f"Coverage receipt for {queue.teacher} was built from a different queue plan")
    return frozenset(coverage["covered_shards"])


class TrialScheduling(StrEnum):
    BATCHED = "batched"
    CONTINUOUS = "continuous"


def canonical_claim_order(shard_ids: list[str], partial_shards: set[str]) -> dict[str, int]:
    """Keep Hublot's order within the partial and unopened cohorts."""
    unopened_offset = len(shard_ids) + 1
    return {
        shard_id: position + (0 if shard_id in partial_shards else unopened_offset)
        for position, shard_id in enumerate(shard_ids)
    }


def claim_next_shard(
    arguments: argparse.Namespace,
    queue: TeacherQueue,
    claimant: str,
    covered_shards: frozenset[str],
    source_pins: dict[str, SourcePin],
    canonical_shards: dict[str, int],
    *,
    skip: Collection[str] = (),
    exclusive_pool_keys: bool = False,
) -> Claim | None:
    """Claim the next shard under the regional source holds and canonical ordering."""
    sources = frozenset(arguments.only_source)
    source_order = {source: index for index, source in enumerate(arguments.only_source)}

    preferred_sources, held_sources = read_matrix_source_priority(arguments.out_root)
    excluded = set(skip)
    admitted = frozenset(getattr(arguments, "admitted_shard", ()))

    def eligible(entry: QueueEntry) -> bool:
        source = str(entry.row.get("source") or "")
        pin = source_pins.get(source)
        return (
            entry.shard_id not in covered_shards
            and entry.shard_id not in excluded
            and (not admitted or entry.shard_id in admitted)
            and (not sources or source in sources)
            # Claim images only on accounts that can start them.
            and (source not in SANDBOX_ACCOUNTS_BY_SOURCE or arguments.sandbox_org in SANDBOX_ACCOUNTS_BY_SOURCE[source])
            and (
                not arguments.release_prefix
                or entry.shard_id in canonical_shards
                or (entry.plan_release or "").startswith(arguments.release_prefix)
            )
            and (pin is None or pin.matches(entry))
            and not should_skip(
                entry.row,
                allow_blocked=arguments.allow_blocked_source,
                region=arguments.region,
                held_sources=held_sources,
            )
        )

    def priority(entry: QueueEntry) -> int:
        if arguments.release_prefix:
            if entry.shard_id in canonical_shards:
                return canonical_shards[entry.shard_id]
            selected_count = len(canonical_shards)
            return selected_count if entry.row.get("hublot_state") == "partial" else 2 * selected_count + 1
        return source_order.get(str(entry.row.get("source")), len(source_order))

    ordering = priority if arguments.prioritize_sources or arguments.release_prefix else None
    while True:
        claim = None
        if preferred_sources and (not sources or sources & preferred_sources):
            claim = queue.claim_next(
                owner=claimant,
                eligible=lambda entry, preferred=preferred_sources: entry.row.get("source") in preferred
                and eligible(entry),
                priority=ordering,
                exclusive_pool_keys=exclusive_pool_keys,
            )
        if claim is None:
            claim = queue.claim_next(
                owner=claimant,
                eligible=eligible,
                priority=ordering,
                exclusive_pool_keys=exclusive_pool_keys,
            )
        if claim is None or not should_skip(
            claim.row, allow_blocked=arguments.allow_blocked_source, region=arguments.region, held_sources=held_sources
        ):
            return claim
        claim.release()
        excluded.add(claim.shard_id)


def run_worker(
    arguments,
    teacher,
    queue,
    endpoint,
    shard_concurrency: int,
    worker: int,
    rounds: int,
    state: dict,
    covered_shards: frozenset[str],
    source_pins: dict[str, SourcePin],
    canonical_shards: dict[str, int],
    sandbox_demand: SandboxDemand | None = None,
) -> int:
    """Keep claiming until the queue is empty, a stop marker appears, or this worker has had its rounds."""
    finished = 0
    claimant = str(iris_ctx().job_id)
    while rounds <= 0 or finished < rounds:
        if stop_requested(arguments):
            logger.info("%s: worker %d saw the stop marker and stops claiming", arguments.teacher, worker)
            break
        claim = claim_next_shard(arguments, queue, claimant, covered_shards, source_pins, canonical_shards)
        if claim is None:
            break
        logger.info("%s: worker %d claimed %s", arguments.teacher, worker, claim.shard_id)
        state["shards"].add(claim.shard_id)
        stop = threading.Event()
        refresher = threading.Thread(target=keep_claim_alive, args=(claim, stop), daemon=True)
        refresher.start()

        try:
            plan_row = dict(claim.row)
            if arguments.sandbox_org:
                plan_row["sandbox_org"] = arguments.sandbox_org
            row = QueueRow(
                shard=shards.ShardRow.model_validate(plan_row),
                pass_number=int(claim.row.get("pass", 0)),
                queue_position=int(claim.row.get("queue_position", 0)),
            )
            # A plan row may pin its own backend: a shard whose image cannot fit a Daytona sandbox runs locally.
            backend = str(claim.row.get("backend", arguments.backend))
            entry = run_shard_row(
                row,
                teacher=teacher,
                concurrency=shard_concurrency_for(plan_row, shard_concurrency, backend),
                endpoint_name=arguments.endpoint,
                out_root=arguments.out_root,
                endpoint=endpoint,
                backend=backend,
                claimant=claimant,
                accept_observed_egress=arguments.accept_observed_egress,
                report_pending_trials=partial(sandbox_demand.report, worker) if sandbox_demand else None,
            )
        finally:
            stop.set()
            refresher.join(timeout=5)
        rollout_parquet = f"{arguments.out_root.rstrip('/')}/rollouts/{claim.shard_id}.parquet"
        rows_written = int(entry.get("rows_written") or 0)
        tasks = int(entry.get("tasks") or len(claim.row.get("task_keys") or ()))
        # A shard that wrote almost nothing is recorded as a partial attempt, which leaves it claimable so
        # its missing tasks run again; the queue stops offering it after a bounded number of attempts.
        release_for_retry = should_release(entry, tasks)
        queue.complete(
            claim,
            rollout_parquet=rollout_parquet,
            rows_written=rows_written,
            region=arguments.region,
            state="partial" if release_for_retry else ("complete" if entry.get("state") == "complete" else "partial"),
        )
        finished += 1
        state["shards"].discard(claim.shard_id)
    if sandbox_demand is not None:
        sandbox_demand.release_unused(worker, 0)
    return finished


async def run_continuous(
    arguments: argparse.Namespace,
    teacher: Teacher,
    queue: TeacherQueue,
    endpoint: str,
    state: dict,
    covered_shards: frozenset[str],
    source_pins: dict[str, SourcePin],
    canonical_shards: dict[str, int],
    sandbox_demand: SandboxDemand | None,
) -> int:
    """Feed a shared pool of trial slots while completed shards pack independently."""
    claimant = str(iris_ctx().job_id)
    width = arguments.concurrency
    slots = asyncio.BoundedSemaphore(width)
    changed = asyncio.Event()
    pending: dict[str, int | None] = {}
    tried: set[str] = set()
    failures: list[Exception] = []
    accepting = True
    completed = 0

    async def run_claim(claim: Claim, worker: int) -> None:
        nonlocal completed
        shard_id = claim.shard_id
        stop = threading.Event()
        renewal = threading.Lock()

        def verify() -> None:
            with renewal:
                claim.refresh()

        @asynccontextmanager
        async def trial_scope(_key: str) -> AsyncIterator[None]:
            async with slots:
                await asyncio.to_thread(verify)
                yield

        async def record_pending(count: int) -> None:
            pending[shard_id] = count
            changed.set()

        fresher = threading.Thread(target=keep_claim_alive, args=(claim, stop, verify), daemon=True)
        fresher.start()
        try:
            plan_row = dict(claim.row)
            if arguments.sandbox_org:
                plan_row["sandbox_org"] = arguments.sandbox_org
            row = QueueRow(
                shard=shards.ShardRow.model_validate(plan_row),
                pass_number=int(plan_row.get("pass", 0)),
                queue_position=int(plan_row.get("queue_position", 0)),
            )
            backend = str(plan_row.get("backend", arguments.backend))
            entry = await run_shard_row_async(
                row,
                teacher=teacher,
                concurrency=shard_concurrency_for(plan_row, width, backend),
                endpoint_name=arguments.endpoint,
                out_root=arguments.out_root,
                endpoint=endpoint,
                backend=backend,
                claimant=claimant,
                accept_observed_egress=arguments.accept_observed_egress,
                report_pending_trials=record_pending,
                trial_scope=trial_scope,
                verify_claim=verify,
            )
            stop.set()
            await asyncio.to_thread(fresher.join)
            rows = int(entry.get("rows_written") or 0)
            tasks = int(entry.get("tasks") or len(claim.row.get("task_keys") or ()))
            status = "complete" if entry.get("state") == "complete" and not should_release(entry, tasks) else "partial"
            await asyncio.to_thread(
                queue.complete,
                claim,
                rollout_parquet=f"{arguments.out_root.rstrip('/')}/rollouts/{shard_id}.parquet",
                rows_written=rows,
                region=arguments.region,
                state=status,
            )
            completed += 1
        except Exception as error:
            logger.exception("Continuous worker %d could not complete shard %s", worker, shard_id)
            failures.append(error)
        finally:
            stop.set()
            await asyncio.to_thread(fresher.join)
            pending.pop(shard_id)
            state["shards"].discard(shard_id)
            changed.set()

    async with asyncio.TaskGroup() as workers:
        while accepting or pending:
            changed.clear()
            remaining = sum(width if count is None else count for count in pending.values())
            if accepting and (failures or await asyncio.to_thread(stop_requested, arguments)):
                accepting = False
            if accepting and None not in pending.values() and remaining <= width * 2:
                claim = await asyncio.to_thread(
                    claim_next_shard,
                    arguments,
                    queue,
                    claimant,
                    covered_shards,
                    source_pins,
                    canonical_shards,
                    skip=tried,
                    exclusive_pool_keys=True,
                )
                if claim is None:
                    accepting = False
                else:
                    worker = len(tried)
                    tried.add(claim.shard_id)
                    pending[claim.shard_id] = None
                    state["shards"].add(claim.shard_id)
                    logger.info("%s: worker %d claimed %s", arguments.teacher, worker, claim.shard_id)
                    workers.create_task(run_claim(claim, worker))
                    continue
            if not accepting and sandbox_demand is not None:
                await sandbox_demand.report(0, min(width, remaining))
            if pending:
                await changed.wait()
    if failures:
        raise ExceptionGroup("Continuous shard claims failed after draining live trials", failures)
    return completed


def pinned_bundle_digest(source: StoragePath, install_key: str, agent: str) -> str:
    """Read the digest from a bundle path under its pinned install key."""
    digest = re.fullmatch(r"([0-9a-f]{64})\.tar\.gz", source.name)
    if digest is None:
        raise ValueError(f"{agent} bundle object must be named <sha256>.tar.gz")
    if source.parent.name != install_key:
        raise ValueError(f"{agent} bundle object must be stored under the runner's pinned install key")
    return digest[1]


def download_bundle(source: StoragePath, directory: Path) -> Path:
    """Stage a regional bundle on the claimant."""
    local_path = directory / source.name
    with source.open("rb") as incoming, local_path.open("wb") as local:
        shutil.copyfileobj(incoming, local)
    return local_path


def preload_pi_bundle(source: StoragePath, directory: Path) -> None:
    """Stage a digest-pinned Pi bundle on the claimant before claiming work."""
    digest = pinned_bundle_digest(source, PI_INSTALL.key, "Pi")
    register_pi_bundle(PI_INSTALL, download_bundle(source, directory), digest)


def download_opencode_bundle(source: StoragePath, directory: Path, digest: str) -> Path:
    """Verify the staged bytes before the OpenCode harness can use them."""
    path = download_bundle(source, directory)
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != digest:
        raise ValueError("OpenCode bundle SHA-256 does not match its object name")
    return path


def configure_opencode_bundle(source: StoragePath, directory: Path) -> None:
    """Use the regional artifact when a claimant first handles an OpenCode shard."""
    digest = pinned_bundle_digest(source, OPENCODE_INSTALL.key, "OpenCode")
    register_bundle_loader(OPENCODE_INSTALL, partial(download_opencode_bundle, source, directory, digest))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-root", required=True, help="Root the shared queue was published to.")
    parser.add_argument("--teacher", required=True, help="Teacher label, as the plan names it.")
    parser.add_argument("--region", required=True, help="Cluster this runner works in.")
    parser.add_argument("--endpoint", required=True, help="Endpoint name serving the teacher in this region.")
    parser.add_argument(
        "--only-source", action="append", default=[], help="Claim shards from this exact approved source. Repeatable."
    )
    parser.add_argument("--prioritize-sources", action="store_true", help="Try approved sources in --only-source order.")
    parser.add_argument("--source-pin", action="append", nargs=3, default=[], metavar=("SOURCE", "REVISION", "PREFIX"))
    parser.add_argument("--coverage-receipt", help="A plan-bound receipt of fully covered shards by teacher.")
    parser.add_argument("--route-stop-marker", help="Drain this route after its handoff marker is published.")
    parser.add_argument(
        "--admitted-shard", action="append", default=[], help="Shard priced by the feeder for this claimant."
    )
    parser.add_argument(
        "--accept-observed-egress", action="store_true", help="Audit Daytona egress and allow a measured OPEN guest."
    )
    parser.add_argument("--pi-bundle", help="Prebuilt Pi bundle URI ending in <install-key>/<sha256>.tar.gz.")
    parser.add_argument(
        "--opencode-bundle", help="Prebuilt OpenCode bundle URI ending in <install-key>/<sha256>.tar.gz."
    )
    parser.add_argument("--trial-scheduling", type=TrialScheduling, default=TrialScheduling.BATCHED)
    parser.add_argument("--concurrency", type=int, required=True, help="Sandboxes in flight in this root.")
    parser.add_argument(
        "--shards-in-flight",
        type=int,
        default=1,
        help="Shards this root keeps running at once; each gets an equal share of the concurrency so the "
        "tail of one shard overlaps the head of the next instead of emptying the replicas at every boundary.",
    )
    parser.add_argument("--out-root", required=True, help="Root for corpora, archives, ledger and rollouts.")
    parser.add_argument("--backend", default="daytona", choices=("daytona", "local"))
    parser.add_argument(
        "--sandbox-org",
        default=None,
        choices=list(Account),
        help="Daytona account this root draws on, overriding the plan row, so the fleet can spread across both.",
    )
    parser.add_argument(
        "--allow-blocked-source",
        action="store_true",
        help="Run a source this deployment could not serve before its schema fix was confirmed.",
    )
    parser.add_argument("--max-shards", type=int, default=None, help="Stop after this many announced shards per worker.")
    parser.add_argument(
        "--report-sandbox-demand", action="store_true", help="Report remaining demand for a shard batch."
    )
    parser.add_argument("--discard-receipt-root", help="Regional receipt directory for offline Daytona discards.")
    parser.add_argument("--release-prefix", help="Claim entries committed by this family of queue releases.")
    parser.add_argument("--canonical-shards", help="Snapshot of existing queue shard IDs selected by Hublot.")
    parser.add_argument("--wait-endpoint", type=float, default=1800, help="Seconds to wait for the endpoint.")

    arguments = parser.parse_args()
    continuous = arguments.trial_scheduling is TrialScheduling.CONTINUOUS
    if continuous and (arguments.shards_in_flight != 1 or arguments.max_shards is not None):
        parser.error("Continuous scheduling uses one trial slot pool and drains at the canonical queue boundary")
    if (
        arguments.report_sandbox_demand
        and not continuous
        and not (
            1 <= arguments.shards_in_flight <= arguments.concurrency
            and arguments.max_shards == arguments.shards_in_flight
        )
    ):
        parser.error("Sandbox demand reporting requires exactly one shard per worker within the reserved concurrency")
    source_pins = {source: SourcePin(source, revision, prefix) for source, revision, prefix in arguments.source_pin}
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    teacher = teachers()[arguments.teacher]
    queue = TeacherQueue(arguments.queue_root, arguments.teacher)
    if not queue.has_plan():
        raise SystemExit(f"No plan is published for {arguments.teacher} under {arguments.queue_root}")
    plan = queue.plan
    covered_shards: frozenset[str] = frozenset()
    if arguments.coverage_receipt:
        receipt = json.loads(StoragePath(arguments.coverage_receipt).read_text())
        covered_shards = covered_queue_shards(queue, receipt, arguments.region)
    canonical_shards = {}
    if arguments.canonical_shards:
        snapshot = json.loads(StoragePath(arguments.canonical_shards).read_text())
        if snapshot["queue"] != queue.root or snapshot["teacher"] != queue.teacher or snapshot["digest"] != plan.digest:
            raise ValueError("Hublot snapshot and claimant queue differ")
        partial_shards = set(snapshot["partial_shards"])
        canonical_shards = canonical_claim_order(snapshot["shards"], partial_shards)
    logger.info(
        "%s: queue plan release=%s source=%s shards=%d, %d shards in flight",
        arguments.teacher,
        plan.release,
        plan.source,
        plan.shards,
        arguments.shards_in_flight,
    )
    endpoint = resolve_endpoint(arguments.endpoint, arguments.wait_endpoint)
    diagnostics = {"root": str(iris_ctx().job_id), "shards": set()}
    shards_in_flight = max(1, arguments.shards_in_flight)
    worker_width, remainder = divmod(arguments.concurrency, shards_in_flight)
    worker_widths = (max(1, worker_width),) * shards_in_flight
    sandbox_demand = None
    if arguments.report_sandbox_demand:
        worker_widths = tuple(worker_width + (worker < remainder) for worker in range(shards_in_flight))
        sandbox_demand = SandboxDemand.start(sandbox_demand_path(arguments.out_root, diagnostics["root"]), worker_widths)
        if sandbox_demand is None:
            logger.info("This claimant already started its shard batch")
            return
    diagnostics_stop = threading.Event()
    threading.Thread(target=log_diagnostics, args=(diagnostics_stop, diagnostics), daemon=True).start()
    rounds = 0 if arguments.max_shards is None else max(1, arguments.max_shards // shards_in_flight)
    # Each worker owns its own queue instance: the queue's lease re-enters for one worker identity, so
    # workers sharing an identity could both hold the same shard and run it twice.
    queues = [
        TeacherQueue(arguments.queue_root, arguments.teacher, worker_id=f"{default_worker_id()}-w{worker}")
        for worker in range(shards_in_flight)
    ]
    with ExitStack() as resources, ThreadPoolExecutor(max_workers=shards_in_flight) as pool:
        iris_telemetry.configure(FEEDER_TELEMETRY_SERVICE)
        resources.callback(telemetry.shutdown)
        if arguments.discard_receipt_root:
            resources.enter_context(record_discards(StoragePath(arguments.discard_receipt_root), diagnostics["root"]))
        if arguments.pi_bundle:
            directory = resources.enter_context(TemporaryDirectory(prefix="seed155-pi-"))
            preload_pi_bundle(StoragePath(arguments.pi_bundle), Path(directory))
        if arguments.opencode_bundle:
            directory = resources.enter_context(TemporaryDirectory(prefix="seed155-opencode-"))
            configure_opencode_bundle(StoragePath(arguments.opencode_bundle), Path(directory))
        if continuous:
            total = asyncio.run(
                run_continuous(
                    arguments,
                    teacher,
                    queues[0],
                    endpoint,
                    diagnostics,
                    covered_shards,
                    source_pins,
                    canonical_shards,
                    sandbox_demand,
                )
            )
        else:
            outcomes = [
                pool.submit(
                    run_worker,
                    arguments,
                    teacher,
                    queues[worker],
                    endpoint,
                    worker_widths[worker],
                    worker,
                    rounds,
                    diagnostics,
                    covered_shards,
                    source_pins,
                    canonical_shards,
                    sandbox_demand,
                )
                for worker in range(shards_in_flight)
            ]
            total = sum(outcome.result() for outcome in outcomes)
    logger.info("%s: finished %d shards across %d workers", arguments.teacher, total, shards_in_flight)


if __name__ == "__main__":
    main()
