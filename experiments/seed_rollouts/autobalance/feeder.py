# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the #155 shared teacher queues fed from one Interactive Iris CPU job."""

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from finelog.client.log_client import LogClient
from iris.client.client import IrisClient, iris_ctx
from iris.client.workload import JobStatus
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import JobName
from iris.resources.state import JobState
from iris.runtime import telemetry as iris_telemetry
from marin.rollouts.shard_queue import QueueEntry, TeacherQueue
from rigging import telemetry
from rigging.auth import cf_access_service_token_credentials
from rigging.credentials import ClientCredentials
from rigging.filesystem.distributed_lock import DistributedLease, create_lock, lease_refresh
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from rigging.telemetry.serialization import EventBody
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, DAYTONA_TARGET, Account, DaytonaConnection
from shellbox.backends.daytona.usage import SandboxProfile, account_usage, usage_report
from shellbox.backends.daytona.usage_cli import ACCOUNT_LIMITS

from experiments.seed_rollouts.agentic.queue_runner import should_skip, stop_marker
from experiments.seed_rollouts.agentic.runner import SANDBOX_CPUS, SANDBOX_DISK_MB, SANDBOX_MEMORY_MB
from experiments.seed_rollouts.autobalance.autoscaler import (
    DEFAULT_CONFIG,
    AliasLoad,
    TelemetrySnapshot,
    _log_server_url,
    probe_vllm,
)
from experiments.seed_rollouts.autobalance.queue_build import read_pool, select_rows
from experiments.seed_rollouts.launch_streams import queue_command

logger = logging.getLogger(__name__)
OWNER = "benfeuer"
CONTROLLER_CLUSTER = "cw-rno2a"
CONTROLLER_REGION = "RNO2A"
HUB = "https://iris.oa.dev"
HUBLOT_ROUTE = "/benfeuer/hublot-155/hublot-155"
HUBLOT_ROOT = "/benfeuer/hublot-155-main-overlay"
HANDOFF_188_FILE = "handoff-188.json"
ACCOUNTS = (Account.RL, Account.DATA)
PROFILE = SandboxProfile(SANDBOX_CPUS, SANDBOX_MEMORY_MB // 1024, SANDBOX_DISK_MB // 1024)
REFILL_HOURS = 3
HIGH_KV = 0.90
DISCARD_WINDOW = 30 * 60
CLAIMANT_WARMUP = 5 * 60
DISCARD_RUNNER = re.compile(r"Discarding offline Daytona sandbox=\S+ runner_id=(\S+)")
AUTH_ERRORS = {Code.UNAUTHENTICATED, Code.PERMISSION_DENIED}
ACTIVE_STATES = (JobState.PENDING, JobState.BUILDING, JobState.RUNNING)


class SubmissionUnconfirmed(RuntimeError):
    """Iris did not confirm the claimant, so reconcile it from the next job listing."""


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

    @property
    def prefix(self) -> str:
        return f"/{OWNER}/feeder-{self.name}-"


@dataclass(frozen=True)
class RateSample:
    refreshed_at: str
    indexed: dict[str, int]


@dataclass(frozen=True)
class StreamDecision:
    reason: str
    start: Account | None = None
    fence: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueRunway:
    queue: str
    sources: tuple[str, ...]
    unclaimed: int
    leased: int
    unclaimed_tasks: int
    rows_per_hour: float | None
    unclaimed_hours: float | None


def decide_streams(
    route: Route,
    load: AliasLoad | None,
    roots: tuple[str, ...],
    *,
    starting: bool,
    unclaimed_tasks: int,
    headroom: dict[Account, int],
    handed_off: bool,
    measured_running_per_worker: float | None = None,
) -> StreamDecision:
    """Make at most one load adjustment between observations, or drain a handed-off route."""
    if handed_off:
        return StreamDecision("handoff", fence=roots)
    if load is None:
        return StreamDecision("metrics_unavailable")
    if load.kv_cache_usage >= HIGH_KV or load.waiting > 0 or load.broker_queue > 0:
        return StreamDecision("serving_pressure", fence=roots[-1:] if not starting else ())
    if starting:
        return StreamDecision("claimant_starting")
    if unclaimed_tasks <= 0:
        return StreamDecision("queue_drained")
    target = measured_running_per_worker or route.running_per_worker
    spare = load.workers * target - load.running
    if spare < route.concurrency / 2:
        return StreamDecision("near_saturation")
    account = max(ACCOUNTS, key=headroom.__getitem__)
    if headroom[account] < route.concurrency:
        return StreamDecision("daytona_reserve")
    return StreamDecision("spare_serving_capacity", start=account)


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


async def daytona_headroom() -> dict[Account, int]:
    async def read(account: Account) -> tuple[Account, int]:
        connection = DaytonaConnection(api_key=require_secret(ACCOUNT_KEY_ENVS[account]))
        report = usage_report(await account_usage(connection, ACCOUNT_LIMITS[account]), PROFILE)
        return account, int(report["regions"][DAYTONA_TARGET]["additional_slots"] or 0)

    return dict(await asyncio.gather(*(read(account) for account in ACCOUNTS)))


def hublot_sample() -> RateSample | None:
    endpoints = iris_ctx().resolver.resolve(HUBLOT_ROUTE).endpoints
    for endpoint in endpoints:
        if endpoint.metadata.get("job_id") != HUBLOT_ROOT:
            continue
        result = httpx.get(endpoint.url.rstrip("/") + "/api/overview?mode=agentic", timeout=30)
        result.raise_for_status()
        payload = result.json()
        if refreshed_at := payload["refresh"]["last_refresh_at"]:
            return RateSample(refreshed_at, {row["teacher"]: row["indexed_rows"] for row in payload["teachers"]})
    return None


def offline_discards(log: LogClient, now: int) -> dict[str, float]:
    """Count offline discards per runner per hour over a bounded claimant-log window."""
    start = (now - DISCARD_WINDOW) * 1000
    rows = log.query(
        f"""
        SELECT DISTINCT "key", epoch_ms, data
        FROM "log"
        WHERE epoch_ms >= {start} AND epoch_ms < {now * 1000}
          AND ("key" LIKE '/{OWNER}/feeder-%' OR "key" LIKE '/{OWNER}/seed-roster-queue-%')
          AND data LIKE '%Discarding offline Daytona sandbox=%'
        """
    ).to_pylist()
    counts = Counter(match[1] for row in rows if (match := DISCARD_RUNNER.search(str(row["data"]))))
    return {runner: count * 3600 / DISCARD_WINDOW for runner, count in counts.items()}


def read_route_load(client: IrisClient, log: LogClient, route: Route, now: int, regional: bool) -> AliasLoad | None:
    registrations = client.list_endpoint_instances(route.endpoint)
    roots = {
        str(JobName.from_string(instance.task_id).root_job)
        for instance in registrations
        if instance.peer_id == route.cluster or regional
    }
    if not roots:
        return None
    series = TelemetrySnapshot(log, route.cluster, (), now * 1000).load_for_roots(roots, regional=regional)
    if series is not None or not regional:
        return series
    # Brokers expose vLLM's gauges on their worker registrations.
    addresses = [
        instance.address
        for instance in client.list_endpoints("/serve")
        if instance.task_id
        and str(JobName.from_string(instance.task_id).root_job) in roots
        and (instance.name == route.endpoint or instance.name.endswith("-auxiliary"))
    ]
    return probe_vllm(addresses)


def owned_jobs(jobs: list[JobStatus], route: Route) -> list[tuple[JobStatus, Account]]:
    """Recognize only top-level jobs using this route's feeder name and account suffix."""
    pattern = re.compile(re.escape(route.prefix) + r"(rl|data)-[0-9a-f]{12}")
    result = []
    for job in jobs:
        match = pattern.fullmatch(str(job.job_id))
        if match:
            result.append((job, Account(match[1])))
    return sorted(result, key=lambda pair: pair[0].submitted_at.epoch_ms() if pair[0].submitted_at else 0)


def start_stream(route: Route, account: Account, common: dict, sources: tuple[str, ...], handoff: str | None) -> str:
    name = route.prefix.removeprefix(f"/{OWNER}/") + f"{account}-{uuid4().hex[:12]}"
    command = queue_command(
        {
            **common,
            "name": name,
            "region": route.cluster,
            "endpoint": route.endpoint,
            "concurrency": route.concurrency,
            "sandbox_org": account,
            "only_sources": sources,
            "route_stop_marker": handoff,
            "max_shards": None,
            "extra_secret_refs": ("secret/tasks/users/me/evals",),
        },
        priority_band="interactive",
    )
    options = command.index("--target-cluster")
    command[options:options] = ["--user", OWNER]
    # This subprocess uses the mounted user-scoped service identity. Leave the
    # controller task's identity with its task-scoped S3 credential process.
    env = {key: value for key, value in os.environ.items() if not key.startswith("IRIS_")}
    env.pop("MARIN_CLUSTER_TOKEN", None)
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    root = f"/{OWNER}/{name}"
    if result.returncode != 0 or root not in result.stdout.splitlines():
        output = (result.stdout + result.stderr).lower()
        if any(word in output for word in ("unauthenticated", "permission_denied", "forbidden", "auth expired")):
            raise PermissionError("Iris claimant submission identity was rejected")
        raise SubmissionUnconfirmed(f"Iris did not confirm submission of {root} (exit {result.returncode})")
    return root


def record(directory: StoragePath, kind: str, data: dict, *, dry_run: bool) -> None:
    payload = {"time": datetime.now(UTC).isoformat(), **data}
    if not dry_run:
        path = directory / kind / f"{payload['time']}-{uuid4().hex}.json"
        path.parent.mkdirs()
        path.write_text(json.dumps(payload, sort_keys=True) + "\n")
        if kind == "actions":
            fields = {key: value for key, value in payload.items() if isinstance(value, str | int | float | bool)}
            telemetry.event("seed155_feeder_action", EventBody({**fields, "receipt_uri": str(path)}))
    print(json.dumps({"kind": kind, "dry_run": dry_run, **payload}, sort_keys=True), flush=True)


def run_pass(
    client: IrisClient,
    log: LogClient,
    config: dict,
    routes: tuple[Route, ...],
    directory: StoragePath,
    rate_window: list[RateSample],
    saturation: dict[str, float],
    *,
    dry_run: bool,
    regional: bool,
    lease: DistributedLease | None,
) -> None:
    now = int(time.time())
    if sample := hublot_sample():
        if not rate_window or sample.refreshed_at != rate_window[-1].refreshed_at:
            rate_window[:] = [*rate_window[-1:], sample]
    rates = rate_between(*rate_window) if len(rate_window) == 2 else {}
    headroom = asyncio.run(daytona_headroom())
    available = headroom.copy()
    discards = offline_discards(log, now)
    queue_root = config["queue_root"]
    feeder = config["feeder"]
    out_root = feeder["out_root"]
    coverage_uri = feeder["coverage_receipt"]
    coverage = json.loads(StoragePath(coverage_uri).read_text())
    active_jobs = [job for state in ACTIVE_STATES for job in client.list_jobs(prefix=f"/{OWNER}/feeder-", state=state)]
    all_routes = (Route(**entry) for entry in feeder["routes"])
    jobs = {route: owned_jobs(active_jobs, route) for route in all_routes}
    handoff_marker = directory / HANDOFF_188_FILE
    handed_off = {route for route in routes if route.handoff} if handoff_marker.exists() else set()
    queue_reports: dict[str, QueueRunway] = {}
    for teacher in dict.fromkeys(route.teacher for route in routes):
        entry = feeder["queues"][teacher]
        queue = TeacherQueue(queue_root, entry["queue"])
        if not queue.has_plan():
            logger.warning("Teacher %s has no published queue", teacher)
            continue
        proof = coverage[queue.teacher]
        if queue.plan.digest != proof["digest"]:
            raise ValueError(f"Coverage receipt does not match the active base queue for {teacher}")
        covered = frozenset(proof["covered_shards"])
        backlog = tuple(ApprovedManifest(**item) for item in entry["backlog"])
        published = {plan.release: plan.source for plan in queue.appended_plans()}
        sources = (*entry["sources"], *(item.source for item in backlog if published.get(item.release) == item.manifest))

        def eligible(row: QueueEntry, accepted=sources, fully_covered=covered) -> bool:
            return row.shard_id not in fully_covered and row.row.get("source") in accepted and not should_skip(row.row)

        queue_report = queue.report(eligible=eligible)
        rate = rates.get(queue.teacher)
        refill = next_refill(backlog, set(published), queue_report.unclaimed_tasks, rate)
        if refill is not None and any(route.teacher == teacher and route not in handed_off for route in routes):
            publish = {"action": "publish", "teacher": teacher, **asdict(refill)}
            if not dry_run:
                rows, _ = select_rows(
                    [
                        row
                        for row in read_pool(refill.manifest, queue.teacher)
                        if row["source"] == refill.source and not should_skip(row)
                    ],
                    finished=set(),
                    started=set(),
                    reserved=set(),
                )
                if lease is not None:
                    lease.refresh()
                publish["receipt"] = asdict(queue.append(rows, release=refill.release, source=refill.manifest))
            record(directory, "actions", publish, dry_run=dry_run)
        hours = queue_report.unclaimed_tasks / rate if rate else None
        queue_reports[teacher] = QueueRunway(
            queue.teacher,
            sources,
            queue_report.unclaimed,
            queue_report.claimed,
            queue_report.unclaimed_tasks,
            rate,
            0.0 if queue_report.unclaimed_tasks == 0 else hours,
        )

    # Inventory counts allocated sandboxes. Reserve each still-live feeder's full
    # allowance too, covering pending starts and sandboxes between episodes.
    for route, active in jobs.items():
        for _, account in active:
            available[account] = max(0, available[account] - route.concurrency)

    route_reports = []
    for route in routes:
        queue_state = queue_reports.get(route.teacher)
        load = read_route_load(client, log, route, now, regional)
        if load is not None and load.waiting > 0 and load.running > 0:
            saturation[route.name] = load.running / load.workers
        active = jobs[route]
        unfenced = [job for job, _ in active if not stop_marker(out_root, str(job.job_id)).exists()]
        starting = len(active) != len(unfenced) or any(
            job.state is not JobState.RUNNING
            or job.started_at is None
            or now * 1000 - job.started_at.epoch_ms() < CLAIMANT_WARMUP * 1000
            for job in unfenced
        )
        decision = decide_streams(
            route,
            load,
            tuple(str(job.job_id) for job in unfenced),
            starting=starting,
            unclaimed_tasks=queue_state.unclaimed_tasks if queue_state else 0,
            headroom=available,
            handed_off=route in handed_off,
            measured_running_per_worker=saturation.get(route.name),
        )
        for root in decision.fence:
            if not dry_run:
                if lease is not None:
                    lease.refresh()
                marker = stop_marker(out_root, root)
                marker.parent.mkdirs()
                marker.write_text(decision.reason + "\n")
            record(
                directory,
                "actions",
                {"action": "fence", "root": root, "route": route.name, "reason": decision.reason},
                dry_run=dry_run,
            )
        if decision.start is not None and queue_state is not None:
            account = decision.start
            available[account] -= route.concurrency
            action = {"action": "launch", "route": route.name, "account": account, "reason": decision.reason}
            if not dry_run:
                if lease is not None:
                    lease.refresh()
                try:
                    action["root"] = start_stream(
                        route,
                        account,
                        {
                            "queue_root": queue_root,
                            "teacher": queue_state.queue,
                            "out_root": out_root,
                            "coverage_receipt": coverage_uri,
                        },
                        queue_state.sources,
                        str(handoff_marker) if route.handoff else None,
                    )
                except SubmissionUnconfirmed as error:
                    logger.warning("%s", error)
                    decision = StreamDecision("submission_unconfirmed")
            if decision.start is not None:
                record(directory, "actions", action, dry_run=dry_run)
        route_reports.append(
            {
                "name": route.name,
                "teacher": route.teacher,
                "cluster": route.cluster,
                "endpoint": route.endpoint,
                "streams": len(unfenced),
                "draining": len(active) - len(unfenced),
                "decision": asdict(decision),
                "load": asdict(load) if load else None,
                "target_running_per_worker": saturation.get(route.name, route.running_per_worker),
            }
        )
    record(
        directory,
        "passes",
        {
            "daytona_headroom": headroom,
            "daytona_remaining_budget": available,
            "daytona_offline_discards_per_hour": discards,
            "daytona_runner_exclusion": "unsupported",
            "teachers": {teacher: asdict(report) for teacher, report in queue_reports.items()},
            "routes": route_reports,
            "hublot": [asdict(point) for point in rate_window],
        },
        dry_run=dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--teacher", action="append", help="Limit ownership to agreed teacher nicknames.")
    parser.add_argument("--interval", type=float, default=180)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--handoff-188", action="store_true", help="Record the coordinator's #188 handoff signal.")
    parser.add_argument("--hublot-checkpoint", type=Path, help="Seed rates from a lead checkpoint's end snapshot.")
    parser.add_argument("--regional-only", action="store_true", help="Use local route telemetry for an RNO2A dry run.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.interval <= 0 or (args.regional_only and not args.dry_run):
        parser.error("Use a positive interval; regional-only is for dry runs.")
    config = json.loads(args.config.read_text())
    routes = tuple(
        Route(**row) for row in config["feeder"]["routes"] if not args.teacher or row["teacher"] in args.teacher
    )
    if not routes or (args.teacher and set(args.teacher) - {route.teacher for route in routes}):
        parser.error("Unknown feeder teacher selection")
    job = get_job_info()
    if job is None or job.worker_region != CONTROLLER_REGION:
        parser.error(f"Run this feeder inside an Iris task on {CONTROLLER_REGION}")
    configure_coreweave_s3()
    iris_telemetry.configure("seed155-feeder")
    directory = StoragePath(config["log_root"]) / "feeder"
    if args.handoff_188:
        if args.dry_run or args.teacher:
            parser.error("Run the fleet-wide handoff separately from the dry run or teacher selection")
        marker = directory / HANDOFF_188_FILE
        if not marker.exists():
            action = {"action": "handoff_188", "routes": [route.name for route in routes if route.handoff]}
            marker.parent.mkdirs()
            marker.write_text(json.dumps(action) + "\n")
            record(directory, "actions", action, dry_run=False)
            telemetry.shutdown()
        return
    if args.regional_only:
        client = iris_ctx().client
        log = LogClient.connect(_log_server_url(client))
        routes = tuple(route for route in routes if route.cluster == CONTROLLER_CLUSTER)
    else:
        token = cf_access_service_token_credentials()
        if token is None:
            raise PermissionError("Feeder requires a mounted headless Iris submitter identity")
        credentials = ClientCredentials(cf_access_service_token=token)
        client = IrisClient.remote(HUB, credentials=credentials)
        log = LogClient.connect(f"{HUB}/proxy/system.log-server/", interceptors=credentials.interceptors())

    def loop(lease: DistributedLease | None) -> None:
        rate_window: list[RateSample] = []
        if args.hublot_checkpoint:
            checkpoint = json.loads(args.hublot_checkpoint.read_text())["end"]
            rate_window.append(
                RateSample(
                    checkpoint["refresh"],
                    {teacher: counts["indexed"] for teacher, counts in checkpoint["teachers"].items()},
                )
            )
        saturation: dict[str, float] = {}
        while True:
            try:
                run_pass(
                    client,
                    log,
                    config,
                    routes,
                    directory,
                    rate_window,
                    saturation,
                    dry_run=args.dry_run,
                    regional=args.regional_only,
                    lease=lease,
                )
            except ConnectError as error:
                if error.code in AUTH_ERRORS or args.once:
                    raise
                logger.warning("Feeder Iris/Finelog request failed (%s)", error.code)
            except httpx.TransportError:
                if args.once:
                    raise
                logger.warning("Feeder could not reach Hublot")
            if args.once:
                return
            time.sleep(args.interval)

    try:
        if args.dry_run:
            loop(None)
        else:
            lease = create_lock(str(directory / "controller.json"))
            if not lease.try_acquire():
                raise RuntimeError("A feeder already owns the fleet")
            try:
                with lease_refresh(lease):
                    loop(lease)
            finally:
                lease.release()
    finally:
        log.close()
        telemetry.shutdown()


if __name__ == "__main__":
    main()
