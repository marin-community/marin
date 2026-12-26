# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inventory or delete idle sandboxes in explicitly selected Daytona accounts."""

import argparse
import asyncio
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TextIO

from daytona import AsyncDaytona, AsyncSandbox, DaytonaError
from rigging.secrets import get_secret

from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, DaytonaConnection
from shellbox.backends.daytona.inventory import inventory_sandboxes
from shellbox.backends.daytona.stale import (
    OWNING_JOB_LABEL,
    DeletionState,
    JobLiveness,
    JobMonitor,
    SandboxActivity,
    SandboxDecision,
    select_idle_sandboxes,
)

REQUEST_TIMEOUT = 60
DELETE_INTERVAL = 1.0
DEFAULT_THRESHOLD_MINUTES = 60


@dataclass(frozen=True)
class PurgeCounts:
    deleted: int
    skipped: int
    errors: int


def _activity(sandbox: AsyncSandbox) -> SandboxActivity:
    state = sandbox.state.value if sandbox.state else ""
    deletion_state = DeletionState.NOT_DELETING
    if state in (DeletionState.DESTROYING, DeletionState.DESTROYED):
        deletion_state = DeletionState(state)
    owning_job = (sandbox.labels or {}).get(OWNING_JOB_LABEL)
    return SandboxActivity(
        sandbox.id,
        sandbox.last_activity_at,
        sandbox.updated_at,
        deletion_state,
        owning_job if isinstance(owning_job, str) and owning_job else None,
    )


def job_monitor(cluster: str | None, controller_url: str | None) -> JobMonitor:
    """Report whether a sandbox's owning Iris job still runs, reading the controller the job ran on."""
    # Iris is an optional Shellbox dependency; only a purge that checks owning jobs needs it.
    from connectrpc.code import Code  # noqa: PLC0415
    from connectrpc.errors import ConnectError  # noqa: PLC0415
    from iris.cli.connect import connect_controller  # noqa: PLC0415
    from iris.client.client import IrisClient  # noqa: PLC0415
    from iris.cluster.types import JobName  # noqa: PLC0415
    from iris.resources.state import TERMINAL_JOB_STATES, JobState  # noqa: PLC0415

    endpoint = connect_controller(cluster_name=cluster, controller_url=controller_url)
    client = IrisClient.remote(endpoint.url, workspace=None, credentials=endpoint.credentials)
    known: dict[str, JobLiveness] = {}

    def monitor(job: str) -> JobLiveness:
        if job in known:
            return known[job]
        try:
            state = client.job_state(JobName.from_wire(job))
        except ConnectError as error:
            # A job the controller no longer knows has ended; any other refusal leaves it undecided.
            decided = JobLiveness.ENDED if error.code is Code.NOT_FOUND else JobLiveness.UNKNOWN
        else:
            if state in TERMINAL_JOB_STATES:
                decided = JobLiveness.ENDED
            elif state is JobState.UNSPECIFIED:
                decided = JobLiveness.UNKNOWN
            else:
                decided = JobLiveness.RUNNING
        known[job] = decided
        return decided

    return monitor


def _record(ledger: TextIO, account: str, decision: SandboxDecision, outcome: str) -> None:
    ledger.write(
        json.dumps(
            {
                "account": account,
                **asdict(decision),
                "last_used_at": decision.last_used_at.isoformat() if decision.last_used_at else None,
                "recorded_at": datetime.now(UTC).isoformat(),
                "outcome": outcome,
            }
        )
        + "\n"
    )
    ledger.flush()
    os.fsync(ledger.fileno())


async def _delete_candidates(
    client: AsyncDaytona,
    account: str,
    candidates: tuple[SandboxDecision, ...],
    minimum_idle: timedelta,
    ledger: TextIO,
    job_monitor: JobMonitor | None,
) -> PurgeCounts:
    """Recheck candidate IDs and return confirmed deletions, skips and errors."""
    deleted = skipped = errors = 0
    for decision in candidates:
        # Throttle rechecks and deletions together; no bursts within an org.
        await asyncio.sleep(DELETE_INTERVAL)
        try:
            sandbox = await client.get(decision.id, request_timeout=REQUEST_TIMEOUT)
            if sandbox.id != decision.id:
                raise DaytonaError("Daytona returned a different sandbox ID")
            rechecked = select_idle_sandboxes(
                [_activity(sandbox)], now=datetime.now(UTC), minimum_idle=minimum_idle, job_monitor=job_monitor
            )
            if not rechecked.candidates:
                skipped += 1
                _record(ledger, account, rechecked.skipped[0], "skipped on recheck")
                continue
            decision = rechecked.candidates[0]
            _record(ledger, account, decision, "delete requested")
            await sandbox.delete(timeout=REQUEST_TIMEOUT, wait=True)
        except DaytonaError as error:
            errors += 1
            # Provider exception messages can contain credential-bearing URLs.
            outcome = f"error: {type(error).__name__}"
            _record(ledger, account, decision, outcome)
            print(f"  {decision.id}: {outcome}", flush=True)
            continue
        _record(ledger, account, decision, "deleted")
        deleted += 1
        if deleted % 50 == 0:
            print(f"{account}: deleted={deleted} errors={errors}", flush=True)
    return PurgeCounts(deleted, skipped, errors)


async def _account_error_count(
    account: str,
    connection: DaytonaConnection,
    minimum_idle: timedelta,
    ledger: TextIO | None,
    job_monitor: JobMonitor | None,
) -> int:
    """Report one account, optionally purge idle IDs, and return its error count."""
    async with connection.client_factory()() as client:
        sandboxes = await inventory_sandboxes(client)
        selection = select_idle_sandboxes(
            map(_activity, sandboxes), now=datetime.now(UTC), minimum_idle=minimum_idle, job_monitor=job_monitor
        )
        print(
            f"{account}: total={len(sandboxes)} idle_candidates={len(selection.candidates)} "
            f"skipped={len(selection.skipped)}",
            flush=True,
        )
        for reason, count in Counter(row.reason for row in selection.skipped).items():
            print(f"  skipped={count}: {reason}", flush=True)
        if ledger is None:
            for row in selection.candidates:
                print(f"  candidate {row.id}: {row.reason}, last_used_at={row.last_used_at}", flush=True)
            return 0
        counts = await _delete_candidates(client, account, selection.candidates, minimum_idle, ledger, job_monitor)
        print(
            f"{account}: deleted={counts.deleted} skipped={len(selection.skipped) + counts.skipped} "
            f"errors={counts.errors}",
            flush=True,
        )
        return counts.errors


async def _run(arguments: argparse.Namespace, ledger: TextIO | None) -> int:
    accounts = ACCOUNT_KEY_ENVS.items() if arguments.all else ((arguments.api_key_env, arguments.api_key_env),)
    monitor = None
    if arguments.iris_cluster is not None or arguments.iris_controller is not None:
        monitor = job_monitor(arguments.iris_cluster, arguments.iris_controller)
    errors = 0
    for account, name in accounts:
        api_key = get_secret(name)
        if not api_key:
            print(f"{account}: error: missing {name}", flush=True)
            errors += 1
            continue
        connection = DaytonaConnection(api_key=api_key)
        try:
            errors += await _account_error_count(
                account, connection, timedelta(minutes=arguments.threshold), ledger, monitor
            )
        except DaytonaError as error:
            print(f"{account}: inventory error: {type(error).__name__}", flush=True)
            errors += 1
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Purge idle sandboxes account-wide, including those created outside Shellbox; dry-run by default."
    )
    account = parser.add_mutually_exclusive_group(required=True)
    account.add_argument(
        "--all", action="store_true", help="Select eval, rl and data via their dedicated API key variables."
    )
    account.add_argument("--api-key-env", help="Environment variable holding the selected account's API key.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Report candidates without deletion (default).")
    mode.add_argument("--delete", action="store_true", help="Delete idle sandbox IDs after an activity recheck.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD_MINUTES,
        help=f"Minimum idle time in minutes (default: {DEFAULT_THRESHOLD_MINUTES}).",
    )
    parser.add_argument("--ledger", type=Path, help="Append-only JSONL ledger; required with --delete.")
    controller = parser.add_mutually_exclusive_group()
    controller.add_argument(
        "--iris-cluster",
        help="Reclaim sandboxes whose owning job ended; name the hub that submitted those jobs.",
    )
    controller.add_argument(
        "--iris-controller",
        help="Reclaim sandboxes whose owning job ended; name the controller that submitted those jobs.",
    )
    arguments = parser.parse_args()
    if not math.isfinite(arguments.threshold) or arguments.threshold <= 0:
        parser.error("--threshold must be finite and positive")
    if arguments.delete and arguments.ledger is None:
        parser.error("--delete requires --ledger")
    if arguments.ledger is not None and not arguments.delete:
        parser.error("--ledger requires --delete")
    if arguments.delete:
        with arguments.ledger.open("a", encoding="utf-8") as ledger:
            errors = asyncio.run(_run(arguments, ledger))
        print(f"ledger: {arguments.ledger}")
    else:
        errors = asyncio.run(_run(arguments, None))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
