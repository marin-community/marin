# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report every Daytona snapshot in the program's accounts, with the provider's own build-failure reason.

The 02a DATA org has snapshots stuck in a failed state, and a failed snapshot is what stops a
snapshot-mode launch: ``ensure_snapshot`` deletes and rebuilds a failed record twice and then gives
up. The provider records why a build failed in each record's ``error_reason``; this prints it per
account, with state, resources and last use, and never prints key material.

    uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --job-name daytona-snapshot-report \
      --cpu 2 --memory 8GB --disk 20GB --priority interactive --egress-policy egress_policy_cluster \
      --secret-behavior isolate --secret-ref secret/tasks/users/me/daytona \
      --secret-ref secret/tasks/users/me/rl --extra daytona --no-wait -- \
      uv run --no-sync python experiments/seed_rollouts/agentic/snapshot_report.py
"""

import asyncio
import json
from datetime import UTC, datetime

from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.snapshot import (
    FAILED_SNAPSHOT_STATES,
    classify_inventory,
    list_snapshots,
    snapshot_last_used,
)

ACCOUNTS = {"data": "DAYTONA_DATA_API_KEY", "rl": "DAYTONA_RL_API_KEY"}


async def report(account: str, key_env: str) -> dict:
    api_key = get_secret(key_env)
    if not api_key:
        return {"account": account, "present": False}
    connection = DaytonaConnection(api_key=api_key)
    async with connection.client_factory()() as client:
        snapshots = await list_snapshots(client)
    now = datetime.now(UTC)
    classes = classify_inventory(snapshots, now=now)
    rows = [
        {
            "name": snapshot.name,
            "state": str(snapshot.state),
            "class": classes[snapshot.name],
            "general": bool(snapshot.general),
            "cpu": snapshot.cpu,
            "memory": snapshot.memory,
            "disk": snapshot.disk,
            "last_used": snapshot_last_used(snapshot).isoformat() if snapshot_last_used(snapshot) else None,
            "error_reason": (snapshot.error_reason or "")[:600] or None,
        }
        for snapshot in snapshots
    ]
    failed = [
        row for row in rows if str(row["state"]).lower() in {str(state).lower() for state in FAILED_SNAPSHOT_STATES}
    ]
    return {
        "account": account,
        "total": len(rows),
        "by_class": {name: sum(1 for row in rows if row["class"] == name) for name in sorted(set(classes.values()))},
        "failed_count": len(failed),
        "failed": failed,
        "stale": [row for row in rows if row["class"] == "stale" and row["general"] is False],
    }


async def main() -> None:
    for account, key_env in ACCOUNTS.items():
        print(json.dumps(await report(account, key_env), sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
