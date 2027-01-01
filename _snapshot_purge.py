#!/usr/bin/env python3
"""In-region: reclaim idle, unreferenced Shellbox Daytona DATA snapshots.

Purges only snapshots named ``shellbox-*`` that are stale by the idle threshold, after enumerating
live-sandbox references (fails closed when that enumeration fails). Provider ``general`` snapshots
and any ``marin_shard_claimant`` name are never candidates.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta

from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.snapshot import (
    SNAPSHOT_PREFIX,
    classify_inventory,
    list_snapshots,
    purge_stale_snapshots,
    referenced_snapshots,
    snapshot_last_used,
)

PROTECTED_MARKERS = ("general", "marin_shard_claimant")


def _state(snapshot: object) -> str:
    state = getattr(snapshot, "state", None)
    return getattr(state, "value", str(state))


async def main() -> int:
    minimum_idle = timedelta(seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 3600)
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA])
    if not key:
        raise SystemExit("missing Daytona data key")
    client = DaytonaConnection(api_key=key).client_factory()()
    async with client:
        before = await list_snapshots(client)
        referenced = await referenced_snapshots(client)
        classes = classify_inventory(before, now=datetime.now(UTC), minimum_idle=minimum_idle)
        candidates = [
            snapshot
            for snapshot in before
            if snapshot.name.startswith(SNAPSHOT_PREFIX)
            and not any(marker in snapshot.name for marker in PROTECTED_MARKERS)
            and classes.get(snapshot.name) is not None
            and classes[snapshot.name].value == "stale"
            and snapshot.name not in referenced
        ]
        print(
            "SNAPSHOT_PURGE_PLAN "
            + json.dumps(
                {
                    "total": len(before),
                    "shellbox": sum(1 for s in before if s.name.startswith(SNAPSHOT_PREFIX)),
                    "by_state": dict(sorted(Counter(_state(s) for s in before).items())),
                    "referenced": len(referenced),
                    "candidates": len(candidates),
                    "candidate_names": sorted(s.name for s in candidates)[:200],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        report = await purge_stale_snapshots(client, minimum_idle=minimum_idle)
        after = await list_snapshots(client)
    deleted = [name for name in report.deleted if name.startswith(SNAPSHOT_PREFIX)]
    summary = {
        "deleted_total": len(report.deleted),
        "deleted_shellbox": len(deleted),
        "deleted_names": sorted(report.deleted)[:200],
        "kept_referenced": len(report.referenced),
        "kept_used_since": len(report.skipped),
        "unclassified": len(report.unclassified),
        "remaining": len(report.remaining),
        "after_total": len(after),
        "after_by_state": dict(sorted(Counter(_state(s) for s in after).items())),
        "after_shellbox": sum(1 for s in after if s.name.startswith(SNAPSHOT_PREFIX)),
        "after_oldest_last_use": min(
            (snapshot_last_used(s).isoformat() for s in after if snapshot_last_used(s) is not None), default=None
        ),
    }
    print("SNAPSHOT_PURGE " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
