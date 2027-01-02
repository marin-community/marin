#!/usr/bin/env python3
"""In-region: inventory the Daytona DATA account's snapshots, with sandbox references.

Lists every snapshot's name, state, resources and age, and marks which names live sandboxes still
reference. Read-only: deletes nothing.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import UTC, datetime

from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.snapshot import SNAPSHOT_PREFIX, list_snapshots, referenced_snapshots


def _state(snapshot: object) -> str:
    state = getattr(snapshot, "state", None)
    return getattr(state, "value", str(state))


def _created(snapshot: object) -> str | None:
    for attr in ("created_at", "updated_at", "last_used_at"):
        value = getattr(snapshot, attr, None)
        if isinstance(value, datetime):
            return value.astimezone(UTC).isoformat()
    return None


async def main() -> None:
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA])
    if not key:
        raise SystemExit("missing Daytona data key")
    client = DaytonaConnection(api_key=key).client_factory()()
    async with client:
        snapshots = await list_snapshots(client)
        referenced = await referenced_snapshots(client)
        sandboxes = [sandbox async for sandbox in client.list()]
    shellbox = [snapshot for snapshot in snapshots if snapshot.name.startswith(SNAPSHOT_PREFIX)]
    report = {
        "total": len(snapshots),
        "shellbox_named": len(shellbox),
        "by_state": dict(sorted(Counter(_state(s) for s in snapshots).items())),
        "shellbox_by_state": dict(sorted(Counter(_state(s) for s in shellbox).items())),
        "referenced_count": len(referenced),
        "sandboxes": len(sandboxes),
        "shellbox_referenced": sorted(name for name in referenced if name.startswith(SNAPSHOT_PREFIX)),
    }
    print("SNAPSHOT_INVENTORY " + json.dumps(report, sort_keys=True), flush=True)
    for snapshot in sorted(shellbox, key=lambda s: s.name):
        print(
            f"[snap] {snapshot.name} state={_state(snapshot)} created={_created(snapshot)} "
            f"cpus={getattr(snapshot, 'cpu', '?')} mem={getattr(snapshot, 'memory', '?')} "
            f"disk={getattr(snapshot, 'disk', '?')} referenced={snapshot.name in referenced}",
            flush=True,
        )
    for snapshot in sorted(snapshots, key=lambda s: s.name):
        if not snapshot.name.startswith(SNAPSHOT_PREFIX):
            print(f"[other] {snapshot.name} state={_state(snapshot)} referenced={snapshot.name in referenced}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
