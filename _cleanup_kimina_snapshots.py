#!/usr/bin/env python3
"""Delete the Daytona DATA snapshots this lane created for the Kimina image.

Only names derived from the pinned Kimina rollout image and the profiling resource grid are
eligible; preexisting snapshots and any referenced snapshot are kept. Prints snapshot names only.
"""

from __future__ import annotations

import asyncio
import json
import os

from daytona import Resources
from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.snapshot import SnapshotRequest, list_snapshots, referenced_snapshots
from shellbox.image import RegistryImage

IMAGE = "ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb"
PREEXISTING = {"shellbox-d0520882711c1a3f702a2e4ee1be794236b297e0"}
GRID = ((1, 2, 2), (1, 2, 4), (2, 4, 4), (2, 4, 10), (4, 8, 10))


def eligible_names() -> set[str]:
    source = RegistryImage(IMAGE)
    return {
        SnapshotRequest(source=source, resources=Resources(cpu=cpu, memory=mem, disk=disk, gpu=None)).name
        for cpu, mem, disk in GRID
    }


async def main() -> None:
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA]) or os.environ.get(ACCOUNT_KEY_ENVS[Account.DATA], "")
    if not key:
        raise SystemExit("missing Daytona data key")
    eligible = eligible_names() - PREEXISTING
    client = DaytonaConnection(api_key=key).client_factory()()
    async with client:
        snapshots = await list_snapshots(client)
        referenced = await referenced_snapshots(client)
        present = {s.name: s for s in snapshots if s.name in eligible}
        deleted = []
        kept_referenced = [name for name in present if name in referenced]
        for name, snapshot in sorted(present.items()):
            if name in referenced:
                continue
            await client.snapshot.delete(snapshot)
            deleted.append(name)
    print(
        "KIMINA_SNAPSHOT_CLEANUP "
        + json.dumps(
            {
                "eligible_count": len(eligible),
                "present": sorted(present),
                "kept_referenced": sorted(kept_referenced),
                "deleted": sorted(deleted),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
