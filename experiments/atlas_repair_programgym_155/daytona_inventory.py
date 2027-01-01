# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Status-only inventory of the Daytona account's snapshots and live sandboxes; it creates nothing.

The re-ingest builds one sandbox image per distinct ProgramGym environment (33) and runs Stage 6 and
the environment-profiling sample in Daytona sandboxes, so the lane has to measure the account's
snapshot quota before it starts and again when it finishes.
"""

import asyncio
import collections
import json

from daytona import AsyncDaytona, DaytonaConfig
from rigging.secrets import require_secret
from shellbox.backends.daytona.snapshot import list_snapshots


async def main() -> None:
    client = AsyncDaytona(DaytonaConfig(api_key=require_secret("DAYTONA_DATA_API_KEY")))
    try:
        sandboxes = [item async for item in client.list()]
        snapshots = await list_snapshots(client)
    finally:
        await client.close()
    states = collections.Counter(str(getattr(sandbox, "state", "unknown")) for sandbox in sandboxes)
    snapshot_states = collections.Counter(str(getattr(item, "state", "unknown")) for item in snapshots)
    ours = [item.name for item in snapshots if "shellbox" in str(getattr(item, "name", ""))]
    print(f"DAYTONA_SANDBOXES total={len(sandboxes)} states={json.dumps(dict(states), sort_keys=True)}", flush=True)
    print(
        f"DAYTONA_SNAPSHOTS total={len(snapshots)} states={json.dumps(dict(snapshot_states), sort_keys=True)} "
        f"shellbox_named={len(ours)}",
        flush=True,
    )
    for item in snapshots:
        print(
            f"SNAPSHOT {getattr(item, 'name', '?')} state={getattr(item, 'state', '?')} "
            f"created={getattr(item, 'created_at', '?')}",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
