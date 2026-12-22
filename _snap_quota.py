#!/usr/bin/env python3
"""Report the Daytona data account's snapshot inventory by cleanup class, in-region.

The quota refusal (`snapshot.create` 400, `retry_disposition: permanent`) only names a maximum, so a wave
that failed on it needs the account's owned count and free slots beside the failure.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import UTC, datetime

from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.snapshot import classify_inventory, list_snapshots

QUOTA = 100


def main() -> None:
    api_key = get_secret("DAYTONA_DATA_API_KEY")
    if not api_key:
        raise SystemExit("Missing Daytona credential: DAYTONA_DATA_API_KEY")

    async def inventory() -> list:
        client = DaytonaConnection(api_key=api_key).client_factory()()
        try:
            return await list_snapshots(client)
        finally:
            await client.close()

    snapshots = asyncio.run(inventory())
    classes = classify_inventory(snapshots, now=datetime.now(UTC))
    counts = Counter(classes.values())
    owned = sum(1 for classification in classes.values() if classification != "general")
    print(f"records={len(snapshots)} owned={owned} free_slots={max(0, QUOTA - owned)}", flush=True)
    for name in ("fresh", "stale", "unclassified", "general"):
        print(f"  {name}={counts.get(name, 0)}", flush=True)
    for snapshot in snapshots:
        if classes[snapshot.name] == "stale":
            print(f"  stale {snapshot.name} state={snapshot.state}", flush=True)


if __name__ == "__main__":
    main()
