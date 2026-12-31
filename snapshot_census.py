"""Read-only census of the Daytona DATA account's snapshots: total, states, references."""

import asyncio
import json
from collections import Counter

from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.snapshot import SNAPSHOT_PREFIX, list_snapshots


def _state(snapshot: object) -> str:
    state = getattr(snapshot, "state", None)
    return getattr(state, "value", str(state))


async def main() -> None:
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA])
    if not key:
        raise SystemExit("missing Daytona data key")
    client = DaytonaConnection(api_key=key).client_factory()()
    async with client:
        snapshots = await list_snapshots(client)
        referenced = {sandbox.snapshot async for sandbox in client.list() if sandbox.snapshot}

    report = {
        "total": len(snapshots),
        "by_state": dict(sorted(Counter(_state(s) for s in snapshots).items())),
        "provider_general": sum(1 for s in snapshots if getattr(s, "general", False)),
        "shellbox_named": sum(1 for s in snapshots if s.name.startswith(SNAPSHOT_PREFIX)),
        "referenced_by_sandboxes": len(referenced),
        "below_gate": len(snapshots) < 90,
    }
    print("SNAPSHOT_CENSUS " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
