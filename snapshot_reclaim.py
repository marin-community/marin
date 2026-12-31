"""COORD-0705: reclaim DATA snapshots across all states, sparing referenced and provider-owned ones."""

import asyncio
import json
from collections import Counter
from datetime import UTC, datetime, timedelta

from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.snapshot import SNAPSHOT_PREFIX, list_snapshots, snapshot_last_used

MAX_IDLE = timedelta(hours=1)


def _state(snapshot: object) -> str:
    state = getattr(snapshot, "state", None)
    return getattr(state, "value", str(state))


def _breakdown(snapshots: list[object]) -> dict[str, int]:
    return dict(sorted(Counter(_state(s) for s in snapshots).items()))


def _reclaimable(snapshot: object, *, referenced: set[str], now: datetime) -> bool:
    if not snapshot.name.startswith(SNAPSHOT_PREFIX) or snapshot.name in referenced:
        return False
    if getattr(snapshot, "general", False):
        return False
    if _state(snapshot) != "active":
        return True
    used = snapshot_last_used(snapshot)
    return used is not None and now - used > MAX_IDLE


async def main() -> None:
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA])
    if not key:
        raise SystemExit("missing Daytona data key")
    client = DaytonaConnection(api_key=key).client_factory()()
    async with client:
        before = await list_snapshots(client)
        referenced = {sandbox.snapshot async for sandbox in client.list() if sandbox.snapshot}
        now = datetime.now(UTC)
        targets = [s for s in before if _reclaimable(s, referenced=referenced, now=now)]
        deleted: list[str] = []
        failed: list[str] = []
        for snapshot in targets:
            try:
                await client.snapshot.delete(snapshot)
                deleted.append(snapshot.name)
            except Exception as error:  # noqa: BLE001 - one failed delete must not stop the sweep
                failed.append(f"{snapshot.name}:{type(error).__name__}")
        after = await list_snapshots(client)

    report = {
        "before_total": len(before),
        "before_by_state": _breakdown(before),
        "referenced_snapshots": len(referenced),
        "provider_general": sum(1 for s in before if getattr(s, "general", False)),
        "targets": len(targets),
        "deleted": sorted(deleted),
        "failed": sorted(failed),
        "after_total": len(after),
        "after_by_state": _breakdown(after),
        "after_reclaimable": len([s for s in after if _reclaimable(s, referenced=referenced, now=now)]),
    }
    print("SNAPSHOT_RECLAIM " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
