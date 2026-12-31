"""COORD-0308: delete failed-build (ERROR-state) shellbox snapshots and report every state's count."""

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
        before = await list_snapshots(client)
        error_shellbox = [s for s in before if s.name.startswith(SNAPSHOT_PREFIX) and _state(s) == "error"]
        deleted: list[str] = []
        for snapshot in error_shellbox:
            try:
                await client.snapshot.delete(snapshot)
                deleted.append(snapshot.name)
            except Exception as error:  # noqa: BLE001 - report one failed delete, keep the sweep going
                print(f"DELETE_FAILED {snapshot.name} {type(error).__name__}: {error}", flush=True)
        after = await list_snapshots(client)

    def breakdown(snapshots: list[object]) -> dict[str, int]:
        return dict(sorted(Counter(_state(s) for s in snapshots).items()))

    report = {
        "before_total": len(before),
        "before_by_state": breakdown(before),
        "error_shellbox_found": len(error_shellbox),
        "deleted": sorted(deleted),
        "after_total": len(after),
        "after_by_state": breakdown(after),
        "after_shellbox_named": sum(1 for s in after if s.name.startswith(SNAPSHOT_PREFIX)),
        "after_remaining_errors": sorted(s.name for s in after if _state(s) == "error")[:40],
    }
    print("SNAPSHOT_ERROR_SWEEP " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
