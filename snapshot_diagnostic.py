"""COORD-0910: DAYTONA DATA snapshot diagnostic + reclaim, with pagination cross-check and attribution."""

import asyncio
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

from rigging.secrets import get_secret

from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.snapshot import SNAPSHOT_PAGE_SIZE, SNAPSHOT_PREFIX, snapshot_last_used

MAX_IDLE = timedelta(hours=1)


def _state(snapshot: object) -> str:
    state = getattr(snapshot, "state", None)
    return getattr(state, "value", str(state))


def _resources(snapshot: object) -> str:
    resources = getattr(snapshot, "resources", None)
    if resources is None:
        return "unknown"
    cpu = getattr(resources, "cpu", None)
    memory = getattr(resources, "memory", None)
    disk = getattr(resources, "disk", None)
    return f"{cpu}cpu/{memory}GiB/{disk}GiB"


async def _paged_inventory(client: object) -> tuple[list[object], dict[str, object]]:
    """Read every page, and record what the provider says about the page count for a cross-check."""
    collected: list[object] = []
    pages = 0
    first_total_pages = None
    while True:
        pages += 1
        result = await client.snapshot.list(page=pages, limit=SNAPSHOT_PAGE_SIZE)
        first_total_pages = first_total_pages if first_total_pages is not None else result.total_pages
        collected.extend(result.items)
        if not result.items or pages >= max(result.total_pages, 1):
            break
    return collected, {"pages_read": pages, "reported_total_pages": first_total_pages}


async def main() -> None:
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA])
    if not key:
        raise SystemExit("missing Daytona data key")
    client = DaytonaConnection(api_key=key).client_factory()()
    async with client:
        before, pagination = await _paged_inventory(client)
        referenced = {sandbox.snapshot async for sandbox in client.list() if sandbox.snapshot}
        now = datetime.now(UTC)

        targets = [
            s
            for s in before
            if s.name.startswith(SNAPSHOT_PREFIX)
            and not getattr(s, "general", False)
            and s.name not in referenced
            and (
                _state(s) != "active"
                or ((used := snapshot_last_used(s)) is not None and now - used > MAX_IDLE)
            )
        ]
        deleted: list[str] = []
        failed: list[str] = []
        for snapshot in targets:
            try:
                await client.snapshot.delete(snapshot)
                deleted.append(snapshot.name)
            except Exception as error:  # noqa: BLE001 - one failed delete must not stop the sweep
                failed.append(f"{snapshot.name}:{type(error).__name__}")
        after, _ = await _paged_inventory(client)

    def breakdown(snapshots: list[object]) -> dict[str, int]:
        return dict(sorted(Counter(_state(s) for s in snapshots).items()))

    def shellbox_recent(snapshots: list[object]) -> dict[str, object]:
        by_signature: dict[str, list[str]] = defaultdict(list)
        for snapshot in snapshots:
            if not snapshot.name.startswith(SNAPSHOT_PREFIX) or getattr(snapshot, "general", False):
                continue
            used = snapshot_last_used(snapshot)
            if used is not None and now - used <= MAX_IDLE:
                by_signature[_resources(snapshot)].append(snapshot.name)
        return {signature: len(names) for signature, names in sorted(by_signature.items())}

    report = {
        "observed_at": now.isoformat(),
        "pagination": pagination,
        "before_total": len(before),
        "before_by_state": breakdown(before),
        "before_general": sum(1 for s in before if getattr(s, "general", False)),
        "before_shellbox": sum(1 for s in before if s.name.startswith(SNAPSHOT_PREFIX)),
        "referenced": len(referenced),
        "targets": len(targets),
        "targets_by_state": dict(sorted(Counter(_state(s) for s in targets).items())),
        "deleted": sorted(deleted),
        "failed": sorted(failed),
        "after_total": len(after),
        "after_by_state": breakdown(after),
        "after_shellbox": sum(1 for s in after if s.name.startswith(SNAPSHOT_PREFIX)),
        "recent_shellbox_by_resource_signature": shellbox_recent(after),
        "older_shellbox_remaining": sum(
            1
            for s in after
            if s.name.startswith(SNAPSHOT_PREFIX)
            and not getattr(s, "general", False)
            and (
                (used := snapshot_last_used(s)) is None
                or (now - used) > MAX_IDLE
            )
        ),
    }
    print("SNAPSHOT_DIAGNOSTIC " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
