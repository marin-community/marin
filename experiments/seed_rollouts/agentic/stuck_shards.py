# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count shards a root has held past an hour without finishing, per root-hour of observation."""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

IRIS = ("uv", "run", "--no-sync", "iris", "--cluster=marin")
PREFIX = "/benfeuer/seed-roster-queue-v1"
STUCK_AFTER = timedelta(minutes=60)


def stamp(line: str) -> datetime | None:
    match = re.match(r"^\[(\d\d):(\d\d):(\d\d)\]", line)
    if match is None:
        return None
    hour, minute, second = (int(part) for part in match.groups())
    now = datetime.now(UTC)
    moment = now.replace(hour=hour, minute=minute, second=second, microsecond=0)
    return moment if moment <= now else moment - timedelta(days=1)


def probe(root: str) -> dict:
    logs = subprocess.run([*IRIS, "job", "logs", root], capture_output=True, text=True).stdout
    claimed: dict[str, datetime] = {}
    done: set[str] = set()
    first: datetime | None = None
    for line in logs.splitlines():
        moment = stamp(line)
        if moment is None:
            continue
        first = moment if first is None else min(first, moment)
        claim = re.search(r"worker \d+ claimed (\S+)", line)
        if claim is not None:
            claimed.setdefault(claim.group(1), moment)
        finished = re.search(r"(?:finished shard|left shard) (\S+)", line)
        if finished is not None:
            done.add(finished.group(1))
    now = datetime.now(UTC)
    if first is None:
        return {"root": root, "hours": 0.0, "stuck": 0, "held": 0}
    hours = max((now - first).total_seconds() / 3600.0, 1 / 60)
    held = [shard for shard, moment in claimed.items() if shard not in done]
    stuck = [shard for shard in held if now - claimed[shard] > STUCK_AFTER]
    return {"root": root.rsplit("/", 1)[-1], "hours": round(hours, 2), "stuck": len(stuck), "held": len(held)}


def main(*roots: str) -> None:
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(lambda name: probe(f"{PREFIX}-{name}"), roots))
    per_hour = sum(row["stuck"] / row["hours"] for row in rows)
    print(
        json.dumps(
            {
                "rows": rows,
                "stuck_per_root_hour": round(per_hour, 2),
                "root_hours": round(sum(row["hours"] for row in rows), 1),
            },
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
