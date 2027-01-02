# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Where each agentic seed-task shard runs: teacher, region, sandbox account, endpoint and stream.

A teacher's shards are dealt round-robin across that teacher's slots. A slot names one region, its
sandbox account and one endpoint; a region's number of slots is its share of the teacher's replicas, and
a region with more slots than replicas cycles through them. An endpoint is reachable only inside its own
cluster, so a shard's region and its endpoint always agree.

Muse and Inkling are 02a teachers whose agentic shards run on west-01a against their off-home replicas
while the 02a sandbox path is under repair; their 02a entries are the switch back.

    {"teachers": {"<label>": [{"region": "cw-rno2a", "org": "data", "streams": 2,
                               "endpoints": ["/serve/teacher-x"], "concurrency": 16}, ...]}}
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PLACEMENT_PATH = Path(__file__).parent / "placement.json"


@dataclass(frozen=True)
class Slot:
    """One shard stream: its region, sandbox account, endpoint and sandboxes in flight."""

    stream: int
    region: str
    org: str
    endpoint: str
    concurrency: int


@dataclass(frozen=True)
class Placement:
    """One teacher's slots in deal order."""

    teacher: str
    slots: tuple[Slot, ...]

    def slot_for(self, index: int) -> Slot:
        """The slot a shard at queue position ``index`` belongs to."""
        return self.slots[index % len(self.slots)]


def _slots(entries: list[dict]) -> tuple[Slot, ...]:
    slots: list[dict[str, str | int]] = []
    for entry in entries:
        endpoints = list(entry["endpoints"])
        for number in range(int(entry["streams"])):
            slots.append(
                {
                    "region": entry["region"],
                    "org": entry["org"],
                    "endpoint": endpoints[number % len(endpoints)],
                    "concurrency": int(entry["concurrency"]),
                }
            )
    return tuple(Slot(stream=index, **slot) for index, slot in enumerate(slots))


@cache
def placements() -> dict[str, Placement]:
    """Every teacher's placement, keyed by teacher label."""
    if not PLACEMENT_PATH.exists():
        raise FileNotFoundError(f"No placement file at {PLACEMENT_PATH}")
    document = json.loads(PLACEMENT_PATH.read_text())
    return {
        teacher: Placement(teacher=teacher, slots=_slots(entries)) for teacher, entries in document["teachers"].items()
    }
