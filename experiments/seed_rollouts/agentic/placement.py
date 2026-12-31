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

from experiments.seed_rollouts.agentic.teachers import is_retired_teacher

PLACEMENT_PATH = Path(__file__).parent / "placement.json"
VISION_REPLICAS = {
    "deepseek-v4.1-flash-1214": ("/serve/teacher-deepseek-west",),
    "mistral-5-flash-preview": ("/serve/teacher-mistral-west",),
    "muse-spark-open-816b-a42b-nvfp4-h100": (
        "/serve/teacher-muse-w1",
        "/serve/teacher-muse-w2",
        "/serve/teacher-muse-w3",
    ),
    "inkling-2-small-h100": ("/serve/teacher-inkling-west",),
    "kimi-k3.1-pro-reap50-h100": (),
}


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


def vision_slots() -> dict[str, tuple[str, Slot]]:
    """Return the regional slots where a production image probe can admit a vision queue."""
    routes = {}
    for teacher, replicas in VISION_REPLICAS.items():
        primary = placements()[teacher].slots[0]
        routes[primary.endpoint] = teacher, primary
        for stream, endpoint in enumerate(replicas, start=len(placements()[teacher].slots)):
            routes[endpoint] = teacher, Slot(stream, "cw-us-west-01a", primary.org, endpoint, primary.concurrency)
    return routes


def verified_vision_slots(receipt: dict) -> dict[str, tuple[str, Slot]]:
    """Validate serving receipts against the exact regional route before scheduling image inputs."""
    routes = vision_slots()
    verified = {}
    for endpoint, evidence in receipt["routes"].items():
        if is_retired_teacher(evidence["teacher"]):
            continue
        teacher, slot = routes[endpoint]
        if (evidence["teacher"], evidence["region"]) != (teacher, slot.region):
            raise ValueError(f"Vision receipt names the wrong placement for {endpoint}")
        if evidence["text_ok"] is not True or evidence["image_ok"] is not True or not evidence["evidence"]:
            raise ValueError(f"Vision receipt does not establish both probes for {endpoint}")
        verified[endpoint] = teacher, slot
    return verified
