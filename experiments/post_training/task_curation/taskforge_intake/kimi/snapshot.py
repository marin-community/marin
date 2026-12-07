# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the accepted rich Taskforge state inventory for a draft Atlas source."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import PurePosixPath

from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BUCKET = "s3://marin-us-east-02a"
CAMPAIGN = f"{BUCKET}/marin/taskforge/rich_capability_driven_envs/kimi-20261201"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ledger")
    parser.add_argument("admitted")
    parser.add_argument("output")
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    configure_coreweave_s3()
    started = datetime.now(UTC)
    ledger = json.loads(StoragePath(args.ledger).read_bytes())
    admitted = set(StoragePath(args.admitted).read_text().splitlines())
    proposals = sorted({uri for wave in ledger["waves"] for uri in wave["proposals"]})
    assert proposals and admitted and not ledger.get("existing_terminal")
    fs, states = url_to_fs(f"{CAMPAIGN}/shared/out")
    selected = proposals[args.shard :: args.shards]

    def inspect(uri):
        path = PurePosixPath(uri)
        cap, slot, name = path.parts[-3:]
        assert name == "proposal.json" and slot.startswith("slot-"), uri
        identity = f"{cap}/{slot.removeprefix('slot-')}"
        state = f"{states}/{identity}/state.json"
        row = {"id": identity, "proposal": uri}
        try:
            head = fs.cat_file(state, end=4096)
        except FileNotFoundError:
            return {**row, "status": "no_state"}
        prefix, marker, _ = head.partition(b', "workpiece":')
        if not marker:
            raise ValueError(f"Could not parse state header: {state}")
        header = json.loads(prefix + b"}")
        assert header["format"] == 2, state
        terminal = header["status"]["terminal"]
        if terminal != "accepted":
            return {**row, "status": terminal or "in_progress"}
        if uri not in admitted:
            return {**row, "status": "accepted_scope_hold"}
        raw = fs.cat_file(state)
        status = json.loads(raw)
        assert status["status"]["terminal"] == "accepted", state
        timestamp = datetime.fromtimestamp(status["published_at"], tz=UTC)
        task = status["workpiece"]["submission"]["task"]
        return {
            **row,
            "status": terminal,
            "state": f"{BUCKET}/{state.split('/', 1)[1]}",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "published_at": timestamp.isoformat(),
            "grader": task["grader"]["kind"],
            "actor": task["environment_requirements"].get("command_semantics"),
            "task_fields": sorted(task),
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(inspect, selected))
    payload = {"started_at": started.isoformat(), "counts": dict(Counter(r["status"] for r in rows)), "rows": rows}
    output = StoragePath(f"{args.output}/{args.shard:02}.json")
    output.write_bytes(json.dumps(payload, separators=(",", ":")).encode())
    print(payload["counts"], flush=True)


if __name__ == "__main__":
    main()
