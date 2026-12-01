# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distribute the pinned UUID extractor over disjoint Iris replica stripes."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import pyarrow as pa

from . import uuid_index as worker


def batch_indices(batch_count: int, rank: int, replicas: int) -> range:
    worker.require(1 <= replicas <= batch_count and 0 <= rank < replicas, "Invalid Iris UUID stripe")
    return range(rank, batch_count, replicas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-zero-marker-sha256", required=True)
    parser.add_argument("--replicas", required=True, type=int)
    parser.add_argument("--work-seconds", required=True, type=int)
    parser.add_argument("--scratch", default=Path("/tmp"), type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    source, ledgers, parts, _, binding_sha, root = worker.load_job(args.plan, args.plan_sha256, args.source, args.output)
    worker.require(args.output == source["reserved_output_prefix"], "Output prefix differs from the frozen plan")
    worker.require(1 <= args.work_seconds <= worker.MAX_WORK_SECONDS, "Invalid stripe time budget")
    if args.preview:
        stripes = [list(batch_indices(len(parts), rank, args.replicas)) for rank in range(args.replicas)]
        worker.require(sorted(batch for stripe in stripes for batch in stripe) == list(parts), "Incomplete stripes")
        print(
            json.dumps(
                {
                    "source": args.source,
                    "binding": binding_sha,
                    "root": root,
                    "batches": len(parts),
                    "stripes": list(map(len, stripes)),
                }
            )
        )
        return

    rank = int(os.environ["IRIS_TASK_ID"].rsplit("/", 1)[1].split(":", 1)[0])
    replicas = int(os.environ["IRIS_NUM_TASKS"])
    worker.require(replicas == args.replicas, "Iris replica count differs from the reviewed stripe plan")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    deadline = monotonic() + args.work_seconds
    worker.pinned_json(f"{root}/batches/00000/_complete.json", args.batch_zero_marker_sha256)
    for batch in batch_indices(len(parts), rank, replicas):
        remaining = int(deadline - monotonic())
        worker.require(remaining > 0, f"Stripe time cap reached before batch {batch}")
        started = monotonic()
        result = worker.extract(source, ledgers, parts[batch], binding_sha, root, args.scratch, min(900, remaining))
        print(
            json.dumps(
                {
                    "rank": rank,
                    "batch": batch,
                    "binding_rows": result["binding_rows"],
                    "payload_sha256": result["bindings"]["sha256"],
                    "elapsed_seconds": round(monotonic() - started, 2),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
