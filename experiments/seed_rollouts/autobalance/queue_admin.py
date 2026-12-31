# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish and inspect the shared shard queue for one teacher.

The queue replaces a per-stream manifest deal: one ordered plan per teacher, and runners claim from it.
Publish only rows from a manifest whose exclusion proof already passed; the plan receipt keeps the
manifest path and release so every completion receipt can be traced back to it.

    # publish one teacher's share of a proven manifest
    uv run python queue_admin.py publish \
      --manifest s3://.../manifest.redeal-driver-v4.parquet --teacher deepseek \
      --queue-root s3://.../rollouts-20261222-autobalance --release redeal-driver-v4

    # read the queue's state
    uv run python queue_admin.py report --queue-root ... --teacher deepseek

    # prove atomic claims from several workers at once, in this process
    uv run python queue_admin.py smoke --queue-root ... --teacher deepseek --workers 8

All three run in-region: S3 credentials come from the Iris job, never from the submitting machine.
"""

import argparse
import json
import threading
from collections import Counter
from dataclasses import asdict

import pyarrow.parquet as pq
from marin.rollouts.shard_queue import TeacherQueue
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.agentic.teachers import is_retired_teacher

DEFAULT_COLUMNS = ("shard_id", "teacher", "runner_stream", "region", "pool", "pass", "queue_position")


def read_rows(manifest: str, teacher: str, columns: tuple[str, ...]) -> list[dict]:
    with StoragePath(manifest).open("rb") as stream:
        table = pq.read_table(stream, columns=list(columns), filters=[("teacher", "=", teacher)])
    return table.to_pylist()


def publish(args: argparse.Namespace) -> None:
    if is_retired_teacher(args.teacher) or is_retired_teacher(args.queue_teacher or args.teacher):
        raise ValueError(f"Teacher {args.teacher} is retired")
    columns = tuple(part.strip() for part in args.columns.split(",") if part.strip())
    rows = read_rows(args.manifest, args.teacher, columns)
    if args.streams:
        streams = {int(part) for part in args.streams.split(",") if part.strip()}
        rows = [row for row in rows if int(row["runner_stream"]) in streams]
    if rows and "queue_position" in rows[0]:
        rows.sort(key=lambda row: row["queue_position"])
    if not rows:
        raise SystemExit("No rows selected; check --teacher and --streams")
    if args.limit:
        rows = rows[: args.limit]
    queue = TeacherQueue(args.queue_root, args.queue_teacher or args.teacher)
    receipt = queue.publish(
        rows, release=args.release, source=args.manifest, completed_root=args.rollout_root, replace=args.replace
    )
    print(json.dumps(asdict(receipt), indent=1, sort_keys=True))


def report(args: argparse.Namespace) -> None:
    queue = TeacherQueue(args.queue_root, args.teacher)
    report = queue.report(owners=True)
    print(
        json.dumps(
            {
                "teacher": report.teacher,
                "planned": report.planned,
                "done": report.done,
                "claimed": report.claimed,
                "unclaimed": report.unclaimed,
                "done_by_owner": report.done_by_owner,
                "claimed_by_owner": report.claimed_by_owner,
            },
            indent=1,
            sort_keys=True,
        )
    )


def smoke(args: argparse.Namespace) -> None:
    """Claim from one queue with several workers at once and report duplicate ownership.

    Every worker holds its claim until all of them have claimed, so a duplicate would have to come from
    the lease losing to a concurrent conditional write, not from an early release.
    """
    claimed: list[str] = []
    held = []
    errors: list[str] = []
    lock = threading.Lock()
    barriered = threading.Barrier(args.workers)

    def work(index: int) -> None:
        worker = TeacherQueue(args.queue_root, args.teacher, worker_id=f"smoke-{index}")
        try:
            claim = worker.claim_next(owner=f"/smoke/{args.teacher}/{index}")
        except BaseException as error:
            with lock:
                errors.append(f"worker {index}: {type(error).__name__}: {error}")
            barriered.abort()
            raise
        with lock:
            held.append(claim)
            if claim is not None:
                claimed.append(claim.shard_id)
        try:
            barriered.wait()
        except threading.BrokenBarrierError:
            pass

    threads = [threading.Thread(target=work, args=(index,)) for index in range(args.workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for claim in held:
        if claim is not None:
            claim.release()
    counts = Counter(claimed)
    duplicates = sorted(shard for shard, count in counts.items() if count > 1)
    receipt = {
        "teacher": args.teacher,
        "workers": args.workers,
        "claims": len(claimed),
        "distinct": len(counts),
        "duplicates": duplicates,
        "errors": errors,
        "verdict": "pass" if not duplicates and not errors else "fail",
    }
    print(json.dumps(receipt, indent=1, sort_keys=True))
    if duplicates or errors:
        raise SystemExit(2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    publish_parser = commands.add_parser("publish", help="write a teacher's plan from a proven manifest")
    publish_parser.add_argument("--manifest", required=True)
    publish_parser.add_argument("--teacher", required=True, help="the manifest's teacher label to publish")
    publish_parser.add_argument(
        "--queue-teacher",
        default=None,
        help="the fleet's queue key when it differs from the manifest label (defaults to --teacher)",
    )
    publish_parser.add_argument("--queue-root", required=True)
    publish_parser.add_argument("--release", required=True)
    publish_parser.add_argument("--columns", default=",".join(DEFAULT_COLUMNS))
    publish_parser.add_argument("--limit", type=int, default=None, help="publish only the first N rows")
    publish_parser.add_argument(
        "--streams",
        default=None,
        help="only these runner_stream values, so a queue can grow one converted stream at a time",
    )
    publish_parser.add_argument("--replace", action="store_true", help="replace a different existing plan")
    publish_parser.add_argument(
        "--rollout-root",
        default=None,
        help="the lane's rollout parquet prefix, so shards finished by static-deal runners count as done",
    )

    report_parser = commands.add_parser("report", help="print one teacher's queue state")
    report_parser.add_argument("--queue-root", required=True)
    report_parser.add_argument("--teacher", required=True)

    smoke_parser = commands.add_parser("smoke", help="prove atomic claims with several concurrent workers")
    smoke_parser.add_argument("--queue-root", required=True)
    smoke_parser.add_argument("--teacher", required=True)
    smoke_parser.add_argument("--workers", type=int, default=8)

    args = parser.parse_args()
    configure_coreweave_s3()
    {"publish": publish, "report": report, "smoke": smoke}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
