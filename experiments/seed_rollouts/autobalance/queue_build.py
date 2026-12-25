# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build one teacher's shared queue from the approved pool, excluding every live static owner.

The pool manifest holds every approved shard for a teacher, but the static stream manifests reserve large
parts of it, so untouched shards cannot be dealt to anyone else. This builder makes the queue the owner of
every shard that is not already finished, not already started, and not reserved by a live static root:

- finished: the shard has a rollout object or a queue completion receipt;
- started: the shard has a ledger row, which a runner writes when it begins a shard (an in-flight or
  failed-but-retained shard stays with the root that started it);
- reserved: the shard appears in the slice of a live static root, taken from the lane's active-slots map
  of (manifest, teacher, runner_stream). The mapping is read from object storage, not from the Mac.

Publishing refuses when the owner check fails, and the printed receipt names the pool, the live roots and
how many shards each of the three exclusions removed.

    uv run ... python -c "$(cat .../queue_build.py)" \
      --teacher deepseek-v4.1-flash-1214 --pool-manifest s3://.../manifest.v75.parquet \
      --out-root s3://.../rollouts-20261222-agentic-v2 \
      --active-slots s3://.../autobalance/active-slots.json \
      --queue-root s3://.../rollouts-20261222-autobalance --release pool-v75 \
      --apply
"""

import argparse
import base64
import json

import pyarrow.parquet as pq
from marin.rollouts.shard_queue import TeacherQueue
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

PLAN_COLUMNS = (
    "shard_id",
    "source",
    "teacher",
    "teacher_repo",
    "teacher_revision",
    "teacher_license",
    "region",
    "agentic",
    "harness",
    "atlas_source_id",
    "license_lineage",
    "pool",
    "pool_revision",
    "task_ids",
    "task_keys",
    "pass",
    "queue_position",
    "sandbox_org",
    "runner_stream",
    "tools_enabled",
)


def _stems(directory: StoragePath, suffix: str) -> set[str]:
    return {path.name.removesuffix(suffix) for path in directory.ls()} if directory.exists() else set()


def read_pool(pool_manifest: str, teacher: str) -> list[dict]:
    with StoragePath(pool_manifest).open("rb") as stream:
        table = pq.read_table(stream, columns=list(PLAN_COLUMNS), filters=[("teacher", "=", teacher)])
    return table.to_pylist()


def read_active_slots(path: str | None, inline_b64: str | None) -> list[tuple[str, str, int]]:
    if inline_b64:
        document = base64.b64decode(inline_b64).decode()
    elif path:
        if not StoragePath(path).exists():
            raise FileNotFoundError(f"active-slots mapping is missing at {path}")
        document = StoragePath(path).read_text()
    else:
        raise ValueError("pass --active-slots or --active-slots-b64")
    parsed = json.loads(document)
    slots = parsed["slots"] if isinstance(parsed, dict) else parsed
    return [(str(manifest), str(teacher), int(stream)) for manifest, teacher, stream in slots]


def read_slice(manifest: str, teacher: str, stream: int) -> set[str]:
    with StoragePath(manifest).open("rb") as source:
        table = pq.read_table(
            source,
            columns=["shard_id"],
            filters=[("teacher", "=", teacher), ("runner_stream", "=", stream)],
        )
    return set(table.column("shard_id").to_pylist())


def reserved_by_live_roots(
    active_slots: str | None, inline_b64: str | None, teacher: str
) -> tuple[set[str], dict[str, int]]:
    """Shards held by live static roots of this teacher, and the per-slice counts."""
    reserved: set[str] = set()
    by_slice: dict[str, int] = {}
    for manifest, slot_teacher, stream in read_active_slots(active_slots, inline_b64):
        if slot_teacher != teacher:
            continue
        slice_ids = read_slice(manifest, teacher, stream)
        label = f"{manifest.rsplit('/', 1)[-1]}:{stream}"
        by_slice[label] = len(slice_ids)
        reserved |= slice_ids
    return reserved, by_slice


def select_rows(
    rows: list[dict], *, finished: set[str], started: set[str], reserved: set[str]
) -> tuple[list[dict], dict]:
    """Rows no one else owns, in pass and queue order, plus the exclusion counts."""
    unique: dict[str, dict] = {}
    for row in rows:
        current = unique.get(row["shard_id"])
        if current is None or (int(row["pass"]), int(row["queue_position"])) < (
            int(current["pass"]),
            int(current["queue_position"]),
        ):
            unique[row["shard_id"]] = row
    rows = list(unique.values())
    kept = [row for row in rows if row["shard_id"] not in finished | started | reserved]
    kept.sort(key=lambda row: (int(row["pass"]), int(row["queue_position"]), row["shard_id"]))
    counts = {
        "pool": len(rows),
        "finished": len(finished & {row["shard_id"] for row in rows}),
        "started": len(started & {row["shard_id"] for row in rows}),
        "reserved": len(reserved & {row["shard_id"] for row in rows}),
        "queued": len(kept),
    }
    return kept, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, help="the pool manifest's teacher label")
    parser.add_argument("--pool-manifest", required=True, help="approved pool manifest covering the teacher")
    parser.add_argument("--out-root", required=True, help="lane root holding rollouts/ and ledger/")
    parser.add_argument("--active-slots", default=None, help="object-storage copy of the live root mapping")
    parser.add_argument(
        "--active-slots-b64",
        default=None,
        help="base64 JSON of the live root mapping, for a bootstrap before the lane publishes it",
    )
    parser.add_argument("--queue-root", required=True)
    parser.add_argument("--release", required=True, help="release label; receipts are namespaced by it")
    parser.add_argument("--replace", action="store_true", help="replace an existing plan")
    parser.add_argument("--apply", action="store_true", help="publish; otherwise only report")
    args = parser.parse_args()

    configure_coreweave_s3()
    out_root = StoragePath(args.out_root)
    rows = read_pool(args.pool_manifest, args.teacher)
    finished = _stems(out_root / "rollouts", ".parquet")
    started = _stems(out_root / "ledger", ".json")
    queue = TeacherQueue(args.queue_root, args.teacher)
    finished |= queue.receipt_ids() if queue.has_plan() else set()
    reserved, by_slice = reserved_by_live_roots(args.active_slots, args.active_slots_b64, args.teacher)
    kept, counts = select_rows(rows, finished=finished, started=started, reserved=reserved)

    queued_ids = {row["shard_id"] for row in kept}
    clashes = sorted(queued_ids & (finished | started | reserved))
    receipt = {
        "teacher": args.teacher,
        "pool_manifest": args.pool_manifest,
        "release": args.release,
        "live_slices": by_slice,
        "counts": counts,
        "clashes": clashes[:20],
        "owner_check": "pass" if not clashes else "fail",
        "applied": False,
    }
    if clashes:
        print(json.dumps(receipt, indent=1, sort_keys=True), flush=True)
        raise SystemExit(2)
    if args.apply:
        plan = queue.publish(
            kept,
            release=args.release,
            source=args.pool_manifest,
            completed_root=f"{str(out_root).rstrip('/')}/rollouts",
            replace=args.replace,
        )
        receipt["applied"] = True
        receipt["plan"] = {
            "shards": plan.shards,
            "digest": plan.digest,
            "created_at": plan.created_at,
        }
    print(json.dumps(receipt, indent=1, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
