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
from collections import Counter

import pyarrow.parquet as pq
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.client.client import IrisClient, iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import JobState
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

FACET_SOURCE = "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
FACET_HOLD = StoragePath(
    "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222" "/held_sources/facet-terminal-dispatch-hold-2025"
)
SPLIT_SUFFIX = "--s"


def split_rows(
    rows: list[dict], *, target_tasks: int, min_tasks: int, claimed: set[str]
) -> tuple[list[dict], dict[str, list[dict]], dict]:
    """Refine unclaimed shards into smaller ones without changing the tasks they cover.

    A shard writes its rollout only when the whole shard finishes, so a long shard hides hours of completed
    work. Splitting keeps every task exactly once while letting results land sooner: each child carries a
    contiguous chunk of its parent's (task_ids, task_keys) and a derived shard id. A shard a claimant holds
    is left untouched, because its lease names the parent id.
    """
    out: list[dict] = []
    by_parent: dict[str, list[dict]] = {}
    for row in rows:
        task_keys = list(row.get("task_keys") or ())
        if row["shard_id"] in claimed or target_tasks <= 0 or len(task_keys) < min_tasks:
            out.append(row)
            continue
        task_ids = list(row.get("task_ids") or ())
        if len(task_ids) != len(task_keys):
            raise ValueError(f"Shard {row['shard_id']} has {len(task_ids)} task ids for {len(task_keys)} task keys")
        bounds = range(0, len(task_keys), target_tasks)
        if len(bounds) < 2:
            out.append(row)
            continue
        children: list[dict] = []
        for index, start in enumerate(bounds, start=1):
            child = dict(row)
            child["shard_id"] = f"{row['shard_id']}{SPLIT_SUFFIX}{index:03d}"
            child["task_ids"] = task_ids[start : start + target_tasks]
            child["task_keys"] = task_keys[start : start + target_tasks]
            children.append(child)
        by_parent[row["shard_id"]] = children
        out.extend(children)
    summary = {
        "target_tasks": target_tasks,
        "min_tasks": min_tasks,
        "parents_split": len(by_parent),
        "child_shards": sum(len(children) for children in by_parent.values()),
    }
    return out, by_parent, summary


def check_split_coverage(parents: list[dict], by_parent: dict[str, list[dict]]) -> None:
    """Every task key of a split parent appears in exactly one of its children, and child ids are unique."""
    children = [child for entries in by_parent.values() for child in entries]
    ids = [child["shard_id"] for child in children]
    if len(set(ids)) != len(ids):
        raise ValueError("Split produced a repeated shard id")
    seen: dict[str, str] = {}
    for child in children:
        for key in child["task_keys"]:
            owner = seen.setdefault(str(key), child["shard_id"])
            if owner != child["shard_id"]:
                raise ValueError(f"Task key {key} appears in {owner} and {child['shard_id']}")
    by_id = {row["shard_id"]: row for row in parents}
    for parent_id, entries in by_parent.items():
        expected = sorted(str(key) for key in by_id[parent_id]["task_keys"])
        covered = sorted(str(key) for child in entries for key in child["task_keys"])
        if covered != expected:
            raise ValueError(f"Split of {parent_id} covers {len(covered)} of {len(expected)} task keys")


def _stems(directory: StoragePath, suffix: str) -> set[str]:
    return {path.name.removesuffix(suffix) for path in directory.ls()} if directory.exists() else set()


SHORT_LABELS = {
    "deepseek": "deepseek-v4.1-flash-1214",
    "ergo": "amazon-ergo-1.0",
    "glm": "glm-5.3-awq-int4",
    "hy4": "hy4-nvfp4-h100",
    "inkling": "inkling-2-small-h100",
    "kimi": "kimi-k3.1-pro-reap50-h100",
    "mistral": "mistral-5-flash-preview",
    "muse": "muse-spark-open-816b-a42b-nvfp4-h100",
}


def _teacher_matches(slot_teacher: str, teacher: str) -> bool:
    """A manifest or the live map may name a teacher by its short label or the pool label."""
    return (
        slot_teacher == teacher or SHORT_LABELS.get(slot_teacher) == teacher or SHORT_LABELS.get(teacher) == slot_teacher
    )


def retained_ledger_ids(ledger_dir: StoragePath, candidate_ids: set[str], live_roots: set[str]) -> set[str]:
    """Shards a runner still owns: every ledger row whose root is still live.

    A runner writes a ledger row when it begins a shard. A row whose root is no longer running in Iris is
    an abandoned attempt, so the shard returns to the queue; a row we cannot read or whose root we cannot
    identify stays with its root, which is the safe direction.
    """
    retained: set[str] = set()
    for shard_id in candidate_ids:
        path = ledger_dir / f"{shard_id}.json"
        try:
            entry = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            retained.add(shard_id)
            continue
        root = entry.get("root")
        if not root or str(root) in live_roots:
            retained.add(shard_id)
    return retained


def read_pool(pool_manifest: str, teacher: str) -> list[dict]:
    with StoragePath(pool_manifest).open("rb") as stream:
        table = pq.read_table(stream, columns=list(PLAN_COLUMNS), filters=[("teacher", "=", teacher)])
    return table.to_pylist()


def read_active_slots(
    path: str | None, inline_b64: str | None, *, only_live_roots: bool
) -> list[tuple[str, str, int, str | None]]:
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
    entries: list[tuple[str, str, int, str | None]] = []
    client = iris_ctx().client if only_live_roots else None
    for slot in slots:
        manifest, teacher, stream = str(slot[0]), str(slot[1]), int(slot[2])
        root = str(slot[3]) if len(slot) > 3 else None
        if client is not None and root is not None and not root_running(client, root):
            continue
        entries.append((manifest, teacher, stream, root))
    return entries


def root_running(client: IrisClient, root: str) -> bool:
    """Whether a recorded static root is still live; a missing root is not a reservation."""
    try:
        return client.job_state(JobName.from_string(root)) in {
            JobState.PENDING,
            JobState.BUILDING,
            JobState.RUNNING,
        }
    except ConnectError as error:
        if error.code is Code.NOT_FOUND:
            return False
        raise


def manifest_teacher_labels(manifest: str) -> set[str]:
    with StoragePath(manifest).open("rb") as source:
        column = pq.read_table(source, columns=["teacher"]).column("teacher")
    return {str(value) for value in column.unique().to_pylist()}


def read_slice(manifest: str, labels: tuple[str, ...], stream: int) -> set[str]:
    """The shards a root walks.

    Stream 0 means the root reads the manifest's whole teacher slice; a nonzero stream means only that
    stream. Over-reserving is safe (a shard waits for its root), under-reserving is not (two owners).
    """
    filters: list[tuple[str, str, object]] = [("teacher", "in", list(labels))]
    if stream != 0:
        filters.append(("runner_stream", "=", stream))
    with StoragePath(manifest).open("rb") as source:
        table = pq.read_table(source, columns=["shard_id"], filters=filters)
    return set(table.column("shard_id").to_pylist())


def read_live_roots(path: str | None, inline_b64: str | None) -> set[str]:
    """Roots the active-slots map records that are still running."""
    client = iris_ctx().client
    roots = set()
    for slot in read_active_slots(path, inline_b64, only_live_roots=False):
        root = slot[3]
        if root is not None and root_running(client, root):
            roots.add(root)
    return roots


def reserved_by_live_roots(
    active_slots: str | None, inline_b64: str | None, teacher: str, *, only_live_roots: bool
) -> tuple[set[str], dict[str, int]]:
    """Shards held by live static roots of this teacher, and the per-slice counts."""
    reserved: set[str] = set()
    by_slice: dict[str, int] = {}
    for manifest, slot_teacher, stream, _root in read_active_slots(
        active_slots, inline_b64, only_live_roots=only_live_roots
    ):
        if not _teacher_matches(slot_teacher, teacher):
            continue
        labels = tuple({slot_teacher, teacher})
        slice_ids = read_slice(manifest, labels, stream)
        if not slice_ids:
            # A live root whose slice resolves to nothing is the under-reservation failure mode: either
            # the manifest names the teacher under a label we do not resolve, or the map is wrong.
            manifest_labels = manifest_teacher_labels(manifest)
            if any(_teacher_matches(candidate, teacher) for candidate in manifest_labels):
                raise ValueError(
                    f"Live slice {manifest} for {slot_teacher} matched no rows but the manifest names "
                    f"{sorted(manifest_labels)}; refusing to under-reserve"
                )
            raise ValueError(f"Live slice {manifest} for {slot_teacher} has no rows for {teacher}")
        label = f"{manifest.rsplit('/', 1)[-1]}:{slot_teacher}:{stream}"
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


def size_summary(rows: list[dict]) -> dict:
    """Task-count distribution of the rows about to be published."""
    sizes = sorted(len(row.get("task_keys") or ()) for row in rows)
    if not sizes:
        return {"shards": 0}
    middle = sizes[len(sizes) // 2]
    return {
        "shards": len(sizes),
        "tasks": sum(sizes),
        "mean": round(sum(sizes) / len(sizes), 1),
        "p50": middle,
        "max": sizes[-1],
        "min": sizes[0],
    }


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
    parser.add_argument(
        "--exclude-source",
        action="append",
        default=[],
        metavar="SOURCE",
        help="pool source to keep out of every plan (repeatable), recorded in the receipt",
    )
    parser.add_argument(
        "--routing-file",
        default=None,
        help="object with {backend, shard_ids}; those shards carry that backend in their plan rows",
    )
    parser.add_argument("--replace", action="store_true", help="replace an existing plan")
    parser.add_argument("--apply", action="store_true", help="publish; otherwise only report")
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="union with the shards already in the published plan, so a claimant is never dropped",
    )
    parser.add_argument(
        "--only-live-roots",
        action="store_true",
        help="skip slices whose recorded root is no longer running (needs root names in the map)",
    )
    parser.add_argument(
        "--split-target-tasks",
        type=int,
        default=0,
        help="refine unclaimed shards into chunks of about this many tasks (0 keeps shards as they are)",
    )
    parser.add_argument(
        "--split-min-tasks",
        type=int,
        default=200,
        help="only shards with at least this many tasks are refined",
    )
    args = parser.parse_args()

    configure_coreweave_s3()
    out_root = StoragePath(args.out_root)
    pool_rows = read_pool(args.pool_manifest, args.teacher)
    excluded_sources = set(args.exclude_source)
    facet_release = None
    if any(row["source"] == FACET_SOURCE for row in pool_rows):
        marker = FACET_HOLD / "repair-released.json"
        if marker.exists():
            facet_release = json.loads(marker.read_text())
    excluded_rows = []
    rows = []
    for row in pool_rows:
        facet_allowed = row["source"] != FACET_SOURCE or (
            facet_release is not None
            and row["pool"] == facet_release["pool"]
            and row["pool_revision"] == facet_release["pool_revision"]
            and row["shard_id"].startswith("v95-facet-atlas-v1-")
        )
        (rows if row["source"] not in excluded_sources and facet_allowed else excluded_rows).append(row)
    routed = 0
    backend = None
    if args.routing_file is not None:
        routing = json.loads(StoragePath(args.routing_file).read_text())
        backend = str(routing["backend"])
        routed_ids = {str(shard_id) for shard_id in routing["shard_ids"]}
        for row in rows:
            if row["shard_id"] in routed_ids:
                row["backend"] = backend
                routed += 1
    finished = _stems(out_root / "rollouts", ".parquet")
    ledger_ids = _stems(out_root / "ledger", ".json")
    live_roots = read_live_roots(args.active_slots, args.active_slots_b64)
    started = retained_ledger_ids(out_root / "ledger", ledger_ids - finished, live_roots)
    queue = TeacherQueue(args.queue_root, args.teacher)
    finished |= queue.receipt_ids() if queue.has_plan() else set()
    reserved, by_slice = reserved_by_live_roots(
        args.active_slots, args.active_slots_b64, args.teacher, only_live_roots=args.only_live_roots
    )
    claimed = set(queue.live_claims()) if queue.has_plan() else set()
    kept, counts = select_rows(rows, finished=finished, started=started - claimed, reserved=reserved - claimed)
    if args.keep_existing and queue.has_plan():
        # Never drop a shard a claimant may already hold; only add newly unowned work.
        planned = {entry.shard_id for entry in queue.entries()}
        have = {row["shard_id"] for row in kept}
        by_id = {row["shard_id"]: row for row in rows}
        # Keep only shards a claimant holds; an unclaimed shard that became owned again must drop out.
        keep = (planned & claimed) - have - finished
        kept.extend(by_id[shard_id] for shard_id in keep if shard_id in by_id)
        kept.sort(key=lambda row: (int(row["pass"]), int(row["queue_position"]), row["shard_id"]))
        counts["queued"] = len(kept)

    queued_ids = {row["shard_id"] for row in kept}
    held = finished | (started - claimed) | (reserved - claimed)
    clashes = sorted(queued_ids & held)
    excluded_ids = {row["shard_id"] for row in excluded_rows}
    pool_ids = {row["shard_id"] for row in rows} | excluded_ids
    active = pool_ids - excluded_ids
    buckets = {
        "excluded": excluded_ids,
        "finished": finished & active,
        "started": (started - claimed - finished) & active,
        "reserved": (reserved - claimed - started - finished) & active,
        "queued": queued_ids,
    }
    accounted = sum(len(ids) for ids in buckets.values())
    if accounted != len(pool_ids):
        # A double-count or an unassigned shard: report the offenders instead of publishing a phantom.
        assigned: dict[str, int] = {}
        for ids in buckets.values():
            for shard_id in ids:
                assigned[shard_id] = assigned.get(shard_id, 0) + 1
        raise ValueError(
            f"Queue partition for {args.teacher} sums to {accounted} of {len(pool_ids)}; "
            f"overlaps={sorted(k for k, n in assigned.items() if n > 1)[:5]}"
        )
    receipt = {
        "teacher": args.teacher,
        "pool_manifest": args.pool_manifest,
        "release": args.release,
        "live_slices": by_slice,
        "excluded_rows": len(excluded_rows),
        "routed_rows": routed,
        "claimed": len(claimed),
        "counts": {**counts, **{f"bucket_{name}": len(ids) for name, ids in buckets.items()}},
        "clashes": clashes[:20],
        "excluded_sources": dict(sorted(Counter(row["source"] for row in excluded_rows).items())),
        "excluded_shards": len(excluded_ids),
        "routed_backend": backend,
        "routed_shards": routed,
        "owner_check": "pass" if not clashes else "fail",
        "applied": False,
    }
    if clashes:
        print(json.dumps(receipt, indent=1, sort_keys=True), flush=True)
        raise SystemExit(2)
    plan_rows = kept
    split_summary = None
    if args.split_target_tasks:
        plan_rows, by_parent, split_summary = split_rows(
            kept, target_tasks=args.split_target_tasks, min_tasks=args.split_min_tasks, claimed=claimed
        )
        check_split_coverage(kept, by_parent)
    receipt["split"] = split_summary
    receipt["plan_shards"] = len(plan_rows)
    receipt["shard_tasks"] = size_summary(plan_rows)
    if args.apply and not kept:
        # Nothing is unowned while the reserved slab is live: drop the plan so no claim can be made.
        for name in ("plan.json", "plan.jsonl"):
            path = queue.path / name
            if path.exists():
                path.rm()
        receipt["applied"] = True
        receipt["cleared"] = True
        print(json.dumps(receipt, indent=1, sort_keys=True), flush=True)
        return
    if args.apply:
        plan = queue.publish(
            plan_rows,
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
