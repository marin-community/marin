# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The one shard-size policy every rollout queue builder uses.

A shard is the unit a runner claims, executes and publishes: its rollout object appears only when the whole
shard finishes, so an oversized shard hides hours of finished work behind one slow task, and a tiny shard
wastes claim and lease traffic. ``TARGET_TASKS_PER_SHARD`` is the single target: builders that cut a pool
call :func:`chunk_task_pairs`, and builders that keep published plan rows call :func:`split_shard_rows`.
Both preserve every task exactly once, and :func:`check_shard_sizes` plus :func:`check_split_coverage` refuse
a plan whose coverage or sizes drifted.

A shard a claimant already holds is never split: its lease names the parent id, so the runner would publish
under an id nobody is tracking.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Final

TARGET_TASKS_PER_SHARD: Final = 32
SPLIT_SUFFIX: Final = "--s"


def chunk_task_pairs(
    task_ids: Sequence[str], task_keys: Sequence[str], *, target: int = TARGET_TASKS_PER_SHARD
) -> list[tuple[list[str], list[str]]]:
    """Cut one pool row's tasks into contiguous chunks of at most ``target`` tasks."""
    if target < 1:
        raise ValueError(f"A shard target must be positive, got {target}")
    if len(task_ids) != len(task_keys):
        raise ValueError(f"{len(task_ids)} task ids for {len(task_keys)} task keys")
    return [
        (list(task_ids[start : start + target]), list(task_keys[start : start + target]))
        for start in range(0, len(task_keys), target)
    ]


def split_shard_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    claimed: frozenset[str] | set[str] = frozenset(),
    target: int = TARGET_TASKS_PER_SHARD,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Refine every unclaimed row longer than ``target`` tasks, keeping each task exactly once.

    Returns the plan rows in their original order with split parents replaced by their children, the children
    per parent id, and a small summary for the receipt.
    """
    out: list[dict[str, Any]] = []
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        task_keys = list(row.get("task_keys") or ())
        task_ids = list(row.get("task_ids") or ())
        if row["shard_id"] in claimed or len(task_keys) <= target:
            out.append(dict(row))
            continue
        children: list[dict[str, Any]] = []
        for index, (chunk_ids, chunk_keys) in enumerate(chunk_task_pairs(task_ids, task_keys, target=target), start=1):
            child = dict(row)
            child["shard_id"] = f"{row['shard_id']}{SPLIT_SUFFIX}{index:03d}"
            child["task_ids"] = chunk_ids
            child["task_keys"] = chunk_keys
            children.append(child)
        by_parent[str(row["shard_id"])] = children
        out.extend(children)
    summary = {
        "target_tasks": target,
        "parents_split": len(by_parent),
        "child_shards": sum(len(children) for children in by_parent.values()),
    }
    return out, by_parent, summary


def check_shard_sizes(
    rows: Sequence[Mapping[str, Any]],
    *,
    claimed: frozenset[str] | set[str] = frozenset(),
    target: int = TARGET_TASKS_PER_SHARD,
) -> None:
    """No unclaimed shard exceeds the target; a claimed shard may, because its lease names that id."""
    oversized = [
        f"{row['shard_id']}={len(row.get('task_keys') or ())}"
        for row in rows
        if row["shard_id"] not in claimed and len(row.get("task_keys") or ()) > target
    ]
    if oversized:
        raise ValueError(f"Unclaimed shards exceed the {target}-task target: {sorted(oversized)[:5]}")


def check_split_coverage(
    parents: Sequence[Mapping[str, Any]],
    children_by_parent: Mapping[str, list[dict[str, Any]]],
    *,
    target: int = TARGET_TASKS_PER_SHARD,
) -> None:
    """Every task key of a split parent appears in exactly one child, and no child exceeds the target."""
    children = [child for entries in children_by_parent.values() for child in entries]
    ids = [child["shard_id"] for child in children]
    if len(set(ids)) != len(ids):
        raise ValueError("Split produced a repeated shard id")
    seen: dict[str, str] = {}
    for child in children:
        if len(child["task_keys"]) > target:
            raise ValueError(f"Split child {child['shard_id']} exceeds the {target}-task target")
        for key in child["task_keys"]:
            owner = seen.setdefault(str(key), child["shard_id"])
            if owner != child["shard_id"]:
                raise ValueError(f"Task key {key} appears in {owner} and {child['shard_id']}")
    by_id = {str(row["shard_id"]): row for row in parents}
    for parent_id, entries in children_by_parent.items():
        expected = sorted(str(key) for key in by_id[parent_id]["task_keys"])
        covered = sorted(str(key) for child in entries for key in child["task_keys"])
        if covered != expected:
            raise ValueError(f"Split of {parent_id} covers {len(covered)} of {len(expected)} task keys")
