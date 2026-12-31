# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marin.rollouts.shard_sizing import (
    TARGET_TASKS_PER_SHARD,
    check_shard_sizes,
    check_split_coverage,
    chunk_task_pairs,
    split_shard_rows,
)


def row(shard_id: str, tasks: int, **extra: object) -> dict:
    return {
        "shard_id": shard_id,
        "task_ids": [f"id-{index}" for index in range(tasks)],
        "task_keys": [f"{shard_id}-key-{index}" for index in range(tasks)],
        **extra,
    }


def test_split_keeps_every_task_key_exactly_once_and_respects_the_target() -> None:
    parent = row("big", 70, backend="local")
    small = row("small", 5)
    claimed = row("held", 70)

    plan, by_parent, summary = split_shard_rows([parent, small, claimed], claimed={"held"})

    check_split_coverage([parent, small], by_parent)
    check_shard_sizes(plan, claimed={"held"})
    assert summary == {"target_tasks": TARGET_TASKS_PER_SHARD, "parents_split": 1, "child_shards": 3}
    assert [len(child["task_keys"]) for child in by_parent["big"]] == [32, 32, 6]
    assert {entry["shard_id"] for entry in plan} == {"big--s001", "big--s002", "big--s003", "small", "held"}
    assert [key for child in by_parent["big"] for key in child["task_keys"]] == parent["task_keys"]
    assert all(child["backend"] == "local" for child in by_parent["big"])
    assert [entry for entry in plan if entry["shard_id"] == "held"] == [claimed]


def test_chunk_task_pairs_cuts_a_pool_row_without_losing_a_key() -> None:
    ids = [f"id-{index}" for index in range(41)]
    keys = [f"key-{index}" for index in range(41)]

    chunks = chunk_task_pairs(ids, keys)

    assert [len(chunk_keys) for _, chunk_keys in chunks] == [32, 9]
    assert [key for _, chunk_keys in chunks for key in chunk_keys] == keys


def test_checkers_reject_lost_keys_duplicates_and_oversized_unclaimed_shards() -> None:
    parent = row("big", 40)
    plan, by_parent, _ = split_shard_rows([parent], claimed=frozenset())
    check_split_coverage([parent], by_parent)
    check_shard_sizes(plan)

    lost = [dict(child) for child in by_parent["big"]]
    lost[-1]["task_keys"] = lost[-1]["task_keys"][:-1]
    lost[-1]["task_ids"] = lost[-1]["task_ids"][:-1]
    with pytest.raises(ValueError, match="covers"):
        check_split_coverage([parent], {"big": lost})

    duplicated = [dict(child) for child in by_parent["big"]]
    duplicated[-1]["task_keys"] = list(duplicated[0]["task_keys"])
    with pytest.raises(ValueError, match="appears in"):
        check_split_coverage([parent], {"big": duplicated})

    with pytest.raises(ValueError, match="exceed"):
        check_shard_sizes([parent])
    check_shard_sizes([parent], claimed={"big"})
