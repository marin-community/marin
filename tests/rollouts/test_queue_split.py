# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.seed_rollouts.autobalance.queue_build import check_split_coverage, split_rows


def row(shard_id: str, tasks: int, **extra: object) -> dict:
    return {
        "shard_id": shard_id,
        "task_ids": [f"id-{index}" for index in range(tasks)],
        "task_keys": [f"{shard_id}-key-{index}" for index in range(tasks)],
        **extra,
    }


def test_split_rows_chunks_unclaimed_shards_and_leaves_claimed_ones() -> None:
    rows = [row("big", 70, backend="local"), row("held", 70), row("small", 5)]
    split, by_parent, summary = split_rows(rows, target_tasks=32, min_tasks=50, claimed={"held"})

    check_split_coverage([rows[0], rows[2]], {"big": by_parent["big"]})
    assert summary == {"target_tasks": 32, "min_tasks": 50, "parents_split": 1, "child_shards": 3}
    assert [len(entry["task_keys"]) for entry in by_parent["big"]] == [32, 32, 6]
    assert {entry["shard_id"] for entry in split} == {"big--s001", "big--s002", "big--s003", "held", "small"}
    assert all(entry["backend"] == "local" for entry in by_parent["big"])
    assert [key for entry in by_parent["big"] for key in entry["task_keys"]] == rows[0]["task_keys"]


def test_check_split_coverage_rejects_a_dropped_or_duplicated_task_key() -> None:
    parent = row("big", 40)
    good = {
        entry["shard_id"]: entry for entry in split_rows([parent], target_tasks=32, min_tasks=1, claimed=set())[1]["big"]
    }
    check_split_coverage([parent], {"big": list(good.values())})

    dropped = {key: dict(value) for key, value in good.items()}
    dropped["big--s002"]["task_keys"] = dropped["big--s002"]["task_keys"][:-1]
    dropped["big--s002"]["task_ids"] = dropped["big--s002"]["task_ids"][:-1]
    with pytest.raises(ValueError, match="covers"):
        check_split_coverage([parent], {"big": list(dropped.values())})

    duplicated = {key: dict(value) for key, value in good.items()}
    duplicated["big--s002"]["task_keys"] = list(good["big--s001"]["task_keys"])
    with pytest.raises(ValueError, match="appears in"):
        check_split_coverage([parent], {"big": list(duplicated.values())})
