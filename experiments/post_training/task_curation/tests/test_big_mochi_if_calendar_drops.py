# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.task_curation.scripts.big_mochi_if_calendar_drops import (
    ReviewedDrop,
    drop_table,
)


def _record(task_id: str, source_row: str) -> tuple[str, str]:
    return json.dumps({"id": task_id, "source": {"row": source_row}}), (
        "laion__nemotron-gym-instruction-following-calendar-v3/tasks.parquet:" + source_row
    )


def test_drop_table_keeps_only_the_drops_in_order():
    records = {
        "task-b": _record("task-b", "20"),
        "task-a": _record("task-a", "10"),
        "kept": _record("kept", "30"),
    }
    drops = (
        ReviewedDrop("task-a", "10", "first", "review"),
        ReviewedDrop("task-b", "20", "second", "review"),
    )

    table, added = drop_table(records, drops)

    assert [drop.task_id for drop in added] == ["task-a", "task-b"]
    assert [json.loads(spec)["id"] for spec in table.column("task_spec").to_pylist()] == ["task-a", "task-b"]


def test_drop_table_refuses_a_moved_source_row():
    records = {"task-a": _record("task-a", "11")}
    with pytest.raises(ValueError, match="source row"):
        drop_table(records, (ReviewedDrop("task-a", "10", "moved", "review"),))


def test_drop_table_refuses_a_missing_task():
    with pytest.raises(ValueError, match="not in the calendar source"):
        drop_table({}, (ReviewedDrop("task-a", "10", "missing", "review"),))


def test_drop_table_writes_only_the_task_spec_column():
    table, _ = drop_table({"task-a": _record("task-a", "10")}, (ReviewedDrop("task-a", "10", "one", "review"),))
    assert table.schema.names == ["task_spec"]
