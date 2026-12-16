# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa

from experiments.post_training.task_curation.scripts.big_mochi_polaris_drops import (
    ReviewedDrop,
    drop_table,
)


def _task(task_id: str, source_row: str) -> dict:
    spec = {"id": task_id, "source": {"row": source_row}}
    return {"id": task_id, "task_spec": json.dumps(spec)}


def test_drop_table_uses_the_drops_it_is_given_and_skips_the_base():
    # The builder now serves one drop list per source, so the call must add the drops it is given,
    # not the module's Polaris list, and must leave rows the base already drops alone.
    release = pa.table(
        {
            "id": ["stem-a", "stem-b"],
            "task_spec": [json.dumps(_task("stem-a", "row:1")["id"]), _task("stem-b", "row:2")["task_spec"]],
        }
    )
    base = pa.table({"task_spec": [_task("stem-a", "row:1")["task_spec"]]})
    drops = (
        ReviewedDrop("stem-a", "row:1", "already dropped", "review"),
        ReviewedDrop("stem-b", "row:2", "new", "review"),
    )

    table, added = drop_table(base, release, drops)

    assert [drop.task_id for drop in added] == ["stem-b"]
    assert table.num_rows == 2
