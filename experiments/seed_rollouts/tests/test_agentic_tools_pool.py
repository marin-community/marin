# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seed_rollouts.agentic_tools import build_pool


def test_sysbench_relations_use_the_ifeval_vocabulary():
    assert build_pool._sysbench_constraint(
        "detectable_format:number_bullet_lists", {"relation": "equal to", "num_bullets": 2}
    ).params == {"relation": "equal", "num_bullets": 2}
    assert build_pool._sysbench_constraint(
        "detectable_format:number_bullet_lists", {"relation": "less_than", "num_bullets": 1}
    ).params == {"relation": "less than", "num_bullets": 1}
    assert build_pool._sysbench_constraint(
        "detectable_format:numbered_list", {"relation": "equal to", "num_numbered_items": 5}
    ).params == {"relation": "equal", "num_numbered_items": 5}
    assert build_pool._sysbench_constraint(
        "keywords:frequency", {"keyword": "cat", "relation": "equal to", "frequency": 2}
    ).params == {"keyword": "cat", "relation": "equal", "frequency": 2}
    assert build_pool._sysbench_constraint(
        "change_case:capital_word_frequency", {"capital_relation": "less_than", "capital_frequency": 2}
    ).params == {"capital_relation": "less than", "capital_frequency": 2}
    assert build_pool._sysbench_constraint(
        "keywords:letter_frequency", {"letter": "z", "let_relation": "equal to", "let_frequency": 2}
    ).params == {"letter": "z", "let_relation": "equal", "let_frequency": 2}


def test_sysbench_duplicate_drops_are_typed():
    assert {
        suffix: (drop.duplicate_of, drop.defect.value) for suffix, drop in build_pool.SYSBENCH_DROPPED_TASKS.items()
    } == {
        "55453": ("54265", "exact_duplicate_task_spec"),
        "55230": ("54753", "exact_duplicate_task_spec"),
    }


def test_sysbench_duplicate_rows_are_dropped_while_representatives_stay(tmp_path):
    schema = pa.schema(
        [
            ("SOURCE", pa.string()),
            ("TASK_ID", pa.string()),
            ("POOL_TASK_KEY", pa.string()),
            ("TASK", pa.string()),
        ]
    )
    rows = [
        {
            "SOURCE": build_pool.SYSBENCH_SOURCE,
            "TASK_ID": "nvidia_nemotron_rl_sysbench_v1:54265",
            "POOL_TASK_KEY": "keep",
            "TASK": "old",
        },
        {
            "SOURCE": build_pool.SYSBENCH_SOURCE,
            "TASK_ID": "nvidia_nemotron_rl_sysbench_v1:55453",
            "POOL_TASK_KEY": "drop",
            "TASK": "duplicate",
        },
        {
            "SOURCE": build_pool.SYSBENCH_SOURCE,
            "TASK_ID": "nvidia_nemotron_rl_sysbench_v1:54753",
            "POOL_TASK_KEY": "keep2",
            "TASK": "old",
        },
        {
            "SOURCE": build_pool.SYSBENCH_SOURCE,
            "TASK_ID": "nvidia_nemotron_rl_sysbench_v1:55230",
            "POOL_TASK_KEY": "drop2",
            "TASK": "duplicate",
        },
        {
            "SOURCE": "nvidia/Nemotron-RL-SysBench-v2",
            "TASK_ID": "other:55453",
            "POOL_TASK_KEY": "other",
            "TASK": "keep",
        },
    ]
    path = tmp_path / "pool.parquet"
    counts, dropped = build_pool._write_parquet(
        path,
        schema,
        [pa.RecordBatch.from_pylist(rows, schema=schema)],
        updates={"keep": {"TASK": "repaired"}},
    )
    table = pq.read_table(path)
    assert table["POOL_TASK_KEY"].to_pylist() == ["keep", "keep2", "other"]
    assert table["TASK"].to_pylist() == ["repaired", "old", "keep"]
    assert counts == {build_pool.SYSBENCH_SOURCE: 1}
    assert dropped == {build_pool.SYSBENCH_SOURCE: 2}
