# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint encoding: a kept try is terminal, and a retried try names the next index."""

import dataclasses

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.mathtir_teacher_rollouts import assemble, common, records


def _record(**overrides):
    values = dict(
        task_id="task-a",
        task_sha256="sha",
        task_index=0,
        source_dataset="source",
        source_revision="revision",
        attempt=1,
        try_index=1,
        rollout_id="rollout",
        status=records.KEPT_GRADED,
        stop_reason="stop",
        conversations=[],
        tool_definitions=[],
        turns=0,
        tool_calls=0,
        finish_reasons=[],
        prompt_tokens=0,
        completion_tokens=0,
        grade_status="graded",
        grade_reward=1.0,
        grade_error=None,
        grade_diagnostics={},
        grade_source=None,
        failure=None,
        metrics={},
        sampling={},
        server={},
        started_at="",
        duration_seconds=0.0,
        job_id="job",
        commit="commit",
    )
    return records.RolloutRecord(**{**values, **overrides})


def test_kept_and_retried_tries_parse_to_one_attempt_state():
    kept = _record(status=records.KEPT_GRADED, try_index=2)
    retried = _record(status=records.RETRIED, try_index=3)
    root = "s3://bucket/tries"

    records.configure_tries(root)
    assert records.part_path(kept) == f"{root}/task=task-a/attempt=1/try=2.kept.json.gz"
    assert records.part_path(retried) == f"{root}/task=task-a/attempt=1/try=3.json.gz"

    with_kept = records.parse_part_url(records.part_path(kept))
    without = records.parse_part_url(records.part_path(retried))
    assert with_kept == ("task-a", 1, 2, True)
    assert without == ("task-a", 1, 3, False)


def test_partial_status_is_terminal():
    assert _record(status=records.KEPT_PARTIAL).kept
    assert not _record(status=records.RETRIED).kept


def test_shards_partition_the_tasks_once():
    tasks = [
        common.SourceTask(task=type("T", (), {"id": f"task-{index}"})(), sha256="", index=index) for index in range(101)
    ]
    shards = [common.shard(tasks, index, 7) for index in range(7)]
    sizes = [len(shard) for shard in shards]
    assert min(sizes) >= 6 and max(sizes) <= 24, sizes
    assert sum(sizes) == len(tasks)
    assert sorted(task.task.id for shard in shards for task in shard) == sorted(task.task.id for task in tasks)
    assert len({task.task.id for shard in shards for task in shard}) == len(tasks)


def test_seeds_differ_between_attempts_and_retries():
    first = common.attempt_seed("task-a", 0, 1)
    assert first == common.attempt_seed("task-a", 0, 1)
    assert first != common.attempt_seed("task-a", 1, 1)
    assert first != common.attempt_seed("task-a", 0, 2)
    assert first != common.attempt_seed("task-b", 0, 1)
    assert 0 <= first < 2**31


def test_record_round_trip_keeps_every_field():
    record = dataclasses.replace(_record(), conversations=[{"messages": [{"role": "user", "content": "hi"}]}])
    assert records.RolloutRecord(**dataclasses.asdict(record)) == record


def test_reasoning_from_turn_metadata_lands_beside_its_message():
    conversation = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {}}]},
            {"role": "tool", "tool_call_id": "c", "content": "4"},
            {"role": "assistant", "content": "\\boxed{4}"},
        ],
        "steps": [
            {"message_index": 1, "metadata": {"reasoning": "think first"}},
            {"message_index": 3, "metadata": {}},
        ],
    }
    records.lift_reasoning([conversation])
    assert conversation["messages"][1]["reasoning_content"] == "think first"
    assert "reasoning_content" not in conversation["messages"][3]

    records.lift_reasoning([conversation])
    assert conversation["messages"][1]["reasoning_content"] == "think first"


def test_parquet_rows_keep_one_schema_when_fields_are_null(tmp_path):
    plain = _record()
    with_failure = _record(grade_reward=None, grade_error="boom", failure={"category": "infra"})
    local = tmp_path / "rows.parquet"
    writer = pq.ParquetWriter(local, assemble.ROW_SCHEMA, compression="zstd")
    writer.write_table(pa.Table.from_pylist([assemble.row(plain)], schema=assemble.ROW_SCHEMA))
    writer.write_table(pa.Table.from_pylist([assemble.row(with_failure)], schema=assemble.ROW_SCHEMA))
    writer.close()
    table = pq.read_table(local)
    assert table.num_rows == 2
    assert table.column("grade_error")[1].as_py() == "boom"
    assert table.column("grade_reward")[1].as_py() is None
