# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble the checkpointed tries into one table and report the campaign's numbers.

Both passes stream one attempt at a time: the campaign holds eleven thousand rollouts of long
conversations, which does not fit in memory at once.
"""

import argparse
import itertools
import json
import logging
import statistics
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome

from experiments.mathtir_teacher_rollouts import common, records

logger = logging.getLogger(__name__)

LENGTH_STOPS = frozenset({"length", "budget_reached"})
ROW_SCHEMA = pa.schema(
    [
        pa.field("task_id", pa.string()),
        pa.field("task_sha256", pa.string()),
        pa.field("task_index", pa.int32()),
        pa.field("source_dataset", pa.string()),
        pa.field("source_revision", pa.string()),
        pa.field("attempt", pa.int32()),
        pa.field("try_index", pa.int32()),
        pa.field("rollout_id", pa.string()),
        pa.field("status", pa.string()),
        pa.field("stop_reason", pa.string()),
        pa.field("ended_on_length", pa.bool_()),
        pa.field("has_length_turn", pa.bool_()),
        pa.field("turns", pa.int32()),
        pa.field("tool_calls", pa.int32()),
        pa.field("finish_reasons", pa.list_(pa.string())),
        pa.field("prompt_tokens", pa.int64()),
        pa.field("completion_tokens", pa.int64()),
        pa.field("grade_status", pa.string()),
        pa.field("grade_reward", pa.float64()),
        pa.field("grade_error", pa.string()),
        pa.field("grade_source", pa.string()),
        pa.field("failure", pa.string()),
        pa.field("grade_diagnostics", pa.string()),
        pa.field("metrics", pa.string()),
        pa.field("sampling", pa.string()),
        pa.field("server", pa.string()),
        pa.field("tool_definitions", pa.string()),
        pa.field("conversations", pa.string()),
        pa.field("messages", pa.string()),
        pa.field("started_at", pa.string()),
        pa.field("duration_seconds", pa.float64()),
        pa.field("job_id", pa.string()),
        pa.field("commit", pa.string()),
        pa.field("notes", pa.string()),
    ]
)
BATCH = 200
COPY_BLOCK = 8 << 20


def try_urls(root: str) -> dict[records.AttemptKey, list[str]]:
    """Every checkpointed try of every attempt, grouped by attempt."""
    grouped: dict[records.AttemptKey, list[str]] = defaultdict(list)
    for path in StoragePath(f"{root.rstrip('/')}/task=*/attempt=*/try=*").glob():
        task_id, attempt, _, _ = records.parse_part_url(str(path))
        grouped[records.AttemptKey(task_id, attempt)].append(str(path))
    return grouped


def best_try(urls: list[str]) -> records.RolloutRecord:
    """The kept try if there is one, else the last try that ran."""
    kept: list[records.RolloutRecord] = []
    latest: records.RolloutRecord | None = None
    for url in sorted(urls):
        record = records.read_record(url)
        if record.kept:
            kept.append(record)
        latest = record
    assert latest is not None
    return (kept or [latest])[-1]


def iter_best(root: str) -> Iterator[records.RolloutRecord]:
    for _, urls in sorted(try_urls(root).items()):
        record = best_try(urls)
        records.lift_reasoning(record.conversations)
        yield record


def row(record: records.RolloutRecord) -> dict[str, Any]:
    return {
        "task_id": record.task_id,
        "task_sha256": record.task_sha256,
        "task_index": record.task_index,
        "source_dataset": record.source_dataset,
        "source_revision": record.source_revision,
        "attempt": record.attempt,
        "try_index": record.try_index,
        "rollout_id": record.rollout_id,
        "status": record.status,
        "stop_reason": record.stop_reason,
        "ended_on_length": record.stop_reason in LENGTH_STOPS,
        "has_length_turn": bool(LENGTH_STOPS & set(record.finish_reasons)),
        "turns": record.turns,
        "tool_calls": record.tool_calls,
        "finish_reasons": record.finish_reasons,
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
        "grade_status": record.grade_status,
        "grade_reward": record.grade_reward,
        "grade_error": record.grade_error,
        "grade_source": record.grade_source,
        "failure": _json(record.failure),
        "grade_diagnostics": _json(record.grade_diagnostics),
        "metrics": _json(record.metrics),
        "sampling": _json(record.sampling),
        "server": _json(record.server),
        "tool_definitions": _json(record.tool_definitions),
        "conversations": _json(record.conversations),
        "messages": _json([message for conversation in record.conversations for message in conversation["messages"]]),
        "started_at": record.started_at,
        "duration_seconds": record.duration_seconds,
        "job_id": record.job_id,
        "commit": record.commit,
        "notes": _json(record.notes),
    }


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def summary(iterator: Iterator[records.RolloutRecord]) -> dict[str, Any]:
    """The campaign's counts, accumulated one attempt at a time."""
    tasks: Counter = Counter()
    solves: Counter = Counter()
    best_reward: dict[str, float] = {}
    stops_by_task: dict[str, set[str]] = defaultdict(set)
    stop_reasons: Counter = Counter()
    statuses: Counter = Counter()
    attempts = graded = solved = tool_calls_total = with_tools = 0
    turns = 0
    length_stops = ending_on_length = with_length_turn = 0
    prompt_tokens = completion_tokens = 0
    durations: list[float] = []
    commits: set[str] = set()
    jobs: set[str] = set()
    servers: set[str] = set()
    models: set[str] = set()
    for record in iterator:
        attempts += 1
        tasks[record.task_id] += 1
        stop_reasons[record.stop_reason or "none"] += 1
        statuses[record.grade_status] += 1
        turns += record.turns
        tool_calls_total += record.tool_calls
        with_tools += 1 if record.tool_calls else 0
        prompt_tokens += record.prompt_tokens
        completion_tokens += record.completion_tokens
        durations.append(record.duration_seconds)
        stops_by_task[record.task_id].add(record.stop_reason or "none")
        best_reward[record.task_id] = max(best_reward.get(record.task_id, 0.0), record.grade_reward or 0.0)
        if record.grade_status == Outcome.GRADED.value:
            graded += 1
        if record.solved:
            solved += 1
            solves[record.task_id] += 1
        if record.stop_reason in LENGTH_STOPS:
            ending_on_length += 1
            length_stops += 1
        if LENGTH_STOPS & set(record.finish_reasons):
            with_length_turn += 1
            length_stops += 1
        if record.commit:
            commits.add(record.commit)
        if record.job_id:
            jobs.add(record.job_id)
        servers.add(record.server.get("endpoint_name") or "")
        models.add(record.server.get("model") or "")
    attempted_tasks = len(tasks)
    complete = [task for task, count in tasks.items() if count == common.ATTEMPTS_PER_TASK]
    unsolved = sorted(task for task in tasks if not solves[task])
    return {
        "tasks": attempted_tasks,
        "attempts": attempts,
        "graded_attempts": graded,
        "solves": solved,
        "solve_rate": solved / attempts if attempts else 0.0,
        "tasks_solved": attempted_tasks - len(unsolved),
        "solve_at_8": (attempted_tasks - len(unsolved)) / attempted_tasks if attempted_tasks else 0.0,
        "solve_at_8_complete_tasks": sum(1 for task in complete if solves[task]) / len(complete) if complete else 0.0,
        "complete_tasks": len(complete),
        "mean_solves_per_task": statistics.mean([solves[task] for task in tasks]) if tasks else 0.0,
        "tasks_per_solve_count": {
            str(count): total for count, total in sorted(Counter(solves[task] for task in tasks).items())
        },
        "tasks_with_zero_solves": len(unsolved),
        "attempts_with_tool_calls": with_tools,
        "tool_calls_total": tool_calls_total,
        "tool_calls_per_attempt": tool_calls_total / attempts if attempts else 0.0,
        "turns_per_attempt": turns / attempts if attempts else 0.0,
        "length_stops": length_stops,
        "attempts_ending_on_length": ending_on_length,
        "attempts_with_a_length_turn": with_length_turn,
        "attempts_per_stop_reason": dict(stop_reasons),
        "attempts_per_grade_status": dict(statuses),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "median_attempt_seconds": statistics.median(durations) if durations else 0.0,
        "attempts_per_task": {task: count for task, count in sorted(tasks.items()) if count != common.ATTEMPTS_PER_TASK},
        "unsolved_tasks": [
            {
                "task_id": task,
                "attempts": tasks[task],
                "best_reward": best_reward[task],
                "stop_reasons": sorted(stops_by_task[task]),
            }
            for task in unsolved
        ],
        "commits": sorted(commits),
        "jobs": sorted(jobs),
        "servers": sorted(servers),
        "models": sorted(models),
    }


def write_parquet(root: str, output: str) -> tuple[str, int, int]:
    """Write one parquet release, streaming batches from a local file to object storage."""
    url = f"{output.rstrip('/')}/rollouts.parquet"
    rows = 0
    with tempfile.TemporaryDirectory(prefix="mathtir-assemble-") as directory:
        local = Path(directory) / "rollouts.parquet"
        writer: pq.ParquetWriter | None = None
        for batch in itertools.batched(iter_best(root), BATCH):
            table = pa.Table.from_pylist([row(record) for record in batch], schema=ROW_SCHEMA)
            if writer is None:
                writer = pq.ParquetWriter(local, ROW_SCHEMA, compression="zstd")
            writer.write_table(table)
            rows += table.num_rows
        assert writer is not None
        writer.close()
        with local.open("rb") as handle, StoragePath(url).open("wb") as target:
            while block := handle.read(COPY_BLOCK):
                target.write(block)
        size = local.stat().st_size
    logger.info("%s holds %d rows in %d bytes", url, rows, size)
    return url, rows, size


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[assemble] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--tries-root", default=common.TRIES)
    parser.add_argument("--output", default=common.OUTPUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--totals", action="store_true", help="Print only the campaign totals, on one line.")
    args = parser.parse_args()
    result = summary(iter_best(args.tries_root))
    logger.info("%d attempts across %d tasks", result["attempts"], result["tasks"])
    if args.write:
        url, rows, size = write_parquet(args.tries_root, args.output)
        result["parquet"] = url
        result["parquet_rows"] = rows
        result["parquet_bytes"] = size
        with StoragePath(f"{args.output.rstrip('/')}/report.json").open("wb") as handle:
            handle.write(json.dumps(result, indent=2, sort_keys=True).encode())
    if args.totals:
        keys = ("tasks", "attempts", "solves", "solve_rate", "completion_tokens", "prompt_tokens", "length_stops")
        print(json.dumps({key: result[key] for key in keys}, sort_keys=True), flush=True)
        return
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
