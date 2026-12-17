# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble the checkpointed tries into one table and report the campaign's numbers."""

import argparse
import gzip
import io
import json
import logging
import statistics
from collections import Counter, defaultdict
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome

from experiments.mathtir_teacher_rollouts import common, records

logger = logging.getLogger(__name__)

LENGTH_STOPS = frozenset({"length", "budget_reached"})


def read_tries(root: str) -> dict[records.AttemptKey, list[records.RolloutRecord]]:
    """Every try on disk, grouped by attempt."""
    grouped: dict[records.AttemptKey, list[records.RolloutRecord]] = defaultdict(list)
    for url in sorted(str(path) for path in StoragePath(f"{root.rstrip('/')}/task=*/attempt=*/try=*").glob()):
        with StoragePath(url).open("rb") as handle:
            record = records.RolloutRecord(**json.loads(gzip.decompress(handle.read())))
        records.lift_reasoning(record.conversations)
        grouped[records.AttemptKey(record.task_id, record.attempt)].append(record)
    return grouped


def best_try(tries: list[records.RolloutRecord]) -> records.RolloutRecord:
    """The kept try if there is one, else the last try that ran."""
    kept = [record for record in tries if record.kept]
    return (kept or sorted(tries, key=lambda record: record.try_index))[-1]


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


def selected_records(grouped: dict[records.AttemptKey, list[records.RolloutRecord]]) -> list[records.RolloutRecord]:
    return [best_try(tries) for _, tries in sorted(grouped.items(), key=lambda item: (item[0].task_id, item[0].attempt))]


def report(chosen: list[records.RolloutRecord]) -> dict[str, Any]:
    """The campaign's counts: solves, solve@8, tool use, length stops, tokens, and unsolved tasks."""
    by_task: dict[str, list[records.RolloutRecord]] = defaultdict(list)
    for record in chosen:
        by_task[record.task_id].append(record)
    attempts = len(chosen)
    graded = [record for record in chosen if record.grade_status == Outcome.GRADED.value]
    solved = [record for record in chosen if record.solved]
    tasks_solved = {record.task_id for record in solved}
    unsolved = sorted(task for task in by_task if task not in tasks_solved)
    counts = Counter(record.stop_reason or "none" for record in chosen)
    solves_per_task = Counter(sum(1 for record in items if record.solved) for items in by_task.values())
    complete = [items for items in by_task.values() if len(items) == common.ATTEMPTS_PER_TASK]
    statuses = Counter(record.grade_status for record in chosen)
    return {
        "tasks": len(by_task),
        "attempts": attempts,
        "graded_attempts": len(graded),
        "solves": len(solved),
        "solve_rate": len(solved) / attempts if attempts else 0.0,
        "tasks_solved": len(tasks_solved),
        "solve_at_8": len(tasks_solved) / len(by_task) if by_task else 0.0,
        "solve_at_8_complete_tasks": (
            sum(1 for items in complete if any(record.solved for record in items)) / len(complete) if complete else 0.0
        ),
        "complete_tasks": len(complete),
        "mean_solves_per_task": (
            statistics.mean([sum(1 for record in items if record.solved) for items in by_task.values()])
            if by_task
            else 0.0
        ),
        "tasks_per_solve_count": {str(count): total for count, total in sorted(solves_per_task.items())},
        "tasks_with_zero_solves": len(unsolved),
        "attempts_with_tool_calls": sum(1 for record in chosen if record.tool_calls),
        "tool_calls_total": sum(record.tool_calls for record in chosen),
        "tool_calls_per_attempt": statistics.mean([record.tool_calls for record in chosen]) if chosen else 0.0,
        "turns_per_attempt": statistics.mean([record.turns for record in chosen]) if chosen else 0.0,
        "length_stops": (
            sum(1 for record in chosen if record.stop_reason in LENGTH_STOPS)
            + sum(1 for record in chosen if LENGTH_STOPS & set(record.finish_reasons))
        ),
        "attempts_per_stop_reason": dict(counts),
        "attempts_per_grade_status": dict(statuses),
        "prompt_tokens": sum(record.prompt_tokens for record in chosen),
        "completion_tokens": sum(record.completion_tokens for record in chosen),
        "median_attempt_seconds": statistics.median([record.duration_seconds for record in chosen]) if chosen else 0.0,
        "attempts_per_task": {
            task: len(items) for task, items in sorted(by_task.items()) if len(items) != common.ATTEMPTS_PER_TASK
        },
        "unsolved_tasks": [
            {
                "task_id": task,
                "attempts": len(by_task[task]),
                "best_reward": max((record.grade_reward or 0.0) for record in by_task[task]),
                "stop_reasons": sorted({record.stop_reason or "none" for record in by_task[task]}),
            }
            for task in unsolved
        ],
        "commits": sorted({record.commit for record in chosen if record.commit}),
        "jobs": sorted({record.job_id for record in chosen if record.job_id}),
        "servers": sorted({record.server.get("endpoint_name") or "" for record in chosen}),
        "models": sorted({record.server.get("model") or "" for record in chosen}),
    }


def write_parquet(rows: list[dict[str, Any]], output: str) -> str:
    table = pa.Table.from_pylist(rows)
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="zstd")
    url = f"{output.rstrip('/')}/rollouts.parquet"
    with StoragePath(url).open("wb") as handle:
        handle.write(buffer.getvalue())
    logger.info("%s holds %d rows in %d bytes", url, table.num_rows, buffer.getbuffer().nbytes)
    return url


def buffer_bytes(url: str) -> int:
    filesystem, path = url_to_fs(url)
    return int(filesystem.info(path)["size"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[assemble] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--tries-root", default=common.TRIES)
    parser.add_argument("--output", default=common.OUTPUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--totals", action="store_true", help="Print only the campaign totals, on one line.")
    args = parser.parse_args()
    grouped = read_tries(args.tries_root)
    chosen = selected_records(grouped)
    logger.info("%d attempts across %d tasks", len(chosen), len({record.task_id for record in chosen}))
    summary = report(chosen)
    if args.write:
        url = write_parquet([row(record) for record in chosen], args.output)
        logger.info("wrote %s", url)
        summary["parquet"] = url
        summary["parquet_bytes"] = buffer_bytes(url)
        with StoragePath(f"{args.output.rstrip('/')}/report.json").open("wb") as handle:
            handle.write(json.dumps(summary, indent=2, sort_keys=True).encode())
    if args.totals:
        keys = ("tasks", "attempts", "solves", "solve_rate", "completion_tokens", "prompt_tokens", "length_stops")
        print(json.dumps({key: summary[key] for key in keys}, sort_keys=True), flush=True)
        return
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
