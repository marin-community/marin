# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure sustained repetitions in the final assistant turns of Packed long-CoT evaluations."""

import json
from collections import Counter
from itertools import batched

import click
from evalrecords.records import EvalRunRecord, read_record
from evalrecords.rollout_results import terminal_attempts
from finestore.store import DataStore
from rigging.filesystem.storage_path import StoragePath

from experiments.sft_new_mix.packed_longctx_results import (
    ATTEMPT_COLUMNS,
    GROUPS,
    LONG_COT,
    MODELS,
    comparison_markdown,
    find_records,
    measure,
)

TAIL_WINDOWS = (256, 1024, 4096, 8192)
SHINGLE_SIZE = 5
MIN_OCCURRENCES = 3
REPETITION_THRESHOLD = 0.90
TRACE_COLUMNS = (*ATTEMPT_COLUMNS, "result_blob")
BLOBS_PER_BATCH = 16
ARCHIVE_PREFIX = "s3://marin-us-east-02a/"


def has_repeating_tail(text: str) -> bool:
    """Flag a sustained tail whose five-word shingles recur at least three times."""
    words = [word.casefold() for word in text.rsplit(None, maxsplit=TAIL_WINDOWS[-1])[-TAIL_WINDOWS[-1] :]]
    if len(words) < TAIL_WINDOWS[0]:
        return False
    for window in TAIL_WINDOWS:
        tail = words[-window:]
        shingles = Counter(zip(*(tail[offset:] for offset in range(SHINGLE_SIZE)), strict=False))
        repeated = sum(count for count in shingles.values() if count >= MIN_OCCURRENCES)
        if repeated >= REPETITION_THRESHOLD * (len(tail) - SHINGLE_SIZE + 1):
            return True
        if len(words) <= window:
            break
    return False


def measure_loops(record: EvalRunRecord) -> dict[str, int]:
    """Count loop flags on archived terminal responses, with length-stop coverage."""
    if not record.results_path.startswith(ARCHIVE_PREFIX):
        raise ValueError(f"Trace scan expects an archive in US-EAST-02A for {record.run_id}")
    view = DataStore(record.results_path).read_view()
    attempts = terminal_attempts(view, columns=TRACE_COLUMNS)
    inspected = loops = inspected_length = length_loops = 0
    archived = (row for row in attempts.values() if row["result_blob"])
    for batch in batched(archived, BLOBS_PER_BATCH):
        blobs = view.read_blobs([row["result_blob"] for row in batch])
        for row in batch:
            payload = blobs.get(row["result_blob"])
            if payload is None:
                continue
            conversations = json.loads(payload).get("conversations") or []
            turn = next(
                (conversation["steps"][-1]["turn"] for conversation in reversed(conversations) if conversation["steps"]),
                None,
            )
            if turn is None:
                continue
            metadata = turn["metadata"]
            message = metadata.get("evaluation_raw_message", turn["message"])
            reasoning = message.get("reasoning_content") or message.get("reasoning") or metadata.get("reasoning")
            channels = [
                channel
                for channel in (reasoning, message.get("content"))
                if isinstance(channel, str) and channel.strip()
            ]
            if not channels:
                continue
            detected = any(has_repeating_tail(channel) for channel in channels)
            length_stopped = row["stop_reason"] == "length"
            inspected += 1
            loops += detected
            inspected_length += length_stopped
            length_loops += length_stopped and detected
    return {
        "terminal_trials": len(attempts),
        "inspected_traces": inspected,
        "loop_traces": loops,
        "length_stops": sum(row["stop_reason"] == "length" for row in attempts.values()),
        "inspected_length_traces": inspected_length,
        "loop_length_traces": length_loops,
    }


@click.command()
@click.option("--scores", required=True, help="Canonical score and length-stop receipt from both arms.")
@click.option("--output", required=True, help="Regional JSON output with trace counts.")
@click.option("--markdown", required=True, help="Regional Markdown report including trace counts.")
def main(scores: str, output: str, markdown: str) -> None:
    """Add trace measurements using the same run IDs as the score report."""
    data = json.loads(StoragePath(scores).read_text())
    missing = []
    for policy, groups in GROUPS.items():
        expected = {name for group in groups for name in group.split(",")}
        for model in ("packed", "longctx", "eot"):
            records = data.setdefault(policy, {}).setdefault(model, {})
            absent = expected - records.keys()
            if absent:
                newer = find_records(MODELS[model], policy)
                for name in sorted(absent & newer.keys()):
                    path, record = newer[name]
                    records[name] = {"record_path": path, **measure(record)}
                missing.extend(f"{policy}/{model}/{name}" for name in sorted(expected - records.keys()))

    unscanned = []
    for policy, comparisons in data.items():
        for model, records in comparisons.items():
            for name in sorted(records.keys() & set(LONG_COT)):
                summary = records[name]
                loops = measure_loops(read_record(summary["record_path"]))
                summary["trace_loops"] = loops
                click.echo(f"{policy} {model} {name} {json.dumps(loops)}")
                if model in ("packed", "longctx", "eot") and not loops["inspected_traces"]:
                    unscanned.append(f"{policy}/{model}/{name}")

    StoragePath(output).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    StoragePath(markdown).write_text(comparison_markdown(data, list(MODELS)))
    if missing or unscanned:
        raise click.ClickException(f"Partial receipt. Missing evaluations: {missing}. No trace data: {unscanned}.")


if __name__ == "__main__":
    main()
