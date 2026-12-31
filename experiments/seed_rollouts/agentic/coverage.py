# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit seed rollout coverage and emit a manifest for idle agentic cells."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome


@dataclass(frozen=True)
class Queue:
    mode: str
    manifest: str
    root: str
    supplemental_rollouts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChatAssignment:
    root: str
    region: str
    endpoint: str
    config: str
    driver: str | None = None

    @property
    def roots(self) -> tuple[str, ...]:
        if self.driver == "medix-native":
            return self.root, f"{self.root}-grade"
        return (self.root,)


def table(path: str) -> pa.Table:
    with StoragePath(path).open("rb") as stream:
        return pq.read_table(stream)


def has_output(path: StoragePath, *, needs_grade: bool) -> bool:
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        columns = ["outcome", "grade"] if needs_grade else ["outcome"]
        if not set(columns) <= set(parquet.schema_arrow.names):
            return False
        for batch in parquet.iter_batches(batch_size=256, columns=columns):
            completed = pc.equal(batch.column("outcome"), str(Outcome.GRADED))
            if needs_grade:
                completed = pc.and_(completed, pc.is_finite(batch.column("grade")))
            if pc.any(completed).as_py():
                return True
        return False


def chat_assignments(root: str) -> dict[str, list[ChatAssignment]]:
    """Map canonical chat shards to the slot roots assigned to run them."""
    queue_directory = StoragePath(f"{root}/queues")
    if not queue_directory.exists():
        return {}
    files = [path for path in queue_directory.ls() if path.name.endswith(".json")]
    assignments = defaultdict(list)
    with ThreadPoolExecutor(max_workers=12) as executor:
        for path, payload in zip(files, executor.map(lambda path: json.loads(path.read_text()), files), strict=True):
            slot = path.name.removesuffix(".json")
            assignment = ChatAssignment(
                f"/benfeuer/seedroll-chat-{slot}",
                payload["region"],
                payload["endpoint"],
                payload["config"],
                payload.get("driver"),
            )
            for shard in payload["shards"]:
                assignments[shard["shard_id"]].append(assignment)
    return dict(assignments)


def assigned_agentic_shards(slot: tuple[str, str, str]) -> list[str]:
    """Read the shard IDs assigned to one active runner's manifest and stream."""
    manifest, teacher, stream = slot
    filters = [("teacher", "=", teacher), ("runner_stream", "=", int(stream))]
    with StoragePath(manifest).open("rb") as source:
        return pq.read_table(source, filters=filters, columns=["shard_id"]).column("shard_id").to_pylist()


def audit_queue(
    queue: Queue,
    teachers: list[str],
    expected: set[str],
    repair: frozenset[str],
    active_roots: frozenset[str],
    ungraded: frozenset[str],
    source_teachers: dict[str, set[str]] | None = None,
    agentic_assigned: frozenset[str] = frozenset(),
    source_shard_prefixes: dict[str, str] | None = None,
    chat_repair_shard_prefixes: dict[str, str] | None = None,
) -> tuple[pa.Schema, list[tuple[tuple[str, str], str, dict[str, Any] | None]]]:
    """Report uncovered cells and choose one existing shard for each idle eligible cell."""
    manifest = table(queue.manifest)
    planned = defaultdict(list)
    source_shard_prefixes = source_shard_prefixes or {}
    chat_repair_shard_prefixes = chat_repair_shard_prefixes or {}
    for shard in manifest.to_pylist():
        source = shard["source"]
        prefix = source_shard_prefixes.get(source, "")
        if shard["shard_id"].startswith(prefix):
            planned[source, shard["teacher"]].append(shard)
    rollout_dir = StoragePath(f"{queue.root}/rollouts")
    ledger_dir = StoragePath(f"{queue.root}/ledger")
    result_names = {path.name for path in rollout_dir.ls()} if rollout_dir.exists() else set()
    supplemental = defaultdict(list)
    for root in queue.supplemental_rollouts:
        directory = StoragePath(f"{root}/rollouts")
        for path in directory.ls():
            supplemental[path.name].append(path)
    receipt_names = {path.name for path in ledger_dir.ls()} if queue.mode == "agentic" and ledger_dir.exists() else set()
    assignments = chat_assignments(queue.root) if queue.mode == "chat" else {}
    source_teachers = source_teachers or {}
    cells = sorted((source, teacher) for source in expected for teacher in source_teachers.get(source, teachers))

    def inspect(cell: tuple[str, str]) -> tuple[tuple[str, str], str, dict[str, Any] | None]:
        source, _ = cell
        shards = sorted(planned.get(cell, ()), key=lambda row: (row["pass"], row["queue_position"], row["shard_id"]))
        if not shards:
            return cell, "unplanned", None
        for shard in shards:
            name = f"{shard['shard_id']}.parquet"
            outputs = list(supplemental.get(name, ()))
            if name in result_names:
                outputs.insert(0, StoragePath(f"{queue.root}/rollouts/{name}"))
            if any(has_output(path, needs_grade=source not in ungraded) for path in outputs):
                return cell, "covered", None
        if queue.mode == "chat":
            owners = {
                root for shard in shards for owner in assignments.get(shard["shard_id"], ()) for root in owner.roots
            }
            if not owners:
                return cell, "unassigned", None
            if owners.intersection(active_roots):
                return cell, "queued", None
            if source in repair:
                repair_prefix = chat_repair_shard_prefixes.get(source, "")
                for shard in shards:
                    shard_id = shard["shard_id"]
                    if not shard_id.startswith(repair_prefix):
                        continue
                    choices = assignments.get(shard_id, ())
                    if choices and f"{shard_id}.parquet" not in result_names:
                        owner = min(choices, key=lambda assignment: assignment.root)
                        return (
                            cell,
                            "idle",
                            {
                                "teacher": shard["teacher"],
                                "region": owner.region,
                                "endpoint": owner.endpoint,
                                "config": owner.config,
                                "driver": owner.driver,
                                "shard": {
                                    "shard_id": shard_id,
                                    "pass": shard["pass"],
                                    "n_tasks": len(shard["task_keys"]),
                                },
                            },
                        )
            return cell, "idle", None
        retryable_shard = None
        for shard in shards:
            receipt = f"{shard['shard_id']}.json"
            if receipt in receipt_names:
                ledger = json.loads(StoragePath(f"{queue.root}/ledger/{receipt}").read_text())
                if ledger.get("root") in active_roots and ledger["state"] in {"running", "partial"}:
                    return cell, "running", None
                if retryable_shard is None and ledger["state"] in {"running", "partial"}:
                    retryable_shard = shard
        if any(shard["shard_id"] in agentic_assigned for shard in shards):
            return cell, "queued", None
        if source not in repair:
            return cell, "no_output", None
        candidate = next(
            (shard for shard in shards if f"{shard['shard_id']}.parquet" not in result_names), retryable_shard
        )
        if not candidate:
            return cell, "no_graded_output", None
        return cell, "idle", candidate

    with ThreadPoolExecutor(max_workers=16) as executor:
        return manifest.schema, list(executor.map(inspect, cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agentic-manifest", required=True)
    parser.add_argument("--agentic-root", required=True)
    parser.add_argument("--agentic-supplemental-rollouts", action="append", default=[], metavar="ROOT")
    parser.add_argument("--agentic-source-shard-prefix", action="append", default=[], metavar="SOURCE=PREFIX")
    parser.add_argument("--chat-manifest", required=True)
    parser.add_argument("--chat-root", required=True)
    parser.add_argument("--teachers", nargs="+", required=True)
    parser.add_argument("--expected-agentic", action="append", default=[])
    parser.add_argument("--expected-chat", action="append", default=[])
    parser.add_argument("--source-teacher", action="append", default=[], metavar="SOURCE=TEACHER")
    parser.add_argument("--auto-queue-source", action="append", default=[])
    parser.add_argument("--auto-queue-chat-source", action="append", default=[])
    parser.add_argument(
        "--chat-repair-source-shard-prefix",
        action="append",
        default=[],
        metavar="SOURCE=PREFIX",
        help="Restrict automatically repaired chat shards for this source to the given prefix.",
    )
    parser.add_argument("--chat-repair-prefix")
    parser.add_argument("--active-root", action="append", default=[])
    parser.add_argument(
        "--agentic-active-slot", action="append", nargs=3, default=[], metavar=("MANIFEST", "TEACHER", "STREAM")
    )
    parser.add_argument("--ungraded-chat-source", action="append", default=[])
    parser.add_argument("--repair-manifest", required=True)
    parser.add_argument("--local-repair-manifest")
    parser.add_argument("--local-agentic-source", action="append", default=[])
    arguments = parser.parse_args()
    if arguments.auto_queue_chat_source and not arguments.chat_repair_prefix:
        parser.error("--auto-queue-chat-source requires --chat-repair-prefix")
    if arguments.local_agentic_source and not arguments.local_repair_manifest:
        parser.error("--local-agentic-source requires --local-repair-manifest")
    source_teachers: dict[str, set[str]] = defaultdict(set)
    for item in arguments.source_teacher:
        source, separator, teacher = item.rpartition("=")
        if not separator or not source or teacher not in arguments.teachers:
            parser.error(f"Invalid source teacher {item!r}")
        source_teachers[source].add(teacher)
    agentic_source_prefixes: dict[str, str] = {}
    chat_repair_prefixes: dict[str, str] = {}
    for items, prefixes in (
        (arguments.agentic_source_shard_prefix, agentic_source_prefixes),
        (arguments.chat_repair_source_shard_prefix, chat_repair_prefixes),
    ):
        for item in items:
            source, separator, prefix = item.rpartition("=")
            if not separator or not source or not prefix or source in prefixes:
                parser.error(f"Invalid or repeated source shard prefix {item!r}")
            prefixes[source] = prefix
    configure_coreweave_s3()
    with ThreadPoolExecutor(max_workers=8) as executor:
        active_manifests = {tuple(slot) for slot in arguments.agentic_active_slot}
        active_shards = frozenset(
            shard for group in executor.map(assigned_agentic_shards, active_manifests) for shard in group
        )
    queues = (
        Queue(
            "agentic", arguments.agentic_manifest, arguments.agentic_root, tuple(arguments.agentic_supplemental_rollouts)
        ),
        Queue("chat", arguments.chat_manifest, arguments.chat_root),
    )
    gap_rows = []
    schema = None
    queueable = []
    local_queueable = []
    local_sources = frozenset(arguments.local_agentic_source)
    chat_repairs = defaultdict(list)
    for queue in queues:
        with StoragePath(queue.manifest).open("rb") as stream:
            expected = set(pq.read_table(stream, columns=["source"]).column("source").to_pylist())
        expected.update(arguments.expected_agentic if queue.mode == "agentic" else arguments.expected_chat)
        result_schema, cells = audit_queue(
            queue,
            arguments.teachers,
            expected,
            frozenset(arguments.auto_queue_source if queue.mode == "agentic" else arguments.auto_queue_chat_source),
            frozenset(arguments.active_root),
            frozenset(arguments.ungraded_chat_source) if queue.mode == "chat" else frozenset(),
            source_teachers,
            active_shards,
            source_shard_prefixes=agentic_source_prefixes if queue.mode == "agentic" else None,
            chat_repair_shard_prefixes=chat_repair_prefixes if queue.mode == "chat" else None,
        )
        if queue.mode == "agentic":
            schema = result_schema
        for (source, teacher), state, candidate in cells:
            if state == "covered":
                continue
            gap_rows.append({"mode": queue.mode, "source": source, "teacher": teacher, "state": state})
            if candidate:
                if queue.mode == "agentic":
                    target = local_queueable if source in local_sources else queueable
                    target.append(candidate)
                else:
                    group = (
                        candidate["teacher"],
                        candidate["region"],
                        candidate["endpoint"],
                        candidate["config"],
                        candidate["driver"] or "",
                    )
                    chat_repairs[group].append(candidate["shard"])
    with StoragePath(arguments.repair_manifest).open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(queueable, schema=schema), stream)
    if arguments.local_repair_manifest:
        with StoragePath(arguments.local_repair_manifest).open("wb") as stream:
            pq.write_table(pa.Table.from_pylist(local_queueable, schema=schema), stream)
    chat_slots = []
    for index, ((teacher, region, endpoint, config, driver), shards) in enumerate(sorted(chat_repairs.items())):
        slot = f"{arguments.chat_repair_prefix}-{index}"
        path = StoragePath(f"{arguments.chat_root}/queues/{slot}.json")
        document = {"teacher": teacher, "region": region, "endpoint": endpoint, "config": config, "shards": shards}
        if driver:
            document["driver"] = driver
        path.write_text(json.dumps(document))
        chat_slots.append({"slot": slot, "teacher": teacher, "region": region, "endpoint": endpoint, "driver": driver})
    print(
        json.dumps(
            {
                "missing_cells": gap_rows,
                "repair_teachers": sorted({row["teacher"] for row in queueable}),
                "repair_slots": sorted({f"{row['teacher']}:{row['runner_stream']}" for row in queueable}),
                "repair_shards": len(queueable),
                "local_repair_slots": sorted({f"{row['teacher']}:{row['runner_stream']}" for row in local_queueable}),
                "local_repair_shards": len(local_queueable),
                "chat_repair_slots": chat_slots,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if gap_rows:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
