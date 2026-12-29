# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical #155 checklist and its freshness-checked display view."""

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.client.client import IrisClient, iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import JobState
from marin.rollouts.shard_queue import TeacherQueue
from rigging.filesystem.factory import url_to_fs

from experiments.seed_rollouts.agentic.teachers import RETIRED_TEACHERS
from experiments.seed_rollouts.hublot.source_intent import SFT_ONLY_SOURCES
from experiments.seed_rollouts.hublot.store import SeedRolloutStore, normalize_teacher

logger = logging.getLogger(__name__)
COUNT_SOURCE = "Canonical queue and leases + graded archive index"
REFRESH_INTERVAL = 120
STALE_AFTER = 900
FLEET_FILE = Path(__file__).resolve().parents[1] / "autobalance" / "fleet.json"
CHAT_CHILD_REVISION = re.compile(r"(?:s(?:[0-9]+|lead[0-9]+)|chat[0-9]+-[a-f0-9]{12})")
STATES = ("finished", "partial", "unstarted", "excluded")


@dataclass(frozen=True)
class ShardStatus:
    teacher: str
    mode: str
    source: str
    state: str
    leased: bool


@dataclass(frozen=True)
class ChecklistRead:
    shards: dict[str, ShardStatus]
    queue_at: float
    archive_at: float

    @property
    def as_of(self) -> float:
        return min(self.queue_at, self.archive_at)


def _json_object(path: str) -> dict[str, Any]:
    fs, key = url_to_fs(path)
    return json.loads(fs.cat_file(key))


def _queue_status(manifests: dict[str, dict[str, Any]]) -> tuple[set[str], set[str], set[str]]:
    """Find leased, partial, and terminal canonical agentic shards across all approved queues."""
    pinned = json.loads(FLEET_FILE.read_text())
    current = _json_object(pinned["log_root"].rstrip("/") + "/feeder/fleet.json")
    if current["queue_root"] != pinned["queue_root"]:
        raise ValueError("The active fleet changed its canonical queue root")
    catalog = current["feeder"]
    receipts: set[tuple[str, str]] = set()
    for teacher, entry in catalog["queues"].items():
        receipts.update((entry["queue"], row["receipt"]) for row in entry.get("backlog", ()) if "receipt" in row)
        for routes in (catalog["routes"], pinned["feeder"]["routes"]):
            receipts.update(
                (entry["queue"], route["queue_receipt"])
                for route in routes
                if route["teacher"] == teacher and route.get("queue_receipt")
            )
    by_key: dict[tuple[str, str], set[str]] = defaultdict(set)
    for shard_id, shard in manifests.items():
        if shard["mode"] == "agentic":
            for key in shard["task_keys"]:
                by_key[shard["teacher"], key].add(shard_id)

    def receipt_queue(item: tuple[str, str]) -> tuple[str, str]:
        teacher, path = item
        return _json_object(path)["queue"], teacher

    def read_queue(item: tuple[str, str]) -> tuple[set[str], set[str], set[str]]:
        root, teacher = item
        queue = TeacherQueue(root, teacher)
        claims = set(queue.live_claims(executor=claim_reads))
        partial = queue.partial_shard_ids()
        terminal = queue.receipt_ids()
        parents = {sid: {sid} for sid in claims | partial | terminal if sid in manifests}
        unresolved = (claims | partial) - parents.keys()
        if unresolved:
            canonical_teacher = normalize_teacher(teacher)
            for entry in queue.entries():
                if entry.shard_id in unresolved:
                    parents[entry.shard_id] = {
                        sid for key in entry.row.get("task_keys", ()) for sid in by_key.get((canonical_teacher, key), ())
                    }

        def canonical(ids: set[str]) -> set[str]:
            return {parent for sid in ids for parent in parents.get(sid, ())}

        return canonical(claims), canonical(partial), canonical(terminal)

    leased: set[str] = set()
    partial: set[str] = set()
    terminal: set[str] = set()
    with ThreadPoolExecutor(max_workers=12) as reads, ThreadPoolExecutor(max_workers=16) as claim_reads:
        queues = {(current["queue_root"], entry["queue"]) for entry in catalog["queues"].values()}
        queues.update(reads.map(receipt_queue, sorted(receipts)))
        for queue_leased, queue_partial, queue_terminal in reads.map(read_queue, sorted(queues)):
            leased.update(queue_leased)
            partial.update(queue_partial)
            terminal.update(queue_terminal)
    return leased, partial, terminal


def _chat_parent(shard_id: str, manifests: dict[str, dict[str, Any]], teacher: str) -> str | None:
    """Resolve a published chat split or continuation to the matching canonical parent."""
    parent = shard_id
    while parent not in manifests:
        prefix, _, suffix = parent.rpartition("--")
        if not prefix or not CHAT_CHILD_REVISION.fullmatch(suffix):
            return None
        parent = prefix
    assigned = manifests[parent]
    return parent if assigned["mode"] == "chat" and assigned["teacher"] == teacher else None


def _chat_running(client: IrisClient, records: dict[str, set[str]]) -> set[str]:
    def is_running(root: str) -> bool:
        try:
            return client.job_state(JobName.from_string(root)) == JobState.RUNNING
        except ConnectError as exc:
            if exc.code != Code.NOT_FOUND:
                raise
            return False

    roots = sorted({root for shard_roots in records.values() for root in shard_roots})
    with ThreadPoolExecutor(max_workers=12) as pool:
        live = {root for root, running in zip(roots, pool.map(is_running, roots), strict=True) if running}
    return {shard_id for shard_id, shard_roots in records.items() if live.intersection(shard_roots)}


def shard_statuses(
    manifests: dict[str, dict[str, Any]],
    archived: dict[tuple[str, str], dict[str, str | None]],
    leased: set[str],
    partial: set[str],
    terminal: set[str],
) -> dict[str, ShardStatus]:
    """Classify each parent once. A null archive owner denotes a numeric grade."""
    result = {}
    for shard_id, shard in manifests.items():
        mode, teacher, source = shard["mode"], shard["teacher"], shard["source"]
        coverage = archived.get((teacher, mode), {})
        keys = shard["task_keys"]
        owners = [coverage[key] for key in keys if key in coverage]
        full = bool(keys) and len(owners) == len(keys)
        explicit_partial = shard_id in partial and shard_id not in terminal
        historical = full and shard_id in terminal
        if source in SFT_ONLY_SOURCES:
            state = "excluded"
        elif full and (
            all(owner is None for owner in owners)
            or (not explicit_partial and (historical or all(owner in (None, shard_id) for owner in owners)))
        ):
            state = "finished"
        elif owners or explicit_partial:
            state = "partial"
        else:
            state = "unstarted"
        result[shard_id] = ShardStatus(
            teacher, mode, source, state, shard_id in leased and state in {"partial", "unstarted"}
        )
    return result


def _archive_status(connection: sqlite3.Connection) -> tuple[float, dict[tuple[str, str], dict[str, str | None]]]:
    connection.execute("BEGIN")
    source = connection.execute("SELECT read_at, readable FROM checklist_archive_read WHERE singleton = 1").fetchone()
    if source is None or not source["readable"] or time.time() - source["read_at"] > STALE_AFTER:
        raise ValueError("The graded archive index is unavailable or stale")
    coverage: dict[tuple[str, str], dict[str, str | None]] = defaultdict(dict)
    for row in connection.execute(
        """
        SELECT teacher, mode, pool_task_key, shard_id, typeof(grade) IN ('integer', 'real') AS graded
        FROM rollouts
        WHERE outcome IS NULL OR outcome NOT IN ('infra_error', 'unavailable')
        """
    ):
        coverage[row["teacher"], row["mode"]][row["pool_task_key"]] = None if row["graded"] else row["shard_id"]
    return source["read_at"], coverage


class Checklist:
    """Refresh the display and provide a separate uncached read for reconciliation."""

    def __init__(self, store: SeedRolloutStore) -> None:
        self.store = store
        self._view: ChecklistRead | None = None
        self._read_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._refresh_loop, name="hublot155-checklist", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def _refresh_loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            self._view = self.read_source()
            self._stop.wait(max(0, REFRESH_INTERVAL - (time.monotonic() - started)))

    def read_source(self) -> ChecklistRead | None:
        with self._read_lock:
            try:
                queue_at = time.time()
                all_manifests, _ = self.store._collect_manifest_shards(strict=True)
                manifests = {
                    shard_id: shard
                    for shard_id, shard in all_manifests.items()
                    if shard["teacher"] not in RETIRED_TEACHERS
                }
                records = self.store._collect_shard_states(strict=True)
                leased, queue_partial, terminal = _queue_status(manifests)
                partial = queue_partial.copy()
                chat_roots: dict[str, set[str]] = defaultdict(set)
                for shard_id, record in records.items():
                    state = record["state"]
                    if record["mode"] == "chat":
                        parent = _chat_parent(shard_id, manifests, record["teacher"])
                        if parent is None:
                            continue
                        if state == "running" and record.get("root"):
                            chat_roots[parent].add(record["root"])
                        if parent != shard_id:
                            if state in {"complete", "partial"}:
                                partial.add(parent)
                            continue
                    elif shard_id not in manifests:
                        continue
                    if state == "complete" and shard_id not in queue_partial:
                        terminal.add(shard_id)
                    elif state == "partial":
                        partial.add(shard_id)
                if chat_roots:
                    leased.update(_chat_running(iris_ctx().client, chat_roots))
                with closing(self.store._connect()) as connection:
                    archive_at, coverage = _archive_status(connection)
                return ChecklistRead(
                    shard_statuses(manifests, coverage, leased, partial, terminal), queue_at, archive_at
                )
            except Exception:
                logger.exception("Checklist source read failed")
                self._view = None
                return None

    def display(self) -> ChecklistRead | None:
        # An archive refresh can fail between scheduled checklist reads.
        try:
            with closing(self.store._connect()) as connection:
                row = connection.execute("SELECT readable FROM checklist_archive_read WHERE singleton = 1").fetchone()
        except sqlite3.Error:
            logger.exception("Checklist archive status read failed")
            return None
        return self._view if row and row["readable"] else None


def _counts() -> dict[str, int]:
    return dict.fromkeys((*STATES, "remaining", "leased", "total"), 0)


def checklist_payload(read: ChecklistRead | None, mode: str, *, include_shards: bool = False) -> dict[str, Any]:
    if read is None or time.time() - read.as_of > STALE_AFTER:
        return {"status": "stale", "source": COUNT_SOURCE}
    totals = _counts()
    teachers: dict[str, dict[str, int]] = defaultdict(_counts)
    sources: dict[str, dict[str, int]] = defaultdict(_counts)
    states = {}
    for shard_id, shard in read.shards.items():
        if mode != "all" and shard.mode != mode:
            continue
        for counts in (totals, teachers[shard.teacher], sources[shard.source]):
            counts[shard.state] += 1
            counts["remaining"] += shard.state in {"partial", "unstarted"}
            counts["leased"] += shard.leased
            counts["total"] += 1
        if include_shards:
            states[hashlib.sha256(shard_id.encode()).hexdigest()] = (shard.teacher, shard.state, shard.leased)
    return {
        "status": "fresh",
        "source": COUNT_SOURCE,
        "as_of": datetime.fromtimestamp(read.as_of, UTC).isoformat(),
        "archive_as_of": datetime.fromtimestamp(read.archive_at, UTC).isoformat(),
        "expires_at": datetime.fromtimestamp(read.as_of + STALE_AFTER, UTC).isoformat(),
        "totals": totals,
        "teachers": dict(teachers),
        "sources": dict(sources),
    } | ({"shards": states} if include_shards else {})
