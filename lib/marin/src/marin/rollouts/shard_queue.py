# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One leased, shared queue of shards per teacher, claimed by runners in any region.

A static deal gives every runner stream its own list of shards, so a shard behind a busy region waits
while another region's replicas idle, and moving work needs a re-deal. This module replaces the deal with
one queue per teacher:

- ``publish`` writes the teacher's ordered plan once, from an already exclusion-proofed manifest, and
  records the plan's release, source object and row digest so the receipt chain stays checkable.
- ``claim_next`` hands the next untouched shard to one runner, atomically, with a lease that the runner
  heartbeats while it works. A runner that dies stops refreshing and another runner takes the shard over
  once the lease is stale.
- ``complete`` writes the shard's completion receipt (owner, region, rollout object, rows written) before
  releasing the lease, so the queue's owner record matches the rollout parquet and ledger the coordinator
  already reads.

The lease backend is :mod:`rigging.filesystem.distributed_lock`: S3 conditional writes on CoreWeave, so
two runners cannot claim the same shard even from different clusters. Queue objects are tiny; a runner in
one region reads and writes only claim, lease and receipt objects in the queue's bucket, never shard data.
"""

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Executor
from dataclasses import dataclass
from datetime import UTC, datetime

from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.distributed_lock import DistributedLease, create_lock, default_worker_id
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

PLAN_FILE = "plan.json"
PLAN_ROWS_FILE = "plan.jsonl"
APPENDS_FILE = "appends.json"
APPEND_ROWS_DIR = "appends"
CLAIMS_DIR = "claims"
DONE_DIR = "done"
PARTIAL_DIR = "partial"
ARCHIVE_RESUME_MARKER = "resume"
CURSOR_FILE = "cursor.json"
OWNER_SEPARATOR = "|"
RECEIPT_SUFFIX = ".json"
# A shard that finished with work missing is claimable again, because its receipt records that the queue
# lost most of its tasks rather than finishing them. After this many attempts the shard is done anyway:
# a task that fails the same way every time must not keep a slot from moving to the next shard.
MAX_SHARD_ATTEMPTS = 3


class QueueConflict(RuntimeError):
    """The queue already holds a different plan than the one being published."""


@dataclass(frozen=True)
class QueueEntry:
    """One shard's plan row: its id and the manifest fields the runner needs."""

    shard_id: str
    row: Mapping[str, object]
    plan_release: str | None = None


@dataclass(frozen=True)
class QueuePlan:
    """The published plan for one teacher, and the evidence it was published from."""

    teacher: str
    release: str
    source: str
    shards: int
    digest: str
    created_at: str
    completed_root: str | None = None


@dataclass(frozen=True)
class Claim:
    """A shard this runner now owns, with the lease that keeps the claim alive."""

    teacher: str
    shard_id: str
    row: Mapping[str, object]
    lease: DistributedLease
    owner: str
    plan_release: str | None = None

    @property
    def root(self) -> str:
        """The root job that claimed the shard, as recorded in its receipts."""
        return _owner_name(self.owner)

    def refresh(self) -> None:
        """Renew the lease so no other runner treats this claim as abandoned."""
        self.lease.refresh()

    def release(self) -> None:
        """Drop the claim without a completion receipt; the shard returns to the queue."""
        self.lease.release()


@dataclass(frozen=True)
class CompletionReceipt:
    """The durable disposition of a shard assignment.

    Completed claims carry the rollout resume point. A superseded claim records the replacing
    release and has an empty rollout path because transferring custody writes no rollout rows.
    """

    shard_id: str
    teacher: str
    release: str | None
    source: str | None
    owner: str
    root: str
    region: str
    rollout_parquet: str
    rows_written: int
    state: str
    completed_at: str


@dataclass(frozen=True)
class QueueReport:
    """Queue state for an operator or the replica autoscaler."""

    teacher: str
    planned: int
    done: int
    claimed: int
    unclaimed: int
    done_by_owner: Mapping[str, int]
    claimed_by_owner: Mapping[str, int]
    unclaimed_tasks: int = 0
    live_leases: int = 0
    unclaimed_archive_resumes: int = 0
    unclaimed_sources: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return self.planned > 0 and self.done >= self.planned


@dataclass(frozen=True)
class _PartialState:
    attempts: Counter[str]
    archive_resumes: set[str]


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _owner(owner: str, worker_id: str) -> str:
    """Lease holder identity that survives in the queue's owner receipts."""
    return f"{owner}{OWNER_SEPARATOR}{worker_id}"


def _owner_name(holder: str) -> str:
    return holder.split(OWNER_SEPARATOR, 1)[0]


class TeacherQueue:
    """A single teacher's shared shard queue under ``root/queue/<teacher>``."""

    def __init__(self, root: str, teacher: str, *, worker_id: str | None = None) -> None:
        self.root = root
        self.teacher = teacher
        self.worker_id = worker_id or default_worker_id()
        self.path = StoragePath(self.root) / "queue" / teacher
        self._entries: list[QueueEntry] | None = None
        self._append_entries: dict[str, list[QueueEntry]] = {}
        self._plan: QueuePlan | None = None

    def _file(self, name: str) -> StoragePath:
        return self.path / name

    def _claim_file(self, shard_id: str) -> StoragePath:
        return self.path / CLAIMS_DIR / f"{shard_id}{RECEIPT_SUFFIX}"

    def _receipt_file(self, shard_id: str) -> StoragePath:
        return self.path / DONE_DIR / f"{shard_id}{RECEIPT_SUFFIX}"

    def has_plan(self) -> bool:
        return self._file(PLAN_FILE).exists()

    @property
    def plan(self) -> QueuePlan:
        if self._plan is None:
            path = self._file(PLAN_FILE)
            if not path.exists():
                raise FileNotFoundError(f"Teacher queue {self.teacher} has no plan at {path}")
            self._plan = QueuePlan(**json.loads(path.read_text()))
        return self._plan

    def entries(self) -> list[QueueEntry]:
        """The base rows followed by committed append rows in publication order."""
        if self._entries is None:
            entries: list[QueueEntry] = []
            with self._file(PLAN_ROWS_FILE).open("r") as stream:
                for line in stream:
                    row = json.loads(line)
                    entries.append(QueueEntry(shard_id=str(row["shard_id"]), row=row))
            self._entries = entries
        appends = self.appended_plans()
        if not appends:
            return self._entries
        for plan in appends:
            if plan.digest not in self._append_entries:
                path = self._file(f"{APPEND_ROWS_DIR}/{plan.digest}.jsonl")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self._append_entries[plan.digest] = [QueueEntry(str(row["shard_id"]), row, plan.release) for row in rows]
        return [*self._entries, *(entry for plan in appends for entry in self._append_entries[plan.digest])]

    def publish(
        self,
        entries: Iterable[Mapping[str, object]],
        *,
        release: str,
        source: str,
        completed_root: str | None = None,
        replace: bool = False,
    ) -> QueuePlan:
        """Write this teacher's plan once and return its receipt.

        Every row must carry a unique ``shard_id``. The digest covers the full rows in plan order, because
        both the claim order and each row's manifest fields are part of the plan; re-publishing the same
        release, rows and completion directory is a no-op while anything else is refused unless
        ``replace`` is set. Rows should come from a manifest whose exclusion proof already passed; the
        receipt keeps ``source`` and ``release`` beside the queue for that chain.
        """
        rows = [dict(row) for row in entries]
        if not rows:
            raise ValueError(f"Teacher queue {self.teacher} needs at least one shard")
        ids = [str(row.get("shard_id") or "") for row in rows]
        if any(not shard_id for shard_id in ids):
            raise ValueError("Every queue row needs a shard_id")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Teacher queue {self.teacher} plan repeats a shard id")
        plan = QueuePlan(
            teacher=self.teacher,
            release=release,
            source=source,
            shards=len(ids),
            digest=hashlib.sha256("\n".join(json.dumps(row, sort_keys=True) for row in rows).encode()).hexdigest(),
            completed_root=completed_root,
            created_at=_now(),
        )
        if self.has_plan():
            existing = self.plan
            if (
                existing.digest == plan.digest
                and existing.release == release
                and existing.completed_root == completed_root
            ):
                return existing
            if not replace:
                raise QueueConflict(
                    f"Teacher queue {self.teacher} already holds release {existing.release} "
                    f"({existing.shards} shards); refusing to publish {release}"
                )
            if self.appended_plans():
                raise QueueConflict(f"Teacher queue {self.teacher} has appended releases")
        with self._file(PLAN_ROWS_FILE).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        self._file(PLAN_FILE).write_text(json.dumps(plan.__dict__, indent=1, sort_keys=True) + "\n")
        self._entries = None
        self._plan = None
        logger.info("Published teacher queue %s: %d shards from %s", self.teacher, len(ids), source)
        return plan

    def appended_plans(self) -> tuple[QueuePlan, ...]:
        """Return the committed manifest receipts in publish order."""
        index = conditional_object(str(self._file(APPENDS_FILE))).read()
        return () if index is None else tuple(QueuePlan(**row) for row in json.loads(index.data))

    def append(self, entries: Iterable[Mapping[str, object]], *, release: str, source: str) -> QueuePlan:
        """Publish additional approved rows into the existing claim and receipt namespace."""
        encoded_rows: dict[str, str] = {}
        for row in entries:
            shard_id = str(row.get("shard_id") or "")
            if not shard_id or shard_id in encoded_rows:
                raise ValueError("An appended manifest needs unique, nonempty shard IDs")
            encoded_rows[shard_id] = json.dumps(dict(row), sort_keys=True)
        if not encoded_rows:
            raise ValueError("An appended manifest needs at least one shard")
        data = "\n".join(encoded_rows.values()).encode()
        digest = hashlib.sha256(data).hexdigest()
        index = conditional_object(str(self._file(APPENDS_FILE)))
        before = index.read()
        receipts = [] if before is None else json.loads(before.data)
        for receipt in receipts:
            if receipt["release"] == release:
                if receipt["digest"] == digest and receipt["source"] == source:
                    return QueuePlan(**receipt)
                raise QueueConflict(f"Appended release {release} already refers to a different manifest")
        if overlap := encoded_rows.keys() & {entry.shard_id for entry in self.entries()}:
            raise QueueConflict(f"Appended release {release} overlaps {len(overlap)} existing shards")
        plan = QueuePlan(self.teacher, release, source, len(encoded_rows), digest, _now(), self.plan.completed_root)
        rows_object = conditional_object(str(self._file(f"{APPEND_ROWS_DIR}/{digest}.jsonl")))
        try:
            rows_object.write(data, expected_version=None)
        except ConditionalWriteError:
            existing = rows_object.read()
            if existing is None or existing.data != data:
                raise
        index.write(
            json.dumps([*receipts, plan.__dict__], sort_keys=True).encode(),
            expected_version=before.version if before else None,
        )
        return plan

    def receipt_ids(self) -> set[str]:
        """Return completed shard IDs across revisions of this teacher queue."""
        directory = self._file(DONE_DIR)
        if not directory.exists():
            return set()
        return {path.name.removesuffix(RECEIPT_SUFFIX) for path in directory.ls() if path.name.endswith(RECEIPT_SUFFIX)}

    def _completed_ids(self, snapshots: dict[str, set[str]] | None = None) -> set[str]:
        """Shards another producer marked complete in ``completed_root``, keyed by file stem."""
        completed_root = self.plan.completed_root
        if completed_root is None:
            return set()
        if snapshots is not None and completed_root in snapshots:
            return snapshots[completed_root]
        directory = StoragePath(completed_root)
        # A shard id may itself contain dots, so only the marker's final suffix is removed.
        ids = {path.name.rsplit(".", 1)[0] for path in directory.ls()} if directory.exists() else set()
        if snapshots is not None:
            snapshots[completed_root] = ids
        return ids

    def request_archive_resume(self, shard_id: str) -> None:
        """Keep a shard with restored rows claimable until it receives a completion receipt."""
        if not any(entry.shard_id == shard_id for entry in self.entries()):
            raise ValueError(f"Shard {shard_id} does not belong to teacher queue {self.teacher}")
        marker = self._file(f"{PARTIAL_DIR}/{shard_id}.{ARCHIVE_RESUME_MARKER}{RECEIPT_SUFFIX}")
        marker.parent.mkdirs()
        marker.write_text(json.dumps({"shard_id": shard_id, "requested_at": _now()}) + "\n")

    def _partial_state(self) -> _PartialState:
        """Read attempted runs and archive resume requests from the partial marker names."""
        directory = self._file(PARTIAL_DIR)
        counts: Counter[str] = Counter()
        resumes: set[str] = set()
        for path in directory.ls() if directory.exists() else ():
            shard_id, _, attempt = path.name.removesuffix(RECEIPT_SUFFIX).rpartition(".")
            if attempt.isdigit():
                counts[shard_id] += 1
            elif attempt == ARCHIVE_RESUME_MARKER:
                resumes.add(shard_id)
        return _PartialState(counts, resumes)

    def _done_ids(self, partial: _PartialState, snapshots: dict[str, set[str]] | None = None) -> set[str]:
        exhausted = {shard_id for shard_id, count in partial.attempts.items() if count >= MAX_SHARD_ATTEMPTS}
        imported = self._completed_ids(snapshots) - partial.archive_resumes - partial.attempts.keys()
        return self.receipt_ids() | imported | exhausted

    def terminal_shard_ids(self) -> set[str]:
        """Return shard IDs whose receipts, completion markers, or retry limits prevent further claims."""
        return self._done_ids(self._partial_state())

    def _finished_since_snapshot(self, shard_id: str) -> bool:
        """Check a single completion receipt again after acquiring a claim."""
        return self._receipt_file(shard_id).exists()

    def live_claims(self, *, executor: Executor | None = None) -> dict[str, str]:
        """Return the current lease owner for each claimed shard."""
        directory = self._file(CLAIMS_DIR)
        if not directory.exists():
            return {}
        paths = [path for path in directory.ls() if path.name.endswith(RECEIPT_SUFFIX)]

        def active_holder(path: StoragePath) -> str | None:
            return create_lock(str(path)).active_holder_id()

        read = executor.map if executor is not None else map
        return {
            path.name.removesuffix(RECEIPT_SUFFIX): holder
            for path, holder in zip(paths, read(active_holder, paths), strict=True)
            if holder is not None
        }

    def _cursor(self, total: int) -> int:
        # Read the complete object in one request so an S3 overwrite cannot expire a streaming read.
        current = conditional_object(str(self._file(CURSOR_FILE))).read()
        if current is None:
            return 0
        try:
            index = int(json.loads(current.data).get("next_index", 0))
        except (AttributeError, TypeError, ValueError):
            logger.warning("Teacher queue %s has a malformed scan cursor; restarting the scan", self.teacher)
            return 0
        return index % total if total else 0

    def claim_next(
        self,
        *,
        owner: str,
        eligible: Callable[[QueueEntry], bool] | None = None,
        priority: Callable[[QueueEntry], int] | None = None,
        exclusive_pool_keys: bool = False,
    ) -> Claim | None:
        """Claim an eligible shard, trying lower priority values first when supplied.

        Continuous workers may keep several leases open. They take only shards
        whose pool keys have a single unfinished canonical assignment.
        """
        entries = self.entries()
        if not entries:
            return None
        partial = self._partial_state()
        done = self._done_ids(partial)
        if exclusive_pool_keys:
            by_key: dict[str, str] = {}
            overlapping: set[str] = set()
            for entry in entries:
                if entry.shard_id in done:
                    continue
                task_keys = entry.row.get("task_keys")
                if not isinstance(task_keys, (list, tuple)):
                    continue
                for key in task_keys:
                    other = by_key.setdefault(key, entry.shard_id)
                    if other != entry.shard_id:
                        overlapping.update((other, entry.shard_id))
            done = done | overlapping
        if priority is None:
            start = self._cursor(len(entries))
        else:
            entries = sorted(entries, key=lambda entry: (entry.shard_id not in partial.archive_resumes, priority(entry)))
            start = 0
        for offset in range(len(entries)):
            index = (start + offset) % len(entries)
            entry = entries[index]
            if entry.shard_id in done:
                continue
            if eligible is not None and not eligible(entry):
                continue
            lease = create_lock(str(self._claim_file(entry.shard_id)), worker_id=_owner(owner, self.worker_id))
            # This worker's own lease is returned immediately; a lease held by another live runner is
            # refused on read; a stale lease passes the conditional write and is taken over.
            if not lease.try_acquire():
                continue
            if self._finished_since_snapshot(entry.shard_id):
                # Another producer finished the shard between the initial snapshot and the acquisition.
                lease.release()
                continue
            if eligible is None and priority is None:
                self._write_cursor((index + 1) % len(entries))
            logger.info("Teacher queue %s: %s claimed shard %s", self.teacher, owner, entry.shard_id)
            return Claim(
                teacher=self.teacher,
                shard_id=entry.shard_id,
                row=entry.row,
                lease=lease,
                owner=_owner(owner, self.worker_id),
                plan_release=entry.plan_release,
            )
        logger.info("Teacher queue %s: no unclaimed shard left for %s", self.teacher, owner)
        return None

    def _write_cursor(self, next_index: int) -> None:
        """Advance the advisory scan cursor; a lost update only makes the next scan longer."""
        cursor = conditional_object(str(self._file(CURSOR_FILE)))
        try:
            version = cursor.version()
            data = (json.dumps({"next_index": next_index, "updated_at": _now()}) + "\n").encode()
            cursor.write(data, expected_version=version)
        except ConditionalWriteError:
            logger.debug("Another runner advanced the scan cursor for teacher %s", self.teacher)
        except OSError as error:
            logger.warning("Teacher queue %s could not update its scan cursor: %s", self.teacher, error)

    def complete(
        self,
        claim: Claim,
        *,
        rollout_parquet: str,
        rows_written: int,
        region: str,
        state: str = "complete",
    ) -> CompletionReceipt:
        """Record what the shard produced, then release its claim.

        A ``complete`` state writes the shard's receipt and finishes it. Any other state records a partial
        attempt instead, which leaves the shard claimable so its missing tasks run again; after
        ``MAX_SHARD_ATTEMPTS`` partial attempts the shard counts as done so one bad task cannot cycle.
        """
        claim.refresh()  # raises LeaseLostError if the shard was taken over while this runner worked
        receipt = CompletionReceipt(
            shard_id=claim.shard_id,
            teacher=self.teacher,
            release=claim.plan_release or self.plan.release,
            source=self.plan.source,
            owner=claim.owner,
            root=claim.root,
            region=region,
            rollout_parquet=rollout_parquet,
            rows_written=rows_written,
            state=state,
            completed_at=_now(),
        )
        if state == "complete":
            self._receipt_file(claim.shard_id).write_text(json.dumps(receipt.__dict__, indent=1, sort_keys=True) + "\n")
        else:
            attempt = self._partial_state().attempts[claim.shard_id] + 1
            marker = self.path / PARTIAL_DIR / f"{claim.shard_id}.{attempt}{RECEIPT_SUFFIX}"
            marker.write_text(json.dumps(receipt.__dict__, indent=1, sort_keys=True) + "\n")
            logger.warning(
                "Teacher queue %s: %s left shard %s claimable with %d rows written (attempt %d of %d)",
                self.teacher,
                claim.root,
                claim.shard_id,
                rows_written,
                attempt,
                MAX_SHARD_ATTEMPTS,
            )
        claim.release()
        logger.info(
            "Teacher queue %s: %s finished shard %s (%d rows, %s)",
            self.teacher,
            claim.root,
            claim.shard_id,
            rows_written,
            state,
        )
        return receipt

    def supersede(self, claim: Claim, replacement: QueuePlan, *, region: str) -> CompletionReceipt:
        """Retire a leased assignment after the replacement release is published.

        Callers hold the original claim while publishing the replacement and preserve the original
        attempt evidence. The receipt settles queue ownership without adding any graded coverage.
        """
        if claim.teacher != self.teacher or replacement not in self.appended_plans():
            raise QueueConflict(f"Replacement {replacement.release} is not published for {self.teacher}")
        original_keys = claim.row.get("task_keys")
        if not isinstance(original_keys, (list, tuple)) or not any(
            entry.plan_release == replacement.release
            and isinstance(keys := entry.row.get("task_keys"), (list, tuple))
            and set(original_keys).intersection(keys)
            for entry in self.entries()
        ):
            raise QueueConflict(f"Replacement {replacement.release} has no keys from {claim.shard_id}")
        claim.refresh()
        receipt = CompletionReceipt(
            shard_id=claim.shard_id,
            teacher=self.teacher,
            release=replacement.release,
            source=replacement.source,
            owner=claim.owner,
            root=claim.root,
            region=region,
            rollout_parquet="",
            rows_written=0,
            state="superseded",
            completed_at=_now(),
        )
        path = self._receipt_file(claim.shard_id)
        path.parent.mkdirs()
        conditional_object(str(path)).write(
            (json.dumps(receipt.__dict__, sort_keys=True) + "\n").encode(), expected_version=None
        )
        claim.release()
        return receipt

    def report(
        self,
        *,
        owners: bool = False,
        eligible: Callable[[QueueEntry], bool] | None = None,
        completion_snapshots: dict[str, set[str]] | None = None,
        claim_executor: Executor | None = None,
        on_ready: Callable[[list[QueueEntry]], None] | None = None,
    ) -> QueueReport:
        """Count planned, finished and still-claimed shards, optionally attributing them to owners.

        A caller can share external completion listings across reports in one admission pass.
        Current completion receipts and claim leases are read for every report.
        """
        entries = [entry for entry in self.entries() if eligible is None or eligible(entry)]
        planned = {entry.shard_id for entry in entries}
        partial = self._partial_state()
        done_ids = self._done_ids(partial, completion_snapshots) & planned
        live_claims = self.live_claims(executor=claim_executor)
        claimed_ids = (set(live_claims) & planned) - done_ids
        done_by_owner: Counter[str] = Counter()
        claimed_by_owner: Counter[str] = Counter()
        if owners:
            for shard_id in done_ids & self.receipt_ids():
                receipt = CompletionReceipt(**json.loads(self._receipt_file(shard_id).read_text()))
                done_by_owner[_owner_name(receipt.owner)] += 1
            for shard_id in claimed_ids:
                claimed_by_owner[_owner_name(live_claims[shard_id])] += 1
        unclaimed_ids = planned - done_ids - claimed_ids
        if on_ready is not None:
            on_ready([entry for entry in entries if entry.shard_id in unclaimed_ids])
        unclaimed_tasks = 0
        unclaimed_sources = set()
        for entry in entries:
            task_keys = entry.row.get("task_keys")
            if entry.shard_id in unclaimed_ids and isinstance(task_keys, list):
                unclaimed_tasks += len(task_keys)
                unclaimed_sources.add(str(entry.row.get("source", "")))
        return QueueReport(
            teacher=self.teacher,
            planned=len(planned),
            done=len(done_ids),
            claimed=len(claimed_ids),
            unclaimed=len(unclaimed_ids),
            done_by_owner=dict(done_by_owner),
            claimed_by_owner=dict(claimed_by_owner),
            unclaimed_tasks=unclaimed_tasks,
            live_leases=len(live_claims),
            unclaimed_archive_resumes=len(unclaimed_ids & partial.archive_resumes),
            unclaimed_sources=tuple(sorted(unclaimed_sources)),
        )
