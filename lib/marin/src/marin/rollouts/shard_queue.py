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
  once the lease is stale. One runner may hold several claims at once, each with its own lease, so a
  stream can overlap the next shard instead of waiting for the current one to finish.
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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from rigging.filesystem.distributed_lock import DistributedLease, create_lock, default_worker_id
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

PLAN_FILE = "plan.json"
PLAN_ROWS_FILE = "plan.jsonl"
CLAIMS_DIR = "claims"
DONE_DIR = "done"
CURSOR_FILE = "cursor.json"
OWNER_SEPARATOR = "|"
RECEIPT_SUFFIX = ".json"


class QueueConflict(RuntimeError):
    """The queue already holds a different plan than the one being published."""


@dataclass(frozen=True)
class QueueEntry:
    """One shard's plan row: its id and the manifest fields the runner needs."""

    shard_id: str
    row: Mapping[str, object]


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
    """The durable record that one shard is finished.

    ``owner`` and ``root`` describe the runner that finished it, and ``rollout_parquet`` is the resume
    point the coordinator and owner check read independently.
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

    @property
    def complete(self) -> bool:
        return self.planned > 0 and self.done >= self.planned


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
        self._plan: QueuePlan | None = None

    def _file(self, name: str) -> StoragePath:
        return self.path / name

    def _claim_file(self, shard_id: str) -> StoragePath:
        return self.path / CLAIMS_DIR / f"{shard_id}{RECEIPT_SUFFIX}"

    def _receipt_file(self, shard_id: str) -> StoragePath:
        """Receipts live under the plan's release, so a replaced plan cannot inherit stale completions."""
        return self.path / DONE_DIR / self.plan.release / f"{shard_id}{RECEIPT_SUFFIX}"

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
        """The plan's ordered shard rows, read once per queue instance."""
        if self._entries is None:
            entries: list[QueueEntry] = []
            with self._file(PLAN_ROWS_FILE).open("r") as stream:
                for line in stream:
                    row = json.loads(line)
                    entries.append(QueueEntry(shard_id=str(row["shard_id"]), row=row))
            self._entries = entries
        return self._entries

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
        if "/" in release or not release.strip():
            raise ValueError("A queue release must be a non-empty path segment")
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
        with self._file(PLAN_ROWS_FILE).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        self._file(PLAN_FILE).write_text(json.dumps(plan.__dict__, indent=1, sort_keys=True) + "\n")
        self._entries = None
        self._plan = None
        logger.info("Published teacher queue %s: %d shards from %s", self.teacher, len(ids), source)
        return plan

    def receipt_ids(self) -> set[str]:
        """Shard ids with a completion receipt under the plan's release."""
        directory = self.path / DONE_DIR / self.plan.release
        if not directory.exists():
            return set()
        return {path.name.removesuffix(RECEIPT_SUFFIX) for path in directory.ls()}

    def _completed_ids(self) -> set[str]:
        """Shards another producer marked complete in ``completed_root``, keyed by file stem."""
        completed_root = self.plan.completed_root
        if completed_root is None:
            return set()
        directory = StoragePath(completed_root)
        if not directory.exists():
            return set()
        planned = {entry.shard_id for entry in self.entries()}
        # A shard id may itself contain dots, so only the marker's final suffix is removed.
        return {path.name.rsplit(".", 1)[0] for path in directory.ls() if path.name.rsplit(".", 1)[0] in planned}

    def _done_ids(self) -> set[str]:
        return self.receipt_ids() | self._completed_ids()

    def _live_claims(self) -> dict[str, str]:
        """Claim id → owner for claims whose lease is still fresh; stale claims are available again."""
        directory = self._file(CLAIMS_DIR)
        if not directory.exists():
            return {}
        claims: dict[str, str] = {}
        for path in directory.ls():
            if not path.name.endswith(RECEIPT_SUFFIX):
                continue
            holder = create_lock(str(path)).active_holder_id()
            if holder is not None:
                claims[path.name.removesuffix(RECEIPT_SUFFIX)] = holder
        return claims

    def live_claims(self) -> dict[str, str]:
        """Claimed shard id → owner for claims whose lease is still fresh."""
        return self._live_claims()

    def _cursor(self, total: int) -> int:
        path = self._file(CURSOR_FILE)
        if not path.exists():
            return 0
        try:
            index = int(json.loads(path.read_text()).get("next_index", 0))
        except (ValueError, json.JSONDecodeError):
            logger.warning("Teacher queue %s has a malformed scan cursor; restarting the scan", self.teacher)
            return 0
        return index % total if total else 0

    def claim_next(self, *, owner: str) -> Claim | None:
        """Claim the next shard that is neither finished nor held by another live runner."""
        entries = self.entries()
        if not entries:
            return None
        done = self._done_ids()
        start = self._cursor(len(entries))
        for offset in range(len(entries)):
            index = (start + offset) % len(entries)
            entry = entries[index]
            if entry.shard_id in done:
                continue
            lease = create_lock(str(self._claim_file(entry.shard_id)), worker_id=_owner(owner, self.worker_id))
            # This worker's own lease is returned immediately; a lease held by another live runner is
            # refused on read; a stale lease passes the conditional write and is taken over.
            if not lease.try_acquire():
                continue
            if entry.shard_id in self._done_ids():
                # Another producer finished the shard between the initial snapshot and the acquisition.
                lease.release()
                continue
            self._write_cursor((index + 1) % len(entries))
            logger.info("Teacher queue %s: %s claimed shard %s", self.teacher, owner, entry.shard_id)
            return Claim(
                teacher=self.teacher,
                shard_id=entry.shard_id,
                row=entry.row,
                lease=lease,
                owner=_owner(owner, self.worker_id),
            )
        logger.info("Teacher queue %s: no unclaimed shard left for %s", self.teacher, owner)
        return None

    def _write_cursor(self, next_index: int) -> None:
        """Advance the advisory scan cursor; a lost update only makes the next scan longer."""
        try:
            self._file(CURSOR_FILE).write_text(json.dumps({"next_index": next_index, "updated_at": _now()}) + "\n")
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
        """Write the shard's completion receipt, then release its claim."""
        claim.refresh()  # raises LeaseLostError if the shard was taken over while this runner worked
        receipt = CompletionReceipt(
            shard_id=claim.shard_id,
            teacher=self.teacher,
            release=self.plan.release,
            source=self.plan.source,
            owner=claim.owner,
            root=claim.root,
            region=region,
            rollout_parquet=rollout_parquet,
            rows_written=rows_written,
            state=state,
            completed_at=_now(),
        )
        self._receipt_file(claim.shard_id).write_text(json.dumps(receipt.__dict__, indent=1, sort_keys=True) + "\n")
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

    def report(self, *, owners: bool = False) -> QueueReport:
        """Count planned, finished and still-claimed shards, optionally attributing them to owners."""
        entries = self.entries()
        planned = {entry.shard_id for entry in entries}
        done_ids = self._done_ids() & planned
        live_claims = self._live_claims()
        claimed_ids = (set(live_claims) & planned) - done_ids
        done_by_owner: Counter[str] = Counter()
        claimed_by_owner: Counter[str] = Counter()
        if owners:
            for shard_id in done_ids & self.receipt_ids():
                receipt = CompletionReceipt(**json.loads(self._receipt_file(shard_id).read_text()))
                done_by_owner[_owner_name(receipt.owner)] += 1
            for shard_id in claimed_ids:
                claimed_by_owner[_owner_name(live_claims[shard_id])] += 1
        return QueueReport(
            teacher=self.teacher,
            planned=len(planned),
            done=len(done_ids),
            claimed=len(claimed_ids),
            unclaimed=max(len(planned) - len(done_ids) - len(claimed_ids), 0),
            done_by_owner=dict(done_by_owner),
            claimed_by_owner=dict(claimed_by_owner),
        )
