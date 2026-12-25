# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One leased, shared queue of shards per teacher, claimed by runners in any region.

A static deal gives every runner stream its own list of shards, so a shard behind a busy region waits
while another region's replicas idle, and moving work needs a re-deal. This module replaces the deal with
one queue per teacher:

- ``publish`` writes the teacher's ordered plan once, from an already exclusion-proofed manifest, and
  records the plan's release, source object and id digest so the receipt chain stays checkable.
- ``claim_next`` hands the next untouched shard to one runner, atomically, with a lease that the runner
  heartbeats while it works. A runner that dies stops refreshing and another runner takes the shard over
  once the lease is stale.
- ``complete`` writes the shard's completion receipt (owner root, region, rollout object, rows written)
  before releasing the lease, so the queue's owner record matches the rollout parquet and ledger the
  coordinator already reads.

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


class QueueConflict(RuntimeError):
    """The queue already holds a different plan than the one being published."""


@dataclass(frozen=True)
class QueueEntry:
    """One shard's plan row: its id and the manifest fields the runner needs."""

    shard_id: str
    row: Mapping[str, object]


@dataclass(frozen=True)
class Claim:
    """A shard this runner now owns, with the lease that keeps the claim alive."""

    teacher: str
    shard_id: str
    row: Mapping[str, object]
    lease: DistributedLease
    owner: str

    def refresh(self) -> None:
        """Renew the lease so no other runner treats this claim as abandoned."""
        self.lease.refresh()

    def release(self) -> None:
        """Drop the claim without a completion receipt; the shard returns to the queue."""
        self.lease.release()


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
        self.root = str(root).rstrip("/")
        self.teacher = teacher
        self.worker_id = worker_id or default_worker_id()
        self._entries: list[QueueEntry] | None = None
        self._plan: dict[str, object] | None = None

    def _file(self, name: str) -> StoragePath:
        return StoragePath(f"{self.root}/queue/{self.teacher}/{name}")

    def _claim_path(self, shard_id: str) -> str:
        return f"{self.root}/queue/{self.teacher}/{CLAIMS_DIR}/{shard_id}.json"

    @property
    def plan(self) -> dict[str, object]:
        if self._plan is None:
            path = self._file(PLAN_FILE)
            if not path.exists():
                raise FileNotFoundError(f"Teacher queue {self.teacher} has no plan at {path}")
            self._plan = json.loads(path.read_text())
        return self._plan

    def entries(self) -> list[QueueEntry]:
        """The plan's ordered shard rows, read once per process."""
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
        rollout_root: str | None = None,
        replace: bool = False,
    ) -> dict[str, object]:
        """Write this teacher's plan once and return its receipt.

        Every row must carry a unique ``shard_id``; the receipt's digest covers the ordered ids, so a
        re-publish of the same release and rows is a no-op while a different plan is refused unless
        ``replace`` is set. The caller publishes rows from a manifest whose exclusion proof already
        passed; the receipt keeps ``source`` and ``release`` beside the queue for that chain.
        """
        rows = [dict(row) for row in entries]
        if not rows:
            raise ValueError(f"Teacher queue {self.teacher} needs at least one shard")
        ids = [str(row.get("shard_id") or "") for row in rows]
        if any(not shard_id for shard_id in ids):
            raise ValueError("Every queue row needs a shard_id")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Teacher queue {self.teacher} plan repeats a shard id")
        receipt: dict[str, object] = {
            "teacher": self.teacher,
            "release": release,
            "source": source,
            "shards": len(ids),
            "digest": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
            "rollout_root": rollout_root,
            "created_at": _now(),
        }
        path = self._file(PLAN_FILE)
        if path.exists():
            existing = json.loads(path.read_text())
            if existing.get("digest") == receipt["digest"] and existing.get("release") == release:
                return existing
            if not replace:
                raise QueueConflict(
                    f"Teacher queue {self.teacher} already holds release {existing.get('release')} "
                    f"({existing.get('shards')} shards); refusing to publish {release}"
                )
        with self._file(PLAN_ROWS_FILE).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        path.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        self._entries = None
        self._plan = None
        logger.info("Published teacher queue %s: %d shards from %s", self.teacher, len(ids), source)
        return receipt

    def _done_ids(self) -> set[str]:
        """Shards with a completion receipt, plus shards finished by a static-deal runner.

        A runner still working its old per-stream deal never writes a queue receipt, but its rollout
        parquet is the same resume point the queue consumer would honour. Counting those parquets keeps
        the unclaimed count honest while the fleet moves onto the queue.
        """
        done: set[str] = set()
        directory = self._file(DONE_DIR)
        if directory.exists():
            done |= {path.name.removesuffix(".json") for path in directory.ls()}
        rollout_root = self.plan.get("rollout_root")
        if isinstance(rollout_root, str):
            rollouts = StoragePath(rollout_root)
            if rollouts.exists():
                done |= {path.name.removesuffix(".parquet") for path in rollouts.ls() if path.name.endswith(".parquet")}
        return done

    def _claimed_ids(self) -> set[str]:
        directory = self._file(CLAIMS_DIR)
        if not directory.exists():
            return set()
        return {path.name.removesuffix(".json") for path in directory.ls() if path.name.endswith(".json")}

    def _cursor(self, total: int) -> int:
        path = self._file(CURSOR_FILE)
        if not path.exists():
            return 0
        try:
            index = int(json.loads(path.read_text()).get("next_index", 0))
        except (ValueError, json.JSONDecodeError):
            return 0
        return index % total if total else 0

    def claim_next(self, *, owner: str) -> Claim | None:
        """Claim the next untouched shard in plan order, or return None when none is left."""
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
            lease = create_lock(self._claim_path(entry.shard_id), worker_id=_owner(owner, self.worker_id))
            # A fresh claim file means another runner holds it; try_acquire then fails and this runner
            # moves on. An existing claim file whose lease is stale is taken over.
            if not lease.try_acquire():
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
        root: str,
        state: str = "complete",
    ) -> dict[str, object]:
        """Write the shard's completion receipt, then release its claim."""
        claim.refresh()  # raises LeaseLostError if the shard was taken over while this runner worked
        receipt: dict[str, object] = {
            "shard_id": claim.shard_id,
            "teacher": self.teacher,
            "release": self.plan.get("release"),
            "source": self.plan.get("source"),
            "owner": claim.owner,
            "root": root,
            "region": region,
            "rollout_parquet": rollout_parquet,
            "rows_written": rows_written,
            "state": state,
            "completed_at": _now(),
        }
        self._file(f"{DONE_DIR}/{claim.shard_id}.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        claim.release()
        logger.info(
            "Teacher queue %s: %s finished shard %s (%d rows, %s)",
            self.teacher,
            root,
            claim.shard_id,
            rows_written,
            state,
        )
        return receipt

    def report(self, *, owners: bool = False) -> QueueReport:
        """Count planned, finished and still-claimed shards, optionally attributing them to owners."""
        entries = self.entries()
        done_ids = self._done_ids() & {entry.shard_id for entry in entries}
        claimed_ids = self._claimed_ids() - done_ids
        done_by_owner: Counter[str] = Counter()
        claimed_by_owner: Counter[str] = Counter()
        if owners:
            for shard_id in done_ids:
                receipt = json.loads(self._file(f"{DONE_DIR}/{shard_id}.json").read_text())
                done_by_owner[_owner_name(str(receipt.get("owner", "unknown")))] += 1
            for shard_id in claimed_ids:
                holder = json.loads(self._file(f"{CLAIMS_DIR}/{shard_id}.json").read_text()).get("worker_id", "unknown")
                claimed_by_owner[_owner_name(str(holder))] += 1
        return QueueReport(
            teacher=self.teacher,
            planned=len(entries),
            done=len(done_ids),
            claimed=len(claimed_ids),
            unclaimed=max(len(entries) - len(done_ids) - len(claimed_ids), 0),
            done_by_owner=dict(done_by_owner),
            claimed_by_owner=dict(claimed_by_owner),
        )
