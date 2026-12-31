# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claiming a shard costs one receipt listing, not one listing per candidate it skips."""

import pytest
from marin.rollouts import shard_queue


class FakeLease:
    def try_acquire(self) -> bool:
        return True

    def release(self) -> None:
        return None

    def refresh(self) -> None:
        return None


class FakeReceipt:
    def __init__(self, exists: bool) -> None:
        self._exists = exists

    def exists(self) -> bool:
        return self._exists


def make_queue(
    tmp_path, monkeypatch, planned: int, finished: int, cursor_at: int
) -> tuple[shard_queue.TeacherQueue, list[str]]:
    queue = shard_queue.TeacherQueue(str(tmp_path), "teacher", worker_id="worker")
    entries = [
        shard_queue.QueueEntry(shard_id=f"shard-{index:03d}", row={"task_keys": ["a"]}) for index in range(planned)
    ]
    listings: list[str] = []
    queue.entries = lambda: entries
    queue.receipt_ids = lambda: listings.append("list") or {entry.shard_id for entry in entries[:finished]}
    queue._completed_ids = lambda snapshots=None: set()

    queue._cursor = lambda total: cursor_at
    queue._claim_file = lambda shard_id: f"claims/{shard_id}.json"
    queue._write_cursor = lambda index: None
    queue._receipt_file = lambda shard_id: FakeReceipt(shard_id in {entry.shard_id for entry in entries[:finished]})
    monkeypatch.setattr(shard_queue, "create_lock", lambda path, worker_id: FakeLease())
    return queue, listings


def test_claim_skips_finished_shards_with_one_listing(tmp_path, monkeypatch):
    queue, listings = make_queue(tmp_path, monkeypatch, planned=8, finished=5, cursor_at=0)
    claim = queue.claim_next(owner="root")
    assert claim is not None
    assert claim.shard_id == "shard-005"
    assert len(listings) == 1, "a claim must not relist the receipt directory for every shard it skips"


def test_claim_returns_none_when_every_shard_is_finished(tmp_path, monkeypatch):
    queue, listings = make_queue(tmp_path, monkeypatch, planned=6, finished=6, cursor_at=0)
    assert queue.claim_next(owner="root") is None
    assert len(listings) == 1


def test_claim_stops_at_the_first_shard_a_snapshot_missed(tmp_path, monkeypatch):
    queue, _ = make_queue(tmp_path, monkeypatch, planned=4, finished=0, cursor_at=0)
    queue._receipt_file = lambda shard_id: FakeReceipt(shard_id == "shard-000")
    claim = queue.claim_next(owner="root")
    assert claim is not None
    assert claim.shard_id == "shard-001", "a shard that earned a receipt after the snapshot is skipped"


def test_claim_needs_a_positive_plan(tmp_path, monkeypatch):
    queue, listings = make_queue(tmp_path, monkeypatch, planned=0, finished=0, cursor_at=0)
    assert queue.claim_next(owner="root") is None
    assert listings == []


if __name__ == "__main__":
    pytest.main([__file__])
