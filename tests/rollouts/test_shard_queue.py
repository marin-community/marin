# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from marin.rollouts.shard_queue import QueueConflict, TeacherQueue
from rigging.filesystem.conditional_object import LocalConditionalObject
from rigging.filesystem.distributed_lock import Lease, LeaseLostError
from rigging.filesystem.storage_path import StoragePath
from s3fs.utils import FileExpired


def make_queue(tmp_path: Path, *, teacher: str = "deepseek", worker_id: str = "w1") -> TeacherQueue:
    return TeacherQueue(str(tmp_path), teacher, worker_id=worker_id)


def publish(queue: TeacherQueue, shard_ids: list[str], **kwargs) -> None:
    queue.publish(
        [{"shard_id": shard_id, "teacher": queue.teacher, "runner_stream": 2} for shard_id in shard_ids],
        release="v-test",
        source="s3://bucket/manifest.test.parquet",
        **kwargs,
    )


def test_batch_reports_share_external_completions_and_read_live_leases(tmp_path: Path) -> None:
    completed = tmp_path / "rollouts"
    completed.mkdir()
    (completed / "a.parquet").touch()
    first = make_queue(tmp_path)
    second = make_queue(tmp_path, teacher="mistral")
    publish(first, ["a"], completed_root=str(completed))
    publish(second, ["b", "c"], completed_root=str(completed))
    claim = second.claim_next(owner="/root/mistral")
    assert claim is not None and claim.shard_id == "b"

    completions: dict[str, set[str]] = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert first.report(completion_snapshots=completions, claim_executor=executor).done == 1
        (completed / "c.parquet").touch()
        same_pass = second.report(completion_snapshots=completions, claim_executor=executor)
        next_pass = second.report(completion_snapshots={}, claim_executor=executor)

    assert (same_pass.done, same_pass.claimed, same_pass.unclaimed) == (0, 1, 1)
    assert (next_pass.done, next_pass.claimed, next_pass.unclaimed) == (1, 1, 0)


def test_two_runners_claim_distinct_shards_in_plan_order(tmp_path: Path) -> None:
    publish(make_queue(tmp_path), ["s1", "s2", "s3"])

    first = make_queue(tmp_path, worker_id="a").claim_next(owner="/root/a")
    second = make_queue(tmp_path, worker_id="b").claim_next(owner="/root/b")
    third = make_queue(tmp_path, worker_id="c").claim_next(owner="/root/c")

    assert [first.shard_id, second.shard_id, third.shard_id] == ["s1", "s2", "s3"]
    assert make_queue(tmp_path, worker_id="d").claim_next(owner="/root/d") is None


def test_one_runner_may_overlap_two_claims_with_independent_leases(tmp_path: Path) -> None:
    publish(make_queue(tmp_path), ["s1", "s2"])
    first = make_queue(tmp_path, worker_id="stream").claim_next(owner="/root/a")
    second = make_queue(tmp_path, worker_id="stream").claim_next(owner="/root/a")

    assert (first.shard_id, second.shard_id) == ("s1", "s2")
    first.refresh()
    second.refresh()
    assert make_queue(tmp_path, worker_id="other").claim_next(owner="/root/b") is None


def test_continuous_claim_skips_keys_with_two_unfinished_assignments(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    queue.publish(
        [
            {"shard_id": "first", "task_keys": ["shared", "a"]},
            {"shard_id": "overlap", "task_keys": ["shared", "b"]},
            {"shard_id": "independent", "task_keys": ["c"]},
        ],
        release="fixture",
        source="manifest.parquet",
    )
    live = make_queue(tmp_path, worker_id="legacy").claim_next(owner="/root/legacy")
    assert live is not None and live.shard_id == "first"
    continuous = queue.claim_next(owner="/root/continuous", exclusive_pool_keys=True)
    assert continuous is not None and continuous.shard_id == "independent"
    assert queue.claim_next(owner="/root/another", exclusive_pool_keys=True) is None


def test_replacement_can_take_over_an_ungraded_key_after_original_custody_is_superseded(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    queue.publish(
        [{"shard_id": "parent", "task_keys": ["already_graded", "retry"]}],
        release="original",
        source="manifest.parquet",
    )
    parent = queue.claim_next(owner="/root/transfer")
    assert parent is not None
    replacement = queue.append(
        [{"shard_id": "child", "task_keys": ["retry"]}],
        release="recovery",
        source="manifest.parquet",
    )

    claimant = make_queue(tmp_path, worker_id="recovery")
    assert claimant.claim_next(owner="/root/recovery", exclusive_pool_keys=True) is None
    receipt = queue.supersede(parent, replacement, region="rno2a")

    recovered = claimant.claim_next(owner="/root/recovery", exclusive_pool_keys=True)
    assert recovered is not None and recovered.shard_id == "child"
    assert recovered.row["task_keys"] == ["retry"]
    assert receipt.state == "superseded" and receipt.release == "recovery"
    assert receipt.rows_written == 0 and receipt.rollout_parquet == ""
    assert queue.report().unclaimed == 0


def test_claim_can_read_cursor_when_the_streaming_reader_would_expire(tmp_path: Path, monkeypatch) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1", "s2"])
    cursor = tmp_path / "queue" / "deepseek" / "cursor.json"
    cursor.write_text('{"next_index": 1}')
    read_text = StoragePath.read_text

    def read_with_expired_cursor(path, *args, **kwargs):
        if str(path) == str(cursor):
            raise FileExpired(str(cursor), '"old-etag"')
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(StoragePath, "read_text", read_with_expired_cursor)

    claim = queue.claim_next(owner="/root/a")

    assert claim.shard_id == "s2"
    assert json.loads(cursor.read_text())["next_index"] == 0


def test_concurrent_cursor_update_preserves_the_claim_and_the_newer_cursor(tmp_path: Path, monkeypatch) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1", "s2", "s3"])
    cursor = tmp_path / "queue" / "deepseek" / "cursor.json"
    cursor.write_text('{"next_index": 1}')
    version = LocalConditionalObject.version

    def version_with_concurrent_update(obj):
        previous = version(obj)
        if obj.path == str(cursor):
            obj.write(b'{"next_index": 0, "updated_at": "other-runner"}', expected_version=previous)
        return previous

    with monkeypatch.context() as patch:
        patch.setattr(LocalConditionalObject, "version", version_with_concurrent_update)
        claim = queue.claim_next(owner="/root/a")

    assert claim.shard_id == "s2"
    assert queue.live_claims() == {"s2": claim.owner}
    assert json.loads(cursor.read_text()) == {"next_index": 0, "updated_at": "other-runner"}


def test_filtered_claims_share_leases_and_leave_general_order_intact(tmp_path: Path) -> None:
    publish(make_queue(tmp_path), ["general-1", "priority-1", "general-2", "priority-2"])

    def priority(entry):
        return entry.shard_id.startswith("priority-")

    priority_queue = make_queue(tmp_path, worker_id="priority")
    first = priority_queue.claim_next(owner="/root/priority", eligible=priority)
    general = make_queue(tmp_path, worker_id="general").claim_next(owner="/root/general")
    second = make_queue(tmp_path, worker_id="priority-2").claim_next(owner="/root/priority", eligible=priority)

    assert [first.shard_id, general.shard_id, second.shard_id] == ["priority-1", "general-1", "priority-2"]
    assert make_queue(tmp_path, worker_id="empty").claim_next(owner="/root/empty", eligible=priority) is None


def test_a_finished_shard_is_never_handed_out_again(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1", "s2"])
    claim = queue.claim_next(owner="/root/a")
    queue.complete(claim, rollout_parquet="s3://bucket/rollouts/s1.parquet", rows_written=7, region="rno2a")

    next_claim = queue.claim_next(owner="/root/b")

    assert next_claim.shard_id == "s2"
    assert queue.report().done == 1


def test_a_dead_runners_claim_is_taken_over_after_its_lease_goes_stale(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1"])
    claim = queue.claim_next(owner="/root/dead")
    claim_path = tmp_path / "queue" / "deepseek" / "claims" / "s1.json"
    claim_path.write_text(json.dumps({"worker_id": claim.owner, "timestamp": 1.0}))

    takeover = make_queue(tmp_path, worker_id="alive").claim_next(owner="/root/alive")

    assert takeover.shard_id == "s1"
    assert takeover.root == "/root/alive"


def test_a_live_claim_is_not_taken_over_and_is_counted_as_claimed(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1"])
    queue.claim_next(owner="/root/a")

    assert make_queue(tmp_path, worker_id="b").claim_next(owner="/root/b") is None
    report = queue.report()
    assert (report.claimed, report.unclaimed) == (1, 0)


def test_a_runner_that_lost_its_claim_cannot_write_a_completion_receipt(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1"])
    lost = queue.claim_next(owner="/root/a")
    claim_path = tmp_path / "queue" / "deepseek" / "claims" / "s1.json"
    claim_path.write_text(json.dumps({"worker_id": "/root/b|w1", "timestamp": 1e12}))

    with pytest.raises(LeaseLostError):
        queue.complete(lost, rollout_parquet="s3://bucket/s1.parquet", rows_written=1, region="rno2a")


def test_completion_receipt_records_the_owner_and_release(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1"])
    claim = queue.claim_next(owner="/root/a")

    receipt = queue.complete(claim, rollout_parquet="s3://bucket/rollouts/s1.parquet", rows_written=3, region="02a")

    stored = json.loads((tmp_path / "queue" / "deepseek" / "done" / "s1.json").read_text())
    assert receipt.root == stored["root"] == "/root/a"
    assert stored["owner"] == claim.owner
    assert stored["release"] == "v-test"
    assert stored["source"] == "s3://bucket/manifest.test.parquet"
    assert stored["region"] == "02a"
    assert stored["rows_written"] == 3


def test_publishing_the_same_plan_twice_is_a_no_op_but_a_different_plan_is_refused(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    rows = [
        {"shard_id": "s1", "teacher": "deepseek", "runner_stream": 2},
        {"shard_id": "s2", "teacher": "deepseek", "runner_stream": 2},
    ]
    queue.publish(rows, release="v-test", source="s3://bucket/manifest.test.parquet")

    assert queue.publish(rows, release="v-test", source="s3://bucket/manifest.test.parquet").shards == 2
    assert (tmp_path / "queue" / "deepseek" / "plan.jsonl").read_text().count("\n") == 2

    with pytest.raises(QueueConflict):
        queue.publish([{"shard_id": "s3"}], release="v-other", source="s3://bucket/other.parquet")


def test_plan_order_is_part_of_the_plan(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1", "s2"])
    rows = [
        {"shard_id": "s1", "teacher": "deepseek", "runner_stream": 2},
        {"shard_id": "s2", "teacher": "deepseek", "runner_stream": 2},
    ]

    with pytest.raises(QueueConflict):
        queue.publish(
            list(reversed(rows)),
            release="v-test",
            source="s3://bucket/manifest.test.parquet",
        )


def test_the_report_separates_done_claimed_and_unclaimed_work(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1", "s2", "s3", "s4"])
    claim = queue.claim_next(owner="/root/a")
    queue.complete(claim, rollout_parquet="s3://bucket/s1.parquet", rows_written=3, region="rno2a")
    make_queue(tmp_path, worker_id="b").claim_next(owner="/root/b")

    report = queue.report(owners=True)

    assert (report.planned, report.done, report.claimed, report.unclaimed) == (4, 1, 1, 2)
    assert report.done_by_owner == {"/root/a": 1}
    assert report.claimed_by_owner == {"/root/b": 1}


def test_a_claim_lease_is_refreshed_without_losing_ownership(tmp_path: Path, monkeypatch) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1"])
    claim = queue.claim_next(owner="/root/a")
    claim_path = tmp_path / "queue" / "deepseek" / "claims" / "s1.json"
    before = json.loads(claim_path.read_text())

    monkeypatch.setattr("rigging.filesystem.distributed_lock.time.time", lambda: before["timestamp"] + 5)
    claim.refresh()

    after = json.loads(claim_path.read_text())
    assert Lease(**after).worker_id == claim.owner
    assert after["timestamp"] == before["timestamp"] + 5


def test_a_replaced_plan_preserves_completions_for_the_same_shard(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    publish(queue, ["s1"])
    claim = queue.claim_next(owner="/root/a")
    queue.complete(claim, rollout_parquet="s3://bucket/s1.parquet", rows_written=3, region="rno2a")

    queue.publish(
        [
            {"shard_id": "s1", "teacher": "deepseek", "runner_stream": 3},
            {"shard_id": "s2", "teacher": "deepseek", "runner_stream": 3},
        ],
        release="v-next",
        source="s3://bucket/manifest.next.parquet",
        replace=True,
    )

    replacement = make_queue(tmp_path, worker_id="b")
    assert replacement.receipt_ids() == {"s1"}
    assert replacement.claim_next(owner="/root/b").shard_id == "s2"


def test_a_shard_finished_by_a_static_deal_runner_is_not_unclaimed(tmp_path: Path) -> None:
    rollouts = tmp_path / "rollouts"
    rollouts.mkdir()
    (rollouts / "v39-model-v4.1__deepseek__003.parquet").write_bytes(b"")
    queue = TeacherQueue(str(tmp_path), "deepseek", worker_id="w1")
    publish(queue, ["v39-model-v4.1__deepseek__003", "s2"], completed_root=str(rollouts))

    claim = make_queue(tmp_path, worker_id="b").claim_next(owner="/root/b")

    assert claim.shard_id == "s2"
    assert queue.report().done == 1
