# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A shard whose tasks mostly failed infrastructure stays claimable instead of finishing empty."""

import json

from marin.rollouts.shard_queue import MAX_SHARD_ATTEMPTS, QueuePlan, TeacherQueue


def publish(tmp_path, shard_ids: list[str]) -> TeacherQueue:
    plan = QueuePlan(
        teacher="teacher",
        release="release-v1",
        source="s3://example/manifest.parquet",
        shards=len(shard_ids),
        digest="digest",
        created_at="2026-01-01T00:00:00Z",
    )
    directory = tmp_path / "queue" / "teacher"
    directory.mkdir(parents=True)
    (directory / "plan.json").write_text(json.dumps(plan.__dict__))
    (directory / "plan.jsonl").write_text(
        "".join(
            json.dumps({"shard_id": shard_id, "source": "Goedel v3", "task_keys": ["key"]}) + "\n"
            for shard_id in shard_ids
        )
    )
    return TeacherQueue(str(tmp_path), "teacher")


def finish(queue: TeacherQueue, state: str, rows_written: int) -> None:
    claim = queue.claim_next(owner="root")
    assert claim is not None
    queue.complete(
        claim,
        rollout_parquet=f"s3://example/{claim.shard_id}.parquet",
        rows_written=rows_written,
        region="cw-rno2a",
        state=state,
    )


def test_a_partial_shard_is_offered_again(tmp_path):
    queue = publish(tmp_path, ["shard-a"])
    finish(queue, state="partial", rows_written=2)
    claim = queue.claim_next(owner="root")
    assert claim is not None and claim.shard_id == "shard-a", "a shard with missing tasks must stay claimable"


def test_a_partial_shard_stops_after_the_attempt_cap(tmp_path):
    queue = publish(tmp_path, ["shard-a"])
    for _ in range(MAX_SHARD_ATTEMPTS):
        finish(queue, state="partial", rows_written=2)
    assert queue.claim_next(owner="root") is None


def test_a_complete_shard_is_never_offered_again(tmp_path):
    queue = publish(tmp_path, ["shard-a"])
    finish(queue, state="complete", rows_written=32)
    assert queue.claim_next(owner="root") is None
