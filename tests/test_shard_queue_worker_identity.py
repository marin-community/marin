# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Two workers in one root never hold the same shard's lease at once."""

import json

from marin.rollouts.shard_queue import QueuePlan, TeacherQueue


def publish(tmp_path, shard_ids: list[str]) -> str:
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
    return str(tmp_path)


def test_workers_with_distinct_identities_do_not_share_a_claim(tmp_path):
    root = publish(tmp_path, ["shard-a"])
    first = TeacherQueue(root, "teacher", worker_id="root-w0")
    second = TeacherQueue(root, "teacher", worker_id="root-w1")

    assert first.claim_next(owner="root").shard_id == "shard-a"
    assert second.claim_next(owner="root") is None, "the second worker must not re-enter the first worker's lease"


def test_one_identity_re_enters_its_own_claim(tmp_path):
    """The queue deliberately re-enters a lease for the same identity, which is why workers need their own."""
    root = publish(tmp_path, ["shard-a"])
    first = TeacherQueue(root, "teacher", worker_id="root-w0")
    again = TeacherQueue(root, "teacher", worker_id="root-w0")

    assert first.claim_next(owner="root").shard_id == "shard-a"
    assert again.claim_next(owner="root").shard_id == "shard-a"
