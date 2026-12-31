# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Two workers in one root never hold the same shard's lease at once."""

from marin.rollouts.shard_queue import TeacherQueue


def publish_one_shard(tmp_path) -> str:
    root = str(tmp_path)
    TeacherQueue(root, "teacher").publish(
        [{"shard_id": "shard-a", "source": "Goedel v3", "task_keys": ["key"]}],
        release="release-v1",
        source="s3://example/manifest.parquet",
    )
    return root


def test_workers_with_distinct_identities_do_not_share_a_claim(tmp_path):
    root = publish_one_shard(tmp_path)
    first = TeacherQueue(root, "teacher", worker_id="root-w0")
    second = TeacherQueue(root, "teacher", worker_id="root-w1")

    assert first.claim_next(owner="root").shard_id == "shard-a"
    assert second.claim_next(owner="root") is None, "the second worker must not re-enter the first worker's lease"


def test_one_identity_re_enters_its_own_claim(tmp_path):
    """The queue deliberately re-enters a lease for the same identity, which is why workers need their own."""
    root = publish_one_shard(tmp_path)
    first = TeacherQueue(root, "teacher", worker_id="root-w0")
    again = TeacherQueue(root, "teacher", worker_id="root-w0")

    assert first.claim_next(owner="root").shard_id == "shard-a"
    assert again.claim_next(owner="root").shard_id == "shard-a"
