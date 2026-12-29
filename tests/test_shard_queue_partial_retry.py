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


def test_archive_resume_takes_precedence_over_a_partial_pack(tmp_path):
    completed_root = tmp_path / "rollouts"
    completed_root.mkdir()
    (completed_root / "resume.parquet").touch()
    queue = TeacherQueue(str(tmp_path), "teacher")
    queue.publish(
        [{"shard_id": shard, "task_keys": ["first", "second"]} for shard in ("fresh", "resume")],
        release="release-v1",
        source="base.parquet",
        completed_root=str(completed_root),
    )
    assert queue.report().done == 1

    queue.request_archive_resume("resume")
    report = queue.report()
    assert report.unclaimed == 2
    assert report.unclaimed_archive_resumes == 1
    for attempt in range(MAX_SHARD_ATTEMPTS):
        claim = queue.claim_next(owner="replacement", priority=lambda entry: int(entry.shard_id == "resume"))
        assert claim is not None and claim.shard_id == "resume"
        queue.complete(
            claim,
            rollout_parquet=str(completed_root / "resume.parquet"),
            rows_written=1 if attempt < MAX_SHARD_ATTEMPTS - 1 else 2,
            region="cw-rno2a",
            state="partial" if attempt < MAX_SHARD_ATTEMPTS - 1 else "complete",
        )

    assert queue.report().done == 1
    assert queue.report().unclaimed_archive_resumes == 0
    assert "resume" in queue.receipt_ids()
    next_claim = queue.claim_next(owner="replacement")
    assert next_claim is not None and next_claim.shard_id == "fresh"


def test_partial_receipt_overrides_imported_output_until_completion(tmp_path):
    completed_root = tmp_path / "rollouts"
    completed_root.mkdir()
    (completed_root / "imported.parquet").touch()
    queue = TeacherQueue(str(tmp_path), "teacher")
    queue.publish(
        [
            {"shard_id": "partial", "task_keys": ["first", "second"]},
            {"shard_id": "imported", "task_keys": ["imported"]},
        ],
        release="release-v1",
        source="base.parquet",
        completed_root=str(completed_root),
    )
    partial_output = completed_root / "partial.parquet"
    claim = queue.claim_next(owner="first")
    assert claim is not None and claim.shard_id == "partial"
    partial_output.touch()
    queue.complete(claim, rollout_parquet=str(partial_output), rows_written=1, region="cw-rno2a", state="partial")

    report = queue.report()
    assert (report.done, report.unclaimed) == (1, 1)
    retry = queue.claim_next(owner="second")
    assert retry is not None and retry.shard_id == "partial"
    queue.complete(retry, rollout_parquet=str(partial_output), rows_written=2, region="cw-rno2a")
    assert queue.report().done == 2
    assert queue.claim_next(owner="third") is None
