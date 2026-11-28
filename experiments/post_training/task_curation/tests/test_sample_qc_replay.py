# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The sealed-receipt replay: fail-closed cache serving and artifact equality."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.models import ReviewRecord, ReviewStatus

from experiments.post_training.task_curation.sample_qc_replay import (
    CacheBackedReviewer,
    _load_receipt_shard,
    load_batch_evidence,
    replay_receipt,
)
from experiments.post_training.task_curation.tests.sample_qc_fixtures import (
    review_verdict,
    sealed_row,
    source_tasks,
)


def _conclusive(tasks):
    return [
        ReviewRecord(task_id=task.id, status=ReviewStatus.REVIEWED, verdict=review_verdict(task.id), detail="")
        for task in tasks
    ]


def test_replay_serves_every_review_from_the_sealed_evidence(tmp_path):
    tasks = source_tasks(40)
    _, row = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks))
    summary = replay_receipt(row, StoragePath(str(tmp_path / "replay")))
    assert summary["source_id"] == "Fixtures:demo"
    assert summary["attempted_count"] == 40
    assert summary["verdict"] == "good"
    assert summary["issue_count"] == 0
    # The replayed batch receipts live under the replay scratch, never the sealed tree.
    replayed = pq.read_table(Path(summary["records_path"])).to_pylist()
    assert replayed
    assert all(row["batch_receipt"].startswith(str(tmp_path / "replay")) for row in replayed)


def test_replayed_observations_equal_the_sealed_records(tmp_path):
    tasks = source_tasks(40)
    reviews = _conclusive(tasks[:38])
    reviews += [
        ReviewRecord(task_id=tasks[38].id, status=ReviewStatus.UNAVAILABLE, verdict=None, detail="no response"),
        ReviewRecord(task_id=tasks[39].id, status=ReviewStatus.UNAVAILABLE, verdict=None, detail="no response"),
    ]
    _, row = sealed_row(tmp_path, "Fixtures:demo", tasks, reviews)
    summary = replay_receipt(row, StoragePath(str(tmp_path / "replay")))
    assert summary["unavailable_count"] == 2
    assert summary["panel_coverage_complete"] is False
    sealed_rows = {
        record["task_id"]: record for record in pq.read_table(Path(row["review"]["records_path"])).to_pylist()
    }
    replayed_rows = {record["task_id"]: record for record in pq.read_table(Path(summary["records_path"])).to_pylist()}
    assert set(sealed_rows) == set(replayed_rows)
    for task_id, sealed in sealed_rows.items():
        replayed = replayed_rows[task_id]
        assert replayed["task_sha256"] == sealed["task_sha256"]
        assert replayed["runtime_sha256"] == sealed["runtime_sha256"]
        assert replayed["review"] == sealed["review"]


def test_replay_aborts_when_the_cache_cannot_answer(tmp_path):
    tasks = source_tasks(40)
    _, row = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks))
    # Drop one review from its sealed batch attempt: the cache no longer answers it.
    attempt = Path(row["review"]["batch_receipts"][0])
    payload = json.loads(attempt.read_text())
    payload["reviews"] = payload["reviews"][:-1]
    attempt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="cannot answer"):
        replay_receipt(row, StoragePath(str(tmp_path / "replay")))


def test_replay_rejects_evidence_off_its_identity_digest(tmp_path):
    tasks = source_tasks(40)
    _, row = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks))
    attempt = Path(row["review"]["batch_receipts"][0])
    payload = json.loads(attempt.read_text())
    payload["identity"]["reviewer"] = {**payload["identity"]["reviewer"], "max_tokens": 1}
    attempt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="does not match its identity digest"):
        load_batch_evidence(row)


def test_cache_backed_reviewer_never_invents_observations(tmp_path):
    tasks = source_tasks(2)
    reviews = _conclusive(tasks)
    _, row = sealed_row(tmp_path, "Fixtures:demo", tasks, reviews)
    evidence = load_batch_evidence(row)
    reviewer = CacheBackedReviewer(row["review"]["reviewer"], evidence)
    served = reviewer.review(tasks[:1], None)
    assert [record.task_id for record in served.reviews] == [tasks[0].id]
    assert served.attempts == []
    with pytest.raises(ValueError, match="cannot answer task"):
        reviewer.review([tasks[0].model_copy(update={"id": "unsealed-task"})], None)


def test_shard_loader_pins_the_registry_bytes(tmp_path, monkeypatch):
    payload = json.dumps({"Fixtures:demo": {"source_id": "Fixtures:demo"}}).encode()
    digest = hashlib.sha256(payload).hexdigest()
    fetched = {}

    def fake_download(repo_id, repo_type, revision, filename):
        fetched["reference"] = (repo_id, repo_type, revision, filename)
        path = tmp_path / "shard.json"
        path.write_bytes(payload)
        return str(path)

    monkeypatch.setattr("experiments.post_training.task_curation.sample_qc_replay.hf_hub_download", fake_download)
    reference = f"hf://open-athena/registry@rev{'0' * 8}/experiments/datasets/sample_qc_receipts/part-000.json"
    assert _load_receipt_shard(reference, digest)["Fixtures:demo"]["source_id"] == "Fixtures:demo"
    assert fetched["reference"] == (
        "open-athena/registry",
        "dataset",
        "rev" + "0" * 8,
        "experiments/datasets/sample_qc_receipts/part-000.json",
    )
    with pytest.raises(ValueError, match="changed against its pin"):
        _load_receipt_shard(reference, "f" * 64)
    with pytest.raises(ValueError, match="requires --receipt-sha256"):
        _load_receipt_shard(reference, None)
