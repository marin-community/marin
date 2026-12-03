# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
from finestore.rl.difficulty import Solver
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.difficulty.ledger import append_rows, read_rows
from experiments.post_training.task_curation.difficulty.ledger_sync import (
    CollisionPolicy,
    copy_object,
    sync_ledger,
)
from experiments.post_training.task_curation.difficulty.state import GapReason, LedgerRow, Outcome


def attempt(identity, task, outcome=Outcome.SCORED):
    return LedgerRow(
        "population",
        "source",
        task * 64,
        Solver.SMALL,
        identity,
        outcome,
        None if outcome == Outcome.SCORED else GapReason.GRADER_INFRASTRUCTURE_FAILURE,
        "run",
        0.0,
        "2026-11-24T18:00:00-05:00",
        task_id=task,
        reward=1.0 if outcome == Outcome.SCORED else None,
    )


def test_sync_copies_rows_and_replays_without_new_writes(tmp_path):
    source = str(tmp_path / "source" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(source, [attempt("one", "a"), attempt("retry", "a")])
    first = sync_ledger(source, target)
    assert first.copied["rows"] == 1
    assert read_rows(target) == read_rows(source)
    replay = sync_ledger(source, target)
    assert sum(replay.copied.values()) == 0
    assert replay.skipped["rows"] == 1
    # Each pass records its own digest-named receipt: counts differ between passes.
    receipts = (StoragePath(target) / "v1/imports/*.json").glob()
    assert len(receipts) == 2
    assert read_rows(target) == read_rows(source)


def test_sync_rejects_a_sealed_target(tmp_path):
    source = str(tmp_path / "source" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(source, [attempt("one", "a")])
    (StoragePath(target) / "v1/closed.json").write_text("{}", auto_mkdir=True)
    with pytest.raises(ValueError, match="Target difficulty ledger is sealed"):
        sync_ledger(source, target)


def test_sync_seeds_from_a_sealed_source_without_copying_the_closure(tmp_path):
    source = str(tmp_path / "source" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(source, [attempt("one", "a")])
    (StoragePath(source) / "v1/closed.json").write_text("{}", auto_mkdir=True)
    result = sync_ledger(source, target)
    assert result.copied["rows"] == 1
    assert not (StoragePath(target) / "v1/closed.json").exists()
    assert read_rows(target) == read_rows(source)


def test_sync_appends_new_source_partitions_between_passes(tmp_path):
    source = str(tmp_path / "source" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(source, [attempt("one", "a")])
    first = sync_ledger(source, target)
    assert first.copied["rows"] == 1
    append_rows(source, [attempt("two", "b")])
    second = sync_ledger(source, target)
    assert second.copied["rows"] == 1
    assert second.skipped["rows"] == 1
    assert read_rows(target) == read_rows(source)
    third = sync_ledger(source, target)
    assert sum(third.copied.values()) == 0


def test_sync_skips_campaign_import_receipts_and_writes_its_own(tmp_path):
    source = str(tmp_path / "source" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(source, [attempt("one", "a")])
    campaign_receipt = StoragePath(source) / "v1/imports/campaign-start.json"
    campaign_receipt.write_text('{"campaign_id": "c1"}\n', auto_mkdir=True)
    legacy_import = StoragePath(source) / "v1/imports/0123456789abcdef.json"
    legacy_import.write_text('{"roots": ["run://legacy"]}\n', auto_mkdir=True)
    result = sync_ledger(source, target)
    assert result.copied.get("imports", 0) == 0
    assert not (StoragePath(target) / "v1/imports/campaign-start.json").exists()
    assert not (StoragePath(target) / "v1/imports/0123456789abcdef.json").exists()
    receipts = (StoragePath(target) / "v1/imports/*.json").glob()
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["kind"] == "ledger-sync"
    assert receipt["source"] == source


def test_sync_copies_nested_panel_builds_and_protocol_activations(tmp_path):
    source = str(tmp_path / "source" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(source, [attempt("one", "a")])
    parquet = StoragePath(source) / "v1/panel-builds/abc123/inventory/panel.parquet"
    parquet.write_bytes(b"PNB\x01", auto_mkdir=True)
    activation = StoragePath(source) / "v1/protocol-activations/large/large-context-minus-prompt-20261127-v2.json"
    activation.write_text('{"solver": "large"}\n', auto_mkdir=True)
    result = sync_ledger(source, target)
    assert result.copied["panel-builds"] == 1
    assert result.copied["protocol-activations"] == 1
    assert (StoragePath(target) / "v1/panel-builds/abc123/inventory/panel.parquet").read_bytes() == b"PNB\x01"
    assert (
        json.loads(
            (
                StoragePath(target) / "v1/protocol-activations/large/large-context-minus-prompt-20261127-v2.json"
            ).read_text()
        )["solver"]
        == "large"
    )


def test_sync_fails_closed_on_a_target_object_with_different_bytes(tmp_path):
    source = str(tmp_path / "source" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(source, [attempt("one", "a")])
    sync_ledger(source, target)
    partition = next(iter((StoragePath(target) / "v1/rows/*.jsonl").glob()))
    partition.write_text(json.dumps({"attempt_id": "tampered"}, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="differs"):
        sync_ledger(source, target)


def test_sync_retains_the_earlier_run_output_at_a_colliding_identity(tmp_path):
    # Two campaigns can record different outcomes for the same action identity;
    # the campaign's own writers keep the first record, and so does the sync.
    first_source = str(tmp_path / "first" / "ledger")
    second_source = str(tmp_path / "second" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(first_source, [attempt("one", "a")])
    append_rows(second_source, [attempt("two", "b")])
    first_result = StoragePath(first_source) / "v1/results/shared-action-id.json"
    first_result.write_text('{"status": "completed", "run_root": "gs://first/run"}\n', auto_mkdir=True)
    second_result = StoragePath(second_source) / "v1/results/shared-action-id.json"
    second_result.write_text('{"status": "failed", "run_root": "gs://second/run"}\n', auto_mkdir=True)
    first = sync_ledger(first_source, target)
    assert first.copied["results"] == 1
    second = sync_ledger(second_source, target)
    assert second.copied["results"] == 0
    assert second.retained["results"] == 1
    assert (
        json.loads((StoragePath(target) / "v1/results/shared-action-id.json").read_text())["run_root"]
        == "gs://first/run"
    )


def test_sync_fails_closed_on_a_corrupted_content_addressed_record(tmp_path):
    # Content-addressed directories are never allowed to diverge: a differing
    # byte payload at the same name is corruption, not a second outcome.
    first_source = str(tmp_path / "first" / "ledger")
    second_source = str(tmp_path / "second" / "ledger")
    target = str(tmp_path / "target" / "ledger")
    append_rows(first_source, [attempt("one", "a")])
    append_rows(second_source, [attempt("two", "b")])
    first_manifest = StoragePath(first_source) / "v1/actions/shared-action-id.json"
    first_manifest.write_text('{"action": "first"}\n', auto_mkdir=True)
    second_manifest = StoragePath(second_source) / "v1/actions/shared-action-id.json"
    second_manifest.write_text('{"action": "second"}\n', auto_mkdir=True)
    sync_ledger(first_source, target)
    with pytest.raises(ValueError, match="differs"):
        sync_ledger(second_source, target)


def test_copy_object_validates_row_partition_hash(tmp_path):
    payload = "line\n"
    good_hash = hashlib.sha256(payload.encode()).hexdigest()
    mismatched = StoragePath(str(tmp_path)) / (good_hash + ".jsonl")
    mismatched.write_text("different bytes\n")
    with pytest.raises(ValueError, match="content hash"):
        copy_object(
            mismatched, StoragePath(str(tmp_path / "out")) / "rows" / (good_hash + ".jsonl"), CollisionPolicy.VERIFY
        )
    valid = StoragePath(str(tmp_path)) / "rows" / (good_hash + ".jsonl")
    valid.parent.mkdirs()
    valid.write_text(payload)
    assert (
        copy_object(valid, StoragePath(str(tmp_path / "out")) / "rows" / (good_hash + ".jsonl"), CollisionPolicy.VERIFY)
        == "copied"
    )


def test_copy_object_requires_matching_bytes_at_the_same_name(tmp_path):
    source = StoragePath(str(tmp_path)) / "record.json"
    target = StoragePath(str(tmp_path / "out")) / "record.json"
    source.write_text('{"a": 1}\n')
    assert copy_object(source, target, CollisionPolicy.VERIFY) == "copied"
    assert copy_object(source, target, CollisionPolicy.VERIFY) == "skipped"
    source.write_text('{"a": 2}\n')
    with pytest.raises(ValueError, match="differs"):
        copy_object(source, target, CollisionPolicy.VERIFY)
    assert copy_object(source, target, CollisionPolicy.RETAIN) == "retained"
