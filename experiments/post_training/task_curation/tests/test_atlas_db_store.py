# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""DB-owned lifecycle, lossless legacy imports and release cuts on real Postgres."""

import argparse
import hashlib
import json
from dataclasses import replace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_models import PopulationPin, SourceRegistryRow, StageReceiptRow
from experiments.post_training.task_curation.atlas_db_store import (
    configured_atlas_store,
    cut_release_load,
    import_legacy_truth_stores,
    verify_parity,
)
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.__main__ import land_and_claim
from experiments.post_training.task_curation.ingest_stages.carry_forward import carry_forward_from_store
from experiments.post_training.task_curation.ingest_stages.db_qualification import commit_qualification
from experiments.post_training.task_curation.ingest_stages.eligibility import require_db_starting_state
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob, execution_pin
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestStage
from experiments.post_training.task_curation.ingest_stages.queue import QueueClaim, QueueSelection
from experiments.post_training.task_curation.ingest_stages.receipts import (
    StageInputs,
    StageReceipt,
    record_stage_receipt,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from infra.marina.apps.rl_data_catalog.migrate import apply_migrations

SOURCE_ID = "Test:fixture"
REVISION = "a" * 40


def declaration(status="Pending", **fields):
    return {
        "id": SOURCE_ID,
        "display_name": "Fixture",
        "dataset_id": "a/b",
        "dataset_revision": REVISION,
        "status": status,
        "stage": "Measurements pending" if status == "Pending" else None,
        "owner": "fixture",
        **fields,
    }


def policy(mode="ingest", **fields):
    return IngestConfig.model_validate(
        {
            "source_id": SOURCE_ID,
            "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
            "converter_module": "experiments.post_training.task_curation.datasets.rst",
            "intended_use": ["train"],
            "cluster": "cw-us-east-02a",
            "mode": mode,
            **fields,
        }
    )


def execution(config, root):
    return IngestExecution(
        policy=config,
        source_revision=REVISION,
        artifact_version="2026.12.05.1",
        artifact_root=str(root),
        worker_argv=("python", "-m", "worker"),
        initial_artifacts={},
    )


def test_import_round_trip_preserves_empty_shards_unknown_rows_and_pinned_payloads(
    tmp_path,
    monkeypatch,
    atlas_registry_store,
):
    datasets = tmp_path / "datasets"
    receipts = datasets / "census_receipts"
    receipts.mkdir(parents=True)
    claim = {
        "reason": "grader-defect",
        "evidence": {
            "kind": "missing-artifact",
            "message": "Pinned grader requires repair.",
            "expected": "grader-defect-remeasurement-receipt",
        },
    }
    (datasets / "exclusion_claims.json").write_text(json.dumps({"version": 1, "claims": {SOURCE_ID: [claim]}}))
    (datasets / "carried_admissions.json").write_text(json.dumps({"Retired:source": {"ruling": "kept"}}))
    (receipts / "part-001.json").write_text("{}\n")
    payload = {"Test:fixture": {"dataset_id": "a/b", "dataset_revision": REVISION, "count": 17}}
    archived = tmp_path / "registry.json"
    archived.write_text(json.dumps(payload))
    pointer = {
        "repo": "a/registry",
        "revision": REVISION,
        "path": "receipts.json",
        "sha256": hashlib.sha256(archived.read_bytes()).hexdigest(),
    }
    (receipts / "part-000.json").write_text(json.dumps(pointer))
    licenses = datasets / "license_receipts"
    licenses.mkdir()
    (licenses / "index.json").write_text(
        json.dumps(
            {
                "repo": "a/registry",
                "revision": REVISION,
                "references": [pointer, pointer],
            }
        )
    )
    # The remote-file boundary still runs the real RegistryReference digest check.
    monkeypatch.setattr("experiments.post_training.task_curation.registry.hf_hub_download", lambda **kwargs: archived)
    snapshot = {
        "provenance": {"snapshot_id": "reviewed-fixture"},
        "sources": {SOURCE_ID: declaration("Available", exclusion_claims=[])},
    }
    store = atlas_registry_store
    first = import_legacy_truth_stores(store, datasets, lifecycle_snapshot=snapshot)
    updated_at = store.connection.execute(text("SELECT updated_at FROM atlas_source_registry")).scalar_one()
    assert first == import_legacy_truth_stores(store, datasets)
    assert store.connection.execute(text("SELECT updated_at FROM atlas_source_registry")).scalar_one() == updated_at
    assert verify_parity(store, datasets) == first
    assert first["documents"] == 5
    assert first["entries"] == 5
    archive = next(row for row in store.receipts() if row.source_id == "legacy-document:census_receipts/part-000.json")
    indexed_licenses = [row for row in store.receipts() if row.stage == "legacy/license_receipts"]
    assert len(indexed_licenses) == 2
    assert len({row.impl_version for row in indexed_licenses}) == 2
    assert all(row.payload["record"]["count"] == 17 for row in indexed_licenses)
    assert archive.payload["resolved"] == payload
    assert archive.payload["raw_json"] == (receipts / "part-000.json").read_text()
    assert store.source(SOURCE_ID).status == "Excluded"
    assert store.source(SOURCE_ID).exclusion_claims == [claim]
    store.upsert_source(replace(store.source(SOURCE_ID), status="Available", exclusion_claims=[]))
    with pytest.raises(ValueError, match="parity failed"):
        verify_parity(store, datasets)
    with pytest.raises(ValueError, match="overwrite changed DB lifecycle"):
        import_legacy_truth_stores(store, datasets)
    assert store.source(SOURCE_ID).status == "Available"


def test_migration_reapply_and_cut_keep_snapshots_stable_and_ignore_other_pins(atlas_registry_store):
    store = atlas_registry_store
    apply_migrations(store.connection)
    source = SourceRegistryRow.from_declaration(declaration())
    store.upsert_source(source)
    pin = PopulationPin("a/b", REVISION)
    old_pin = PopulationPin("a/b", "b" * 40)
    for subject, version, passed in [(pin, "v1", True), (pin, "v2", False), (old_pin, "v1", True)]:
        store.record_receipt(
            StageReceiptRow(
                SOURCE_ID,
                subject.digest(),
                "census",
                version,
                "c" * 64,
                "s3://bucket/receipt",
                passed,
                {"population_pin": {"dataset_id": subject.dataset_id, "dataset_revision": subject.dataset_revision}},
            )
        )
    cut_release_load(store, "first", "snapshot-1")
    row = (
        store.connection.execute(text("SELECT status, record FROM atlas_source_lifecycle WHERE load_id='first'"))
        .mappings()
        .one()
    )
    assert row["status"] == "Pending"
    snapshot = (
        store.connection.execute(
            text("SELECT source_registry_snapshot, stage_receipts_snapshot FROM atlas_loads WHERE load_id='first'")
        )
        .mappings()
        .one()
    )
    assert snapshot["source_registry_snapshot"][0]["source_id"] == SOURCE_ID
    assert [(r["pin_sha256"], r["impl_version"]) for r in snapshot["stage_receipts_snapshot"]] == [(pin.digest(), "v1")]
    store.upsert_source(
        replace(
            source,
            status="Excluded",
            stage=None,
            exclusion_claims=[
                {
                    "reason": "grader-defect",
                    "evidence": {
                        "kind": "missing-artifact",
                        "message": "Grader requires repair.",
                        "expected": "grader-defect-remeasurement-receipt",
                    },
                }
            ],
        )
    )
    cut_release_load(store, "second", "snapshot-2")
    assert (
        store.connection.execute(text("SELECT status FROM atlas_source_lifecycle WHERE load_id='first'")).scalar_one()
        == "Pending"
    )
    assert (
        store.connection.execute(text("SELECT status FROM atlas_source_lifecycle WHERE load_id='second'")).scalar_one()
        == "Excluded"
    )
    assert store.connection.execute(text("SELECT load_id FROM atlas_current WHERE name='latest'")).scalar_one() is None
    # The existing lifecycle stage constraint must roll back the load header too.
    store.upsert_source(replace(source, stage=None))
    with pytest.raises(DBAPIError, match="check constraint"):
        cut_release_load(store, "invalid", "snapshot-3")
    assert store.connection.execute(text("SELECT count(*) FROM atlas_loads WHERE load_id='invalid'")).scalar_one() == 0


@pytest.mark.parametrize("mode", ["ingest", "repair", "continue"])
def test_current_lifecycle_gates_and_qualification_retire_claims_atomically(tmp_path, atlas_registry_store, mode):
    store = atlas_registry_store
    config = policy(mode)
    claim = {
        "reason": "grader-defect",
        "evidence": {
            "kind": "missing-artifact",
            "message": "Pinned grader needs repair.",
            "expected": "grader-defect-remeasurement-receipt",
        },
    }
    pending = {
        "reason": "examples-unmeasured",
        "evidence": {
            "kind": "missing-artifact",
            "message": "Admission examples remain unmeasured.",
            "expected": "count-evidence",
        },
    }
    if mode == "ingest":
        require_db_starting_state(config, store)
    initial = (
        declaration("Excluded", exclusion_claims=[claim]) if mode == "repair" else declaration(pending_claims=[pending])
    )
    store.upsert_source(SourceRegistryRow.from_declaration(initial))
    require_db_starting_state(config, store)
    output = seal_manifest({"passed": True}, str(tmp_path / "report.json"))
    run = execution(config, tmp_path)
    admitted = declaration("Available")
    identity = commit_qualification(store, run, output, admitted)
    assert store.source(SOURCE_ID).status == "Available"
    qualification = next(row for row in store.receipts() if row.stage == "qualification")
    assert qualification.payload["retired_claims"] == ([claim] if mode == "repair" else [])
    assert commit_qualification(store, run, output, admitted) == identity
    with pytest.raises(ValueError):
        require_db_starting_state(config, store)
    with pytest.raises(ValueError, match="requires an Excluded"):
        require_db_starting_state(policy("repair"), store)


def test_carry_reuses_db_evidence_and_refuses_stale_inputs_and_failed_rows(tmp_path, atlas_registry_store):
    store = atlas_registry_store
    artifact = seal_manifest({"tasks": 17}, str(tmp_path / "population.json"))
    inputs = StageInputs(
        stage=IngestStage.CENSUS,
        source_id=SOURCE_ID,
        config_sha256="a" * 64,
        source_revision=REVISION,
        worker_argv_sha256="b" * 64,
        dependencies={},
        artifacts={"population": artifact},
    )
    receipt = StageReceipt(inputs=inputs, outputs={"census": artifact})
    reference = seal_manifest(receipt.model_dump(mode="json"), str(tmp_path / "receipt.json"))
    config = policy(carry_forward={"receipts": {"census": [reference.model_dump(mode="json")]}})
    run = execution(config, tmp_path)
    job = StageJob(execution=run, inputs=inputs, output_root=str(tmp_path / "carried"))
    record_stage_receipt(store, execution_pin(run), receipt, reference)
    outputs = carry_forward_from_store(job, store)
    assert outputs["census"] == artifact
    assert read_ref(outputs["carry-bindings"])["receipts"][0]["sha256"] == reference.sha256
    changed = inputs.model_copy(update={"artifacts": {}})
    with pytest.raises(ValueError, match="records artifact population"):
        carry_forward_from_store(replace(job, inputs=changed), store)
    store.connection.execute(text("UPDATE atlas_stage_receipts SET passed=FALSE"))
    with pytest.raises(ValueError, match="no passing census"):
        carry_forward_from_store(job, store)


def test_host_qualification_commits_from_metadata_without_fetching_regional_populations(
    tmp_path,
    monkeypatch,
    ingest_registry_database,
    remote,
):
    monkeypatch.setenv("GITHUB_TOKEN", "fixture-token")
    config = policy()
    run = execution(config, tmp_path)
    queue = QueueClaim(
        selection=QueueSelection(
            source_id=SOURCE_ID,
            policy_sha256=config.digest(),
            queue_sha256="a" * 64,
            row="fixture queue row",
            requester_issue=None,
        ),
        claimed_row_sha256="b" * 64,
    )
    claim_ref = seal_manifest(queue.model_dump(mode="json"), str(tmp_path / "claim.json"))
    run = run.model_copy(update={"initial_artifacts": {"queue-claim": claim_ref}})
    declaration_ref = seal_manifest(declaration("Available"), str(tmp_path / "declaration.json"))
    # These objects deliberately do not exist in the in-memory S3 boundary. A
    # host that streams regional inputs/outputs cannot complete this transaction.
    regional = ArtifactRef(uri="s3://unread-population/tasks.parquet", sha256="c" * 64)
    receipt_ref = ArtifactRef(uri="s3://unread-population/receipt.json", sha256="d" * 64)
    inputs = StageInputs(
        stage=IngestStage.DECLARE,
        source_id=SOURCE_ID,
        config_sha256=config.digest(),
        source_revision=run.source_revision,
        worker_argv_sha256=canonical_sha256({"argv": list(run.worker_argv)}),
        dependencies={},
        artifacts={"population": regional},
    )
    receipt = StageReceipt(inputs=inputs, outputs={"declaration": declaration_ref, "population": regional})
    with configured_atlas_store() as store:
        store.record_receipt(
            StageReceiptRow(
                SOURCE_ID,
                execution_pin(run).digest(),
                IngestStage.DECLARE.value,
                "v1",
                receipt_ref.sha256,
                receipt_ref.uri,
                True,
                {
                    "receipt": receipt.model_dump(mode="json"),
                    "population_pin": {
                        "dataset_id": config.upstream.repository,
                        "dataset_revision": config.upstream.revision,
                    },
                },
            )
        )
    report = seal_manifest(
        {
            "stage_receipt": receipt_ref.model_dump(mode="json"),
            "outputs": {name: ref.model_dump(mode="json") for name, ref in receipt.outputs.items()},
        },
        str(tmp_path / "completed.json"),
    )
    result = land_and_claim(argparse.Namespace(watchdog_feed=tmp_path / "alerts.jsonl"), run, report)
    assert result["status"] == "Available"
    with configured_atlas_store() as store:
        assert store.source(SOURCE_ID).status == "Available"
        assert len([row for row in store.receipts() if row.stage == "qualification"]) == 1
