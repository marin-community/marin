# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Admission transitions and catalog-wide lifecycle counts use the DB contract."""

import pytest
from finestore.rl.curation import (
    ActorCensusInput,
    ContentEvidenceReference,
    DatasetRelease,
    NoOracleExecutabilityPolicy,
    NoOracleStaticRetentionEvidence,
)
from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import DataRestriction, PendingStage, SourceStatus
from marina.testing import isolated_database
from sqlalchemy import create_engine, text

from experiments.post_training.task_curation.release_stages.lifecycle_inventory import lifecycle_row
from infra.marina.apps.rl_data_catalog.load import ensure_tables, insert_rows
from infra.marina.apps.rl_data_catalog.release_gateway import CandidateApi
from infra.marina.apps.rl_data_catalog.server.admission_projection import guard_available
from infra.marina.apps.rl_data_catalog.server.filtration import filtration
from infra.marina.apps.rl_data_catalog.server.source_counts import NO_ORACLE_POLICY_SHA256, SourceCountEvidence


@pytest.mark.parametrize("examples", [None, False, "3", -1, 1.5])
def test_available_examples_without_a_nonnegative_integer_become_pending(examples):
    declaration = {"id": "Marin:fixture", "status": "Available", "dataset_revision": "frozen-pin"}
    guarded = guard_available(declaration, {"example_count": examples, "state": "complete"})
    assert guarded["status"] == "Pending"
    assert guarded["pending_claims"][0]["reason"] == "examples-unmeasured"
    assert guarded["dataset_revision"] == "frozen-pin"
    assert declaration["status"] == "Available"


@pytest.mark.parametrize("state", ["pending", "pending_oracle", "pending_static"])
def test_available_without_complete_or_no_oracle_filtration_becomes_pending(state):
    guarded = guard_available({"id": "Marin:fixture", "status": "Available"}, {"example_count": 1, "state": state})
    assert guarded["status"] == "Pending"
    assert guarded["pending_claims"][0]["reason"] == "filtration-incomplete"


def test_an_available_declaration_with_an_unsafe_census_stays_available():
    """The 18-source revert (coordinator, 2026-12-01): an unsafe Daytona census is not an
    admission blocker.

    95e4ffe65e demoted any Available declaration carrying an unsafe census to Excluded,
    which re-derived 18 previously-admitted sources to Excluded and over-applied ruling
    1a073261 (the census's unbuilt_image is a static-model measure that declarative
    builds disprove). The census is a runtime/health note, not an admission claim; the
    landing-time gate (claim_retirement's backend-claim rule) owns the real fail-open.
    """
    for slots in (462, 424):  # stack-php-large-v9 and jest-v5, the fail-open shapes
        declaration = {
            "id": "TaskTrove:laion__exp_rpt_stack-php-large-v9",
            "status": "Available",
            "daytona_safety": "unsafe",
            "daytona_unsafe_reasons": ["unbuilt_image"],
            "daytona_unsafe_details": {
                "unbuilt_image": "agent: Unresolved Docker build context must be built and pinned before execution"
            },
            "daytona_unsafe_counts": {"unbuilt_image": slots},
            "daytona_execution_failures": slots,
            "daytona_machine_slots": slots,
            "daytona_count_basis": f"Complete {slots}-TaskSpec census",
            "exclusion_claims": [],
        }
        guarded = guard_available(declaration, {"example_count": slots, "state": "complete"})
        assert guarded == declaration  # unchanged: Available stays Available


def test_verified_static_zero_becomes_excluded_with_its_audit_receipt():
    binding = {
        "dataset_id": "fixture/data",
        "dataset_revision": "pin",
        "converter_version": "1",
        "converter_revision": "a" * 40,
        "measured_tasks": 2,
        "task_specs_sha256": "b" * 64,
        "evidence_url": "s3://fixture/actor/.artifact.json",
    }
    counts = SourceCountEvidence.model_validate(
        {
            "source_id": "Marin:fixture",
            "input": binding,
            "intended_use": "train",
            "oracle_tasks": 0,
            "static_blocked_tasks": 2,
            "static_reason_counts": {"shared_executor_required": 2},
            "policy": {"uri": "s3://fixture/policy.json", "sha256": NO_ORACLE_POLICY_SHA256},
            "oracle_inventory": {"uri": "s3://fixture/inventory.json", "sha256": "c" * 64},
            "static_audit": {"uri": "s3://fixture/static-audit.json", "sha256": "d" * 64},
        }
    )
    declaration = {
        "id": "Marin:fixture",
        "status": "Available",
        "intended_use": "train",
        "dataset_id": "fixture/data",
        "dataset_revision": "pin",
        "pipeline": {"version": "1"},
        "actor_census_input": counts.input.model_dump(mode="json"),
        "within_source_dedup": {"unique_count": 2},
    }
    guarded = guard_available(declaration, filtration(declaration, counts))
    assert guarded["status"] == "Excluded"
    assert guarded["exclusion_claims"][-1]["reason"] == "static-retention-zero"
    assert guarded["exclusion_claims"][-1]["evidence"]["sha256"] == "d" * 64


@pytest.fixture
def actorless_database_url(database_url):
    with isolated_database(database_url) as url:
        yield url


def test_status_api_counts_include_actorless_pending_intake_in_the_database(actorless_database_url):
    engine = create_engine(actorless_database_url)

    def query(sql, parameters):
        with engine.begin() as connection:
            result = connection.execute(text(sql), parameters)
            return {
                "rows": [dict(row) for row in result.mappings()] if result.returns_rows else [],
                "row_count": result.rowcount,
            }

    try:
        ensure_tables(query, ("atlas_loads", "atlas_current", "atlas_sources", "atlas_source_lifecycle"))
        query(
            "INSERT INTO atlas_loads(load_id,catalog_root,snapshot_id,created_at) "
            "VALUES ('fixture','fixture','snapshot',NOW())",
            {},
        )
        query("INSERT INTO atlas_current(name,load_id) VALUES ('latest','fixture')", {})
        rows = (
            LifecycleRow(id="Marin:admitted", display_name="Marin · admitted", status=SourceStatus.AVAILABLE),
            LifecycleRow(
                id="Marin:intake",
                display_name="Marin · intake",
                status=SourceStatus.PENDING,
                stage=PendingStage.INTAKE_QUEUED,
                owner="pending-sweep",
            ),
        )
        insert_rows(
            query,
            "atlas_source_lifecycle",
            "id TEXT,status TEXT,stage TEXT,record JSONB",
            "fixture",
            [row.storage_row() for row in rows],
        )
        api = CandidateApi(query)
        try:
            document = api.get("api/source-statuses")
        finally:
            api.close()
        assert document["counts"] == {"Available": 1, "Pending": 1, "Excluded": 0, "Deprecated": 0}
        intake = next(row for row in document["sources"] if row["id"] == "Marin:intake")
        assert intake["owner"] == "pending-sweep"
        assert "dataset_revision" not in intake and "actor_census_input" not in intake
        assert query("SELECT COUNT(*) AS count FROM atlas_source_lifecycle WHERE status='Pending'", {})["rows"] == [
            {"count": document["counts"]["Pending"]}
        ]
    finally:
        engine.dispose()


@pytest.mark.parametrize("stale", [False, True])
def test_current_sealed_static_receipt_backfills_examples_without_borrowing_a_foreign_pin(stale):
    binding = ActorCensusInput(
        dataset_id="fixture/data",
        dataset_revision="pin",
        converter_version="1",
        converter_revision="a" * 40,
        measured_tasks=3,
        task_specs_sha256="b" * 64,
        evidence_url="s3://fixture/actor/.artifact.json",
    )
    release = DatasetRelease(repo=binding.dataset_id, revision=binding.dataset_revision, url="https://example.test/pin")
    policy = NoOracleExecutabilityPolicy(
        version=1,
        executability_proof_required_for_no_oracle=False,
        decision=ContentEvidenceReference(uri="s3://fixture/ruling", sha256="c" * 64),
    )
    receipt = NoOracleStaticRetentionEvidence(
        source_id="Marin:fixture",
        source_release=release,
        current_input=binding,
        intended_use="train",
        retained_cohort=ContentEvidenceReference(uri="s3://fixture/cohort", sha256="d" * 64),
        retained_count=3,
        static_retained_count=2,
        exclusion_counts={"unpinned_environment": 1},
        oracle_filter=ContentEvidenceReference(uri="s3://fixture/static-filter.json", sha256="e" * 64),
        policy_sha256=policy.sha256,
    )
    declared_binding = binding.model_copy(update={"task_specs_sha256": "f" * 64}) if stale else binding
    declaration = {
        "id": "Marin:fixture",
        "status": "Available",
        "dataset_id": binding.dataset_id,
        "dataset_revision": binding.dataset_revision,
        "pipeline": {"version": "1"},
        "current_release": release.model_dump(mode="json"),
        "actor_census_input": declared_binding.model_dump(mode="json"),
        "within_source_dedup": {"unique_count": 3},
        "intended_use": "train",
        "no_oracle_static_retention": receipt.model_dump(mode="json"),
        "no_oracle_executability_policy": policy.model_dump(mode="json"),
    }
    projection = filtration(declaration)
    guarded = guard_available(declaration, projection)
    if stale:
        assert guarded["status"] == "Pending"
        assert projection["example_count"] is None
    else:
        assert guarded["status"] == "Available"
        assert projection["state"] == "static_retained" and projection["example_count"] == 2
        assert projection["static_retention_receipt"]["oracle_filter"]["sha256"] == "e" * 64


def test_private_metadata_without_population_keeps_its_db_lifecycle_and_unknown_counts():
    declaration = {
        "id": "Marin:unmeasured",
        "status": "Excluded",
        "intended_use": "train",
        "data_restriction": DataRestriction.PRIVATE_ALWAYS.value,
        "exclusion_claims": [
            {
                "reason": "measurement-receipts-incomplete",
                "evidence": {
                    "kind": "missing-artifact",
                    "message": "Measurement chain is absent",
                    "expected": "measurement-receipt-set",
                },
            }
        ],
    }
    projection = filtration(declaration)
    assert projection["state"] == "unmeasured"
    assert projection["example_count"] is None and projection["population_count"] is None
    row = lifecycle_row(guard_available(declaration, projection))
    assert row.status is SourceStatus.EXCLUDED and row.content_withheld
    assert row.exclusion_claims[0].reason.value == "measurement-receipts-incomplete"


def _carried_declaration() -> dict:
    return {
        "id": "Marin:fixture",
        "status": "Available",
        "intended_use": "train",
        "dataset_id": "fixture/data",
        "dataset_revision": "pin",
        "pipeline": {"version": "1"},
        "actor_census_input": {
            "dataset_id": "fixture/data",
            "dataset_revision": "pin",
            "converter_version": "1",
            "converter_revision": "c" * 8,
            "measured_tasks": 5,
            "task_specs_sha256": "a" * 64,
            "evidence_url": "https://example.test/census",
        },
        "within_source_dedup": {"unique_count": 5},
        "task_count": 5,
        "current_release": {"repo": "fixture/data", "revision": "pin", "url": "https://example.org/pin"},
        "carried_admission": {
            "source_id": "Marin:fixture",
            "ruling_date": "2026-12-02",
            "coordinator_message_id": "91922795fd9299c49ebe9c02da528e3e",
        },
    }


def test_a_carried_admission_serves_available_without_an_oracle_receipt():
    declaration = _carried_declaration()
    guarded = guard_available(declaration, filtration(declaration, None))
    assert guarded["status"] == "Available"
    projection = filtration(declaration, None)
    assert projection["state"] == "carried"
    assert projection["example_count"] == 5
    assert "no-flip" in projection["reason"]


def test_a_carry_on_another_source_or_a_drifted_input_is_not_honored():
    foreign = {**_carried_declaration(), "id": "Marin:other"}
    projection = filtration(foreign, None)
    assert projection["state"] == "pending"
    drifted = {
        **_carried_declaration(),
        "actor_census_input": {**_carried_declaration()["actor_census_input"], "dataset_revision": "moved"},
    }
    assert filtration(drifted, None)["state"] == "pending"
    counted = {key: value for key, value in _carried_declaration().items() if key != "carried_admission"}
    assert filtration(counted, None)["state"] == "pending"
    assert guard_available(counted, filtration(counted, None))["status"] == "Pending"


def test_a_carried_row_with_an_oracle_filtration_uses_its_receipt_first():
    """A row that regains a real admission stops carrying: the receipt governs."""
    declaration = _carried_declaration()
    policy = NoOracleExecutabilityPolicy.model_validate(
        {
            "version": 1,
            "executability_proof_required_for_no_oracle": False,
            "decision": ContentEvidenceReference(uri="s3://test/policy", sha256="d" * 64),
        }
    )
    receipt = NoOracleStaticRetentionEvidence.model_validate(
        {
            "source_id": "Marin:fixture",
            "current_input": declaration["actor_census_input"],
            "source_release": declaration["current_release"],
            "intended_use": "train",
            "retained_cohort": ContentEvidenceReference(uri="s3://test/cohort", sha256="a" * 64),
            "retained_count": 5,
            "static_retained_count": 5,
            "exclusion_counts": {},
            "oracle_filter": ContentEvidenceReference(uri="s3://test/filter", sha256="b" * 64),
            "policy_sha256": policy.sha256,
        }
    )
    sealed = {
        **declaration,
        "actor_census_input": receipt.current_input.model_dump(mode="json"),
        "no_oracle_executability_policy": policy.model_dump(mode="json"),
        "no_oracle_static_retention": receipt.model_dump(mode="json"),
    }
    projection = filtration(sealed, None)
    assert projection["state"] == "static_retained"
