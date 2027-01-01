# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Datakit SFT decisions one frozen Atlas load carries are served with the catalog rows."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from finestore.rl.curation import Verdict, pinned_dataset_url
from finestore.rl.status_taxonomy import ExclusionReason, PendingStage, SourceStatus
from finestore.sft import (
    SFT_FILE_STAGES,
    DatasetVariantInput,
    SftDecontaminationEvidence,
    SftEvalFamily,
    SftEvidenceReference,
    SftMixingStats,
    SftPreparationReceipt,
    SftStage,
)
from finestore.sft_mixing import ConversationMeasurement, SftMixingMeasurements
from finestore.sft_qc import (
    SFT_QC_CHECKS,
    SFT_QC_PANEL_SIZE,
    SftPiiScan,
    SftQcFinding,
    SftQcRecord,
    verdict_for_counts,
)
from finestore.sft_sample import SFT_SAMPLE_SEED
from marin.datakit.sft_license import SftLicenseDisposition
from marin.datakit.sft_qc import require_published_sft_qc
from marin.datakit.sft_sources import (
    all_sft_registrations,
    all_sft_sources,
    first_party_sft_repair,
    per_item_license_repair,
    registered_source_pin,
)
from marina.db import UrlDatabase, engine_for
from rl_data_catalog.migrate import apply_migrations
from rl_data_catalog.server.atlas_v2_bridge import (
    _canonical_source_type,
    _reconcile_filtration_count,
    active_v2_load,
    apply_atlas_v2_schema,
    overlay_v2_sources_payload,
    v2_source_response,
)
from rl_data_catalog.server.sft_ledger import sft_source_response, sft_source_row, sft_status_rows
from rl_data_catalog.sft_inventory import (
    datakit_sft_inventory,
    excluded_sft_sources,
    filer_url,
    read_sft_receipts,
    sft_source_identity,
)
from sqlalchemy import Engine, text

APP = "atlas_sft_ledger"
LOAD_ID = "load-sft-ledger"
MAIN_COMMIT = "a" * 40
RUN_ID = str(uuid4())


def sft_mixing(rows: int, conversations: int) -> SftMixingStats:
    """A mixing summary over ``conversations`` retained single-turn conversations of 100 tokens."""
    measurements = SftMixingMeasurements()
    for _ in range(conversations):
        measurements.add(ConversationMeasurement(token_length=100, supervised_tokens=50, turns=1, language_id="und"))
    return measurements.stats(rows=rows)


def sft_content_qc(*, population: int, issues: int, verdict: Verdict | None = None) -> SftQcRecord:
    """A content-QC record over a 100-conversation panel of one source."""
    return SftQcRecord(
        judge_spec_id="1" * 64,
        judge_model="reviewer",
        population_size=population,
        sample_size=min(population, SFT_QC_PANEL_SIZE),
        seed=SFT_SAMPLE_SEED,
        sample_sha256="2" * 64,
        reviewed=min(population, SFT_QC_PANEL_SIZE),
        inconclusive_count=0,
        issue_count=issues,
        verdict=verdict if verdict is not None else verdict_for_counts(min(population, SFT_QC_PANEL_SIZE), issues),
        checks=tuple(sorted(SFT_QC_CHECKS)),
        findings=[
            SftQcFinding(conversation_id=f"row-{index}", verdict=Verdict.BAD, note="cut off mid-sentence")
            for index in range(issues)
        ],
    )


def sft_receipt(
    name: str, *, chat_rows: int = 1_000, training_rows: int = 1_000, qc: SftQcRecord | None = None
) -> SftPreparationReceipt:
    """A registration receipt for one registered source with the requested population."""
    repository, revision = registered_source_pin(name)
    evidence = SftEvidenceReference(uri=f"evidence/{name}", sha256="0" * 64)
    dropped = chat_rows - training_rows
    return SftPreparationReceipt(
        input=DatasetVariantInput(
            source_id=name, variant_id=name, repository=repository, revision=revision, data_sha256="0" * 64
        ),
        registry_source=name,
        implementation_sha256="0" * 64,
        stages={stage: evidence for stage in SftStage},
        status="remediated" if dropped else "clean",
        decontaminated_against=SftDecontaminationEvidence(
            eval_corpus_version="corpus-1",
            items_version="items-1",
            key_width=20,
            scorer_version="scorer-1",
            cutoff=0.5,
            eval_keys_uri="s3://keys/corpus-1",
            aa=("aa/benchmark",),
            lm_eval=("lm-eval/benchmark",),
            uncheatable=("uncheatable/benchmark",),
            atlas_references=("atlas/reference",),
            matched_evals={"lm-eval/benchmark": dropped} if dropped else {},
        ),
        eval_manifests={family: evidence for family in SftEvalFamily},
        eval_policy_sha256="0" * 64,
        output_manifest=evidence,
        tokenizer=evidence,
        chat_template_sha256="0" * 64,
        input_rows=chat_rows,
        training_rows=training_rows,
        dropped_rows=dropped,
        duplicate_dropped_rows=0,
        chat_rows=chat_rows,
        normalization_counters={"conversion": {"rows": chat_rows}},
        stage_files={stage: evidence for stage in SFT_FILE_STAGES},
        training_tokens=chat_rows * 10,
        supervised_tokens=chat_rows * 5,
        mixing_stats=sft_mixing(chat_rows, training_rows),
        pii_scan=(
            SftPiiScan(
                population_size=training_rows,
                sample_size=min(training_rows, SFT_QC_PANEL_SIZE),
                seed=SFT_SAMPLE_SEED,
                sample_sha256="2" * 64 if qc is not None else "3" * 64,
                hits=[],
                kind_counts={},
            )
            if qc is not None
            else None
        ),
        qc=qc,
        training_sha256="0" * 64,
        completed_at=datetime(2026, 12, 29, tzinfo=UTC),
    )


def declarations(*, chat_rows: int = 1_000, training_rows: int = 900) -> dict[str, tuple[str, dict[str, Any]]]:
    """Every Datakit SFT decision projected to the declaration one frozen load carries."""
    receipts = {
        name: sft_receipt(name, chat_rows=chat_rows, training_rows=training_rows) for name in all_sft_registrations()
    }
    return {
        source.id: (source.declaration.status, source.declaration.model_dump(mode="json"))
        for source in datakit_sft_inventory(receipts)
    }


def _insert_sft_load(connection) -> None:
    rows = declarations()
    available = sum(source_status == "Available" for source_status, _ in rows.values())
    pending = sum(source_status == "Pending" for source_status, _ in rows.values())
    excluded = sum(source_status == "Excluded" for source_status, _ in rows.values())
    connection.execute(
        text(
            """
            INSERT INTO atlas_v2_loads (
                load_id, main_commit_sha, run_id, available_sources, drifted_sources, pending_sources,
                excluded_sources, deprecated_sources, total_tasks, open_action_items_json, created_at,
                sft_inventory_sha256
            ) VALUES (
                :load_id, :main_commit_sha, :run_id, :available, 0, :pending, :excluded, 0, 0,
                '[]'::jsonb, NOW(), :digest
            )
            """
        ),
        {
            "load_id": LOAD_ID,
            "main_commit_sha": MAIN_COMMIT,
            "run_id": RUN_ID,
            "available": available,
            "pending": pending,
            "excluded": excluded,
            "digest": "e" * 64,
        },
    )
    connection.execute(
        text(
            "INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id) "
            "VALUES (1, :load_id, NULL, :run_id)"
        ),
        {"load_id": LOAD_ID, "run_id": RUN_ID},
    )
    for source_id, (status, declaration) in rows.items():
        connection.execute(
            text(
                """
                INSERT INTO atlas_v2_load_sources (
                    load_id, source_id, status, final_tasks_uri, final_tasks_sha256, final_task_count,
                    receipts_json, drift_json, intended_use, declared_tags_json, declaration
                ) VALUES (
                    :load_id, :source_id, :status, NULL, NULL, NULL,
                    CAST(:receipts AS jsonb), NULL, :intended_use, CAST(:tags AS jsonb), CAST(:declaration AS jsonb)
                )
                """
            ),
            {
                "load_id": LOAD_ID,
                "source_id": source_id,
                "status": status,
                "receipts": json.dumps({}),
                "intended_use": declaration.get("intended_use"),
                "tags": json.dumps(declaration.get("tags") or []),
                "declaration": json.dumps(declaration),
            },
        )


def test_a_frozen_sft_declaration_projects_into_the_served_row_shape() -> None:
    load = {"created_at": datetime(2026, 12, 29, tzinfo=UTC)}
    rows = declarations()
    admitted_id = next(source_id for source_id, (status, _) in rows.items() if status == "Available")
    excluded_id = next(source_id for source_id, (status, _) in rows.items() if status == "Excluded")

    admitted = sft_source_row(rows[admitted_id][1], load)
    assert admitted["status"] == "Available"
    assert admitted["type"] == "SFT"
    assert admitted["intended_use"] == "train"
    assert admitted["method_tags"] == ["SFT-viable"]
    assert admitted["result"] == "GOOD"
    assert admitted["contamination_status"] == "REMEDIATED"
    assert admitted["lexical_contamination"]["contaminated_tasks"] == 100
    assert admitted["filtration"]["example_count"] == admitted["sft_registration"]["training_rows"]
    assert admitted["independent_qc"]["admitted"] == admitted["sft_registration"]["training_rows"]
    assert admitted["difficulty"]["models"]
    assert "within_source_dedup" not in admitted

    excluded = sft_source_row(rows[excluded_id][1], load)
    assert excluded["status"] == "Excluded"
    assert excluded["filtration"]["example_count"] is None
    assert excluded["exclusion_claims"][0]["reason"] in {reason.value for reason in ExclusionReason}


def test_available_sft_projects_qc_result_issue_rate_and_contamination() -> None:
    load = {"created_at": datetime(2026, 12, 31, tzinfo=UTC)}
    name = next(iter(all_sft_registrations()))
    qc = sft_content_qc(population=900, issues=12, verdict=Verdict.SOME_ISSUES)
    receipts = {source: sft_receipt(source, chat_rows=1_000, training_rows=1_000) for source in all_sft_registrations()}
    receipts[name] = sft_receipt(name, chat_rows=1_000, training_rows=900, qc=qc)
    by_name = {row.declaration.name: row for row in datakit_sft_inventory(receipts)}

    remediated_decl = by_name[name].declaration.model_dump(mode="json")
    remediated = sft_source_row(remediated_decl, load)
    assert remediated["result"] == "SOME_ISSUES"
    assert remediated["issue_rate"] == pytest.approx(0.12)
    assert remediated["quality"] == "SAMPLE"
    assert remediated["contamination_status"] == "REMEDIATED"
    assert remediated["lexical_contamination"]["measured_tasks"] == 1_000
    assert remediated["lexical_contamination"]["contaminated_tasks"] == 100

    detail = sft_source_response(remediated_decl, load, reason=by_name[name].reason)
    assert detail["result"] == "SOME_ISSUES"
    assert detail["issue_rate"] == pytest.approx(0.12)
    assert detail["contamination_status"] == "REMEDIATED"

    clean_name = next(source for source in all_sft_registrations() if source != name)
    clean_decl = by_name[clean_name].declaration.model_dump(mode="json")
    clean = sft_source_row(clean_decl, load)
    assert clean["contamination_status"] == "NO ISSUES"
    assert clean["lexical_contamination"]["contaminated_tasks"] == 0


def test_available_sft_refuses_missing_qc_or_decontamination() -> None:
    load = {"created_at": datetime(2026, 12, 31, tzinfo=UTC)}
    rows = declarations()
    admitted_id = next(source_id for source_id, (status, _) in rows.items() if status == "Available")
    base = rows[admitted_id][1]

    no_qc = {**base, "independent_qc": None, "sft_registration": {**base["sft_registration"], "qc": None}}
    with pytest.raises(ValueError, match="no QC verdict"):
        sft_source_row(no_qc, load)

    no_decon = {**base, "sft_registration": {**base["sft_registration"], "decontaminated_against": None}}
    with pytest.raises(ValueError, match="no decontamination evidence"):
        sft_source_row(no_decon, load)


def test_canonical_source_type_and_filtration_reconciliation() -> None:
    assert _canonical_source_type(raw_type="RLVR", intended_use="train") == "RLVR"
    assert _canonical_source_type(raw_type="Agentic", intended_use="train") == "RLVR"
    assert _canonical_source_type(raw_type="", intended_use="train") == "RLVR"
    assert _canonical_source_type(raw_type="Alignment", intended_use="train") == "RLHF"
    assert _canonical_source_type(raw_type="RLHF", intended_use="train") == "RLHF"
    assert _canonical_source_type(raw_type="eval", intended_use="eval") == "EVAL"
    assert _canonical_source_type(raw_type="RLVR", intended_use="eval") == "EVAL"
    assert _canonical_source_type(raw_type="SFT", intended_use="train") == "SFT"
    with pytest.raises(ValueError, match="Unrecognized source type"):
        _canonical_source_type(raw_type="mystery", intended_use="train")

    stale = {
        "state": "static_retained",
        "example_count": 795_290,
        "admitted_count": 795_290,
        "population_count": 795_290,
    }
    reconciled = _reconcile_filtration_count(stale, 730_254)
    assert reconciled["example_count"] == 730_254
    assert reconciled["admitted_count"] == 730_254
    assert reconciled["population_count"] == 795_290


@pytest.fixture(scope="module")
def sft_load_engine(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        apply_migrations(connection)
        apply_atlas_v2_schema(connection)
        _insert_sft_load(connection)
    yield engine
    engine.dispose()


def served_rows(connection) -> dict[str, dict[str, Any]]:
    load = active_v2_load(connection)
    assert load is not None
    payload = overlay_v2_sources_payload(connection, load, {"sources": []})
    return {row["id"]: row for row in payload["sources"]}


def test_every_sft_decision_is_served_with_its_typed_decision(sft_load_engine: Engine) -> None:
    with sft_load_engine.connect() as connection:
        rows = served_rows(connection)
    expected = declarations()
    assert set(rows) == set(expected)
    for source_id, (status, declaration) in expected.items():
        row = rows[source_id]
        assert row["status"] == status
        assert row["type"] == "SFT"
        assert row["intended_use"] == "train"
        assert row["method_tags"] == ["SFT-viable"]
        assert row["task_count"] is None
        assert row["assessment"]["status"] == "skipped"
        assert row["dataset_id"] == declaration["dataset_id"]
        assert row["dataset_revision"] == declaration["dataset_revision"]
        if status == "Available":
            assert row["independent_qc"]["admitted"] == declaration["sft_registration"]["training_rows"]
            assert row["independent_qc"]["reviewed"] == declaration["sft_registration"]["chat_rows"]
            expected_uri = all_sft_registrations()[declaration["name"]].receipt_uri
            assert row["independent_qc"]["evidence_url"] == filer_url(expected_uri)
            assert row["filtration"]["example_count"] == declaration["sft_registration"]["training_rows"]
            assert row["exclusion_claims"] == []
        elif status == "Pending":
            assert row["stage"] == declaration["stage"]
            assert row["filtration"]["state"] == "pending"
            assert row["filtration"]["example_count"] is None
            assert row["exclusion_claims"] == []
            assert row["independent_qc"] is None
        else:
            claims = row["exclusion_claims"]
            assert claims and claims[0]["reason"] and claims[0]["evidence"]["uri"]
            assert row["filtration"]["state"] == "excluded"


def test_an_excluded_sft_candidate_is_served_in_the_sources_payload(sft_load_engine: Engine) -> None:
    """An excluded candidate has no catalog row, so the load's declaration is its only served source."""
    with sft_load_engine.connect() as connection:
        rows = served_rows(connection)
    excluded = [row for row in rows.values() if row["type"] == "SFT" and row["status"] == "Excluded"]
    assert len(excluded) == len(excluded_sft_sources())
    assert all(row["exclusion_claims"] for row in excluded)


def test_the_sft_detail_record_carries_the_registration_and_the_catalog_identity(sft_load_engine: Engine) -> None:
    with sft_load_engine.connect() as connection:
        load = active_v2_load(connection)
        assert load is not None
        expected = declarations()
        admitted_id = next(source_id for source_id, (status, _) in expected.items() if status == "Available")
        excluded_id = next(source_id for source_id, (status, _) in expected.items() if status == "Excluded")
        admitted = v2_source_response(connection, load, admitted_id)
        excluded = v2_source_response(connection, load, excluded_id)
    assert admitted is not None and excluded is not None
    receipt = admitted["declaration"]["sft_registration"]
    assert receipt["mixing_stats"]["conversations"] == receipt["training_rows"]
    assert admitted["filtration"]["example_count"] == receipt["training_rows"]
    assert admitted["difficulty"]["models"]
    assert excluded["declaration"]["exclusion_claims"]
    assert excluded["filtration"]["example_count"] is None


def test_the_status_page_carries_every_sft_decision(sft_load_engine: Engine) -> None:
    with sft_load_engine.connect() as connection:
        load = active_v2_load(connection)
        assert load is not None
        rows = sft_status_rows(connection, load)
    expected = declarations()
    assert {row["id"] for row in rows} == set(expected)
    for row in rows:
        assert row["status"] == expected[row["id"]][0]
        assert row["intended_use"] == "train"


def test_the_served_counts_cover_the_sft_decisions(sft_load_engine: Engine) -> None:
    with sft_load_engine.connect() as connection:
        load = active_v2_load(connection)
        assert load is not None
        payload = overlay_v2_sources_payload(connection, load, {"sources": []})
    counts = {}
    for row in payload["sources"]:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    for status in ("Available", "Pending", "Excluded"):
        assert payload["counts"][status] == counts[status]
    assert payload["counts"]["Available"] == sum(status == "Available" for status, _ in declarations().values())
    assert payload["counts"]["Pending"] == sum(status == "Pending" for status, _ in declarations().values())


def test_a_receipt_must_cover_the_source_it_registers() -> None:
    registrations = all_sft_registrations()
    name = next(iter(registrations))
    other = next(source for source in registrations if source != name)
    payloads = {registration.receipt_uri: sft_receipt(source) for source, registration in registrations.items()}
    payloads[registrations[name].receipt_uri] = sft_receipt(other)
    with pytest.raises(ValueError):
        read_sft_receipts(registrations, lambda uri: payloads[uri].model_dump_json().encode())


def test_a_published_content_review_is_the_rows_independent_qc() -> None:
    name = next(iter(all_sft_registrations()))
    qc = sft_content_qc(population=900, issues=30)
    receipts = {source: sft_receipt(source) for source in all_sft_registrations()}
    receipts[name] = sft_receipt(name, training_rows=900, qc=qc)
    row = next(source for source in datakit_sft_inventory(receipts) if source.declaration.name == name)
    assert row.declaration.independent_qc.verdict == Verdict.SOME_ISSUES
    assert row.declaration.independent_qc.reviewed == 100
    assert row.declaration.status == "Available"


def test_a_review_that_cites_another_reviewer_is_refused() -> None:
    qc = sft_content_qc(population=900, issues=0).model_copy(update={"judge_spec_id": "9" * 64})
    with pytest.raises(ValueError):
        require_published_sft_qc(sft_receipt(next(iter(all_sft_registrations())), training_rows=900, qc=qc))


def inventory_rows() -> list:
    """Every Datakit SFT row one load publishes, from a receipt per registered source."""
    receipts = {name: sft_receipt(name) for name in all_sft_registrations()}
    return datakit_sft_inventory(receipts)


def test_a_declared_source_without_a_receipt_publishes_as_pending_intake() -> None:
    unregistered = next(
        name for name in all_sft_sources() if name not in all_sft_registrations() and name not in excluded_sft_sources()
    )
    row = next(source for source in inventory_rows() if source.declaration.name == unregistered)
    load = {"load_id": LOAD_ID, "created_at": datetime(2026, 12, 29, tzinfo=UTC)}

    assert row.declaration.status == SourceStatus.PENDING.value
    assert row.declaration.stage == PendingStage.INTAKE_QUEUED
    assert row.declaration.sft_registration is None
    assert row.declaration.sft_license_review.disposition is SftLicenseDisposition.UNASSESSED
    assert row.measured_task_count is None
    assert row.declaration.exclusion_claims == []

    declaration = row.declaration.model_dump(mode="json")
    served = sft_source_row(declaration, load)
    assert served["status"] == "Pending"
    assert served["stage"] == PendingStage.INTAKE_QUEUED.value
    assert served["filtration"]["state"] == "pending"
    assert sft_source_response(declaration, load, reason=row.reason)["declaration"]["stage"] == (
        PendingStage.INTAKE_QUEUED.value
    )


def test_the_inventory_covers_every_declared_sft_source() -> None:
    rows = inventory_rows()
    declared = {source.declaration.name for source in rows if source.declaration.name in all_sft_sources()}
    decisions = set(all_sft_sources()) | set(excluded_sft_sources())

    assert declared == set(all_sft_sources())
    assert {source.declaration.name for source in rows} == decisions
    assert len({source.id for source in rows}) == len(rows)


def test_a_plain_url_source_publishes_its_pinned_upstream_card() -> None:
    """A tarball source pins the upstream Hub card that carries its license as provenance."""
    name = "massive_function_calling"
    identity = sft_source_identity(name)
    assert identity.repository == "AmazonScience/massive"
    assert identity.revision == "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740"

    row = next(source for source in inventory_rows() if source.declaration.name == name)
    assert row.declaration.dataset_id == identity.repository
    assert row.declaration.dataset_revision == identity.revision
    assert row.declaration.url == pinned_dataset_url(identity.repository, identity.revision)


def test_a_first_party_export_waits_for_its_card_repair_as_pending() -> None:
    """A first-party export is repaired, never excluded, so it stays Pending until its card states its license."""
    first_party = {name: first_party_sft_repair(name) for name in all_sft_sources() if first_party_sft_repair(name)}
    assert first_party
    assert not set(first_party) & set(excluded_sft_sources())

    registrations = all_sft_registrations()
    rows = {source.declaration.name: source for source in inventory_rows()}
    for name, repair in first_party.items():
        declaration = rows[name].declaration
        assert declaration.exclusion_claims == []
        if name in registrations:
            assert declaration.status == SourceStatus.AVAILABLE.value
        else:
            assert declaration.status == SourceStatus.PENDING.value
            assert "openmdw-repair" in declaration.tags
            assert declaration.notes.endswith(repair)


def test_a_mixed_license_source_waits_for_its_attribution_repair_as_pending() -> None:
    """A mixed-license source is checked per item before exclusion, so it stays Pending until that check."""
    mixed = {name: per_item_license_repair(name) for name in all_sft_sources() if per_item_license_repair(name)}
    assert mixed
    assert not set(mixed) & set(excluded_sft_sources())

    rows = {source.declaration.name: source for source in inventory_rows()}
    for name, repair in mixed.items():
        declaration = rows[name].declaration
        assert declaration.status == SourceStatus.PENDING.value
        assert "per-item-license-repair" in declaration.tags
        assert declaration.notes.endswith(repair)


def test_every_license_exclusion_is_third_party_with_a_pinned_page() -> None:
    """A license exclusion is a third-party finding at its pin; no first-party export reaches that status."""
    declared = set(all_sft_sources())
    licensed = {name: excluded for name, excluded in excluded_sft_sources().items() if name in declared}
    assert licensed
    for name, excluded in licensed.items():
        assert first_party_sft_repair(name) is None
        assert per_item_license_repair(name) is None
        assert not excluded.hf_repo.startswith(("penfever/", "open-athena/", "marin-community/"))
        assert excluded.exclusion_reason == ExclusionReason.LICENSE_NOT_ESTABLISHED
        assert excluded.evidence_url.startswith("https://huggingface.co/datasets/")
