# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Automatic gap intake: typed gaps, the pure routing function, the work-item template."""

import json
from pathlib import Path

import pytest
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.census_binding import ActorCensusReceipt
from experiments.post_training.task_curation.ingest_stages.eligibility import eligible_improve
from experiments.post_training.task_curation.ingest_stages.improve_gaps import (
    PREFLIGHT_PRODUCER,
    ExcludeRoute,
    ExpectedSelection,
    ImprovementGap,
    ImprovementGapKind,
    ImproveRoute,
    MeasuredComponent,
    binding_reconciliation_config,
    receipt_binding_gap,
    route_gap,
    route_paths,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestConfig,
)

REVISION = "0" * 40
OTHER_REVISION = "1" * 40
SERVED_REPO = "open-athena/terminal-example-ruled-subset"
SOURCE_ID = "TaskTrove:DCAgent__selfinstruct-naive-sandboxes-2-verified-v3"
SHA = "a" * 64


def expected(revision: str = REVISION) -> ExpectedSelection:
    return ExpectedSelection(dataset_id=SERVED_REPO, dataset_revision=revision)


def census_receipt(revision: str = REVISION) -> ActorCensusReceipt:
    evidence = f"s3://bucket/census/{revision}.json"
    return ActorCensusReceipt.model_validate(
        {
            "source_id": SOURCE_ID,
            "input": {
                "dataset_id": SERVED_REPO,
                "dataset_revision": revision,
                "converter_version": "2026.11.29.fixture",
                "converter_revision": "d" * 40,
                "measured_tasks": 1215,
                "task_specs_sha256": SHA,
                "evidence_url": evidence,
            },
            "measurement": {
                "dataset_id": SERVED_REPO,
                "dataset_revision": revision,
                "daytona_snapshot_count": 2,
                "daytona_machine_slots": 1215,
                "daytona_execution_failures": 0,
                "daytona_count_basis": "fixture",
                "daytona_unsafe_reasons": [],
                "daytona_unsafe_details": {},
                "daytona_unsafe_counts": {},
            },
            "integrity_contracts": None,
        }
    )


def binding_gap(kind: ImprovementGapKind = ImprovementGapKind.RECEIPT_BINDING_STALE) -> ImprovementGap:
    return ImprovementGap(
        source_id=SOURCE_ID,
        intended_use=IntendedUse.TRAIN,
        expected_served=expected(),
        gap_kind=kind,
        evidence_identity=f"s3://bucket/census/{REVISION}.json",
        producer=PREFLIGHT_PRODUCER,
        receipt_binding={
            "declared_pin": expected().model_dump(mode="json"),
            "bound_pin": expected(OTHER_REVISION).model_dump(mode="json"),
            "receipt_digest": SHA,
            "receipt_evidence": f"s3://bucket/census/{OTHER_REVISION}.json",
            "declaration_sha256": SHA,
        },
    )


def component_gap(paths: tuple[str, ...], kind: ImprovementGapKind = ImprovementGapKind.AUDIT_FINDING) -> ImprovementGap:
    return ImprovementGap(
        source_id=SOURCE_ID,
        intended_use=IntendedUse.TRAIN,
        expected_served=expected(),
        gap_kind=kind,
        evidence_identity=f"atlas://audits/{SOURCE_ID}/finding.json",
        producer="declaration-audit",
        measured_component=MeasuredComponent(field_paths=paths),
    )


def bare_component_gap(kind: ImprovementGapKind = ImprovementGapKind.AUDIT_FINDING) -> ImprovementGap:
    """An audit/drift gap without its measured component: refused at construction."""
    return ImprovementGap(
        source_id=SOURCE_ID,
        intended_use=IntendedUse.TRAIN,
        expected_served=expected(),
        gap_kind=kind,
        evidence_identity=f"atlas://audits/{SOURCE_ID}/finding.json",
        producer="declaration-audit",
    )


def test_intake_identity_is_idempotent_across_scans() -> None:
    """Re-detecting the same gap adds no new item: the intake identity is stable."""
    first = binding_gap()
    again = binding_gap()
    assert first.intake_identity() == again.intake_identity()
    # A different pinned evidence identity is a new intake.
    other_evidence = first.model_copy(update={"evidence_identity": "s3://bucket/census/other.json"})
    assert other_evidence.intake_identity() != first.intake_identity()
    # A different expected served selection is a new intake — and a gap without its
    # kind's typed payload is refused at construction.
    with pytest.raises(ValueError, match="carries the mismatched binding"):
        ImprovementGap(
            source_id=SOURCE_ID,
            intended_use=IntendedUse.TRAIN,
            expected_served=expected(OTHER_REVISION),
            gap_kind=ImprovementGapKind.RECEIPT_BINDING_STALE,
            evidence_identity=first.evidence_identity,
            producer=PREFLIGHT_PRODUCER,
        )


def test_gap_kinds_carry_their_typed_payload() -> None:
    with pytest.raises(ValueError, match="carries the mismatched binding"):
        ImprovementGap(
            source_id=SOURCE_ID,
            intended_use=IntendedUse.TRAIN,
            expected_served=expected(),
            gap_kind=ImprovementGapKind.RECEIPT_PIN_MISMATCH,
            evidence_identity="s3://bucket/census/receipt.json",
            producer="census-binding-audit",
        )
    with pytest.raises(ValueError, match="carries the measured component"):
        bare_component_gap()
    with pytest.raises(ValueError, match="does not carry a receipt binding"):
        ImprovementGap(
            source_id=SOURCE_ID,
            intended_use=IntendedUse.TRAIN,
            expected_served=expected(),
            gap_kind=ImprovementGapKind.AUDIT_FINDING,
            evidence_identity="atlas://audits/finding.json",
            producer="declaration-audit",
            measured_component=MeasuredComponent(field_paths=("grader.kind",)),
            receipt_binding=binding_gap().receipt_binding,
        )


def test_receipt_kinds_route_to_binding_reconciliation() -> None:
    for kind in (ImprovementGapKind.RECEIPT_BINDING_STALE, ImprovementGapKind.RECEIPT_PIN_MISMATCH):
        route = route_gap(binding_gap(kind))
        assert isinstance(route, ImproveRoute)
        assert route.change is ImprovementChange.BINDING_RECONCILIATION


def test_component_kinds_route_by_the_measured_surface() -> None:
    environment = component_gap(("environment_requirements.docker_image", "labels.heredoc_repair_version"))
    assert route_gap(environment) == ImproveRoute(change=ImprovementChange.ENVIRONMENT_REBUILD)
    grader = component_gap(("grader.protocol", "grader.environment.docker_image"))
    assert route_gap(grader) == ImproveRoute(change=ImprovementChange.GRADER_REPAIR)
    content = component_gap(("context.messages", "instruction"))
    assert route_gap(content) == ImproveRoute(change=ImprovementChange.ROW_CONTENT_REPAIR)


def test_ruling_backed_row_sets_route_to_ruled_row_exclusion() -> None:
    gap = ImprovementGap(
        source_id=SOURCE_ID,
        intended_use=IntendedUse.TRAIN,
        expected_served=expected(),
        gap_kind=ImprovementGapKind.MEASURED_COMPONENT_CHANGE,
        evidence_identity="atlas://drift/component.json",
        producer="atlas-drift",
        measured_component=MeasuredComponent(field_paths=(), ruled_row_set=True),
    )
    assert route_gap(gap) == ImproveRoute(change=ImprovementChange.RULED_ROW_EXCLUSION)
    # A component that also names changed field paths routes by its field surface: the
    # ruled drop rides the compound execution's ruled-row-exclusion class.
    compound = ImprovementGap(
        source_id=SOURCE_ID,
        intended_use=IntendedUse.TRAIN,
        expected_served=expected(),
        gap_kind=ImprovementGapKind.MEASURED_COMPONENT_CHANGE,
        evidence_identity="atlas://drift/component.json",
        producer="atlas-drift",
        measured_component=MeasuredComponent(field_paths=("labels.note",), ruled_row_set=True),
    )
    assert route_gap(compound) == ImproveRoute(change=ImprovementChange.ENVIRONMENT_REBUILD)


def test_unroutable_changes_end_excluded_with_a_typed_reason() -> None:
    """No third path: the only non-class route is an Excluded landing with its Reason."""
    mixed = component_gap(("environment_requirements.docker_image", "context.messages"))
    route = route_gap(mixed)
    assert isinstance(route, ExcludeRoute)
    assert "exclude the source with a typed Reason and run atlas-repair" in route.reason
    drift = component_gap(("environment_requirements.docker_build",), kind=ImprovementGapKind.MEASURED_COMPONENT_CHANGE)
    assert route_gap(drift) == ImproveRoute(change=ImprovementChange.ENVIRONMENT_REBUILD)


def test_route_paths_never_invent_a_class() -> None:
    assert route_paths(()) is None
    assert route_paths(("resources.oracle",)) is ImprovementChange.ENVIRONMENT_REBUILD
    assert route_paths(("labels",)) is ImprovementChange.ENVIRONMENT_REBUILD
    assert route_paths(("grader",)) is ImprovementChange.GRADER_REPAIR
    assert route_paths(("environment_requirements.docker_build", "grader.kind")) is None


def test_a_re_pinned_package_lock_routs_with_its_environment() -> None:
    """A grader package lock that moves with its image digest is environment surface
    (the curriculum-easy 2026-12-04 ruling): it routes to environment-rebuild beside the
    docker fields, while a purely grader-side change still wins grader-repair."""
    assert route_paths(("grader.environment.packages_lock",)) is ImprovementChange.GRADER_REPAIR
    assert (
        route_paths(("environment_requirements.docker_image", "grader.environment.packages_lock"))
        is ImprovementChange.ENVIRONMENT_REBUILD
    )


def test_binding_gap_config_template_restates_the_served_pin(tmp_path: Path) -> None:
    gap = binding_gap()
    config = binding_reconciliation_config(
        gap,
        converter_module="experiments.post_training.task_curation.datasets.rst",
        cluster="cw-us-east-08a",
        upstream_path=".",
    )
    assert isinstance(config, IngestConfig)
    assert config.upstream.repository == SERVED_REPO
    assert config.upstream.revision == REVISION
    assert config.improvement is not None
    assert config.improvement.changes == (ImprovementChange.BINDING_RECONCILIATION,)
    assert config.improvement.evidence == gap.evidence_identity
    assert config.mode.value == "improve"


def test_config_template_refuses_non_binding_routes() -> None:
    gap = component_gap(("environment_requirements.docker_image",))
    with pytest.raises(ValueError, match="only a receipt-binding gap"):
        binding_reconciliation_config(
            gap,
            converter_module="experiments.post_training.task_curation.datasets.rst",
            cluster="cw-us-east-08a",
            upstream_path=".",
        )


def test_producer_opens_the_gap_on_a_stale_binding() -> None:
    declaration = {
        "dataset_id": SERVED_REPO,
        "dataset_revision": REVISION,
        "actor_census_input": {
            "dataset_id": SERVED_REPO,
            "dataset_revision": REVISION,
            "evidence_url": f"s3://bucket/census/{REVISION}.json",
        },
    }
    gap = receipt_binding_gap(
        source_id=SOURCE_ID,
        intended_use=IntendedUse.TRAIN,
        declaration=declaration,
        receipt=census_receipt(OTHER_REVISION),
        producer=PREFLIGHT_PRODUCER,
        declaration_sha256=SHA,
    )
    assert gap is not None
    assert gap.gap_kind is ImprovementGapKind.RECEIPT_BINDING_STALE
    assert gap.receipt_binding is not None
    assert gap.receipt_binding.bound_pin.dataset_revision == OTHER_REVISION
    assert gap.receipt_binding.declared_pin.dataset_revision == REVISION
    assert gap.expected_served.dataset_revision == REVISION
    assert gap.receipt_binding.receipt_digest == canonical_sha256(census_receipt(OTHER_REVISION).model_dump(mode="json"))
    assert gap.producer == PREFLIGHT_PRODUCER


def test_producer_stays_silent_on_a_reconciled_binding() -> None:
    """A no-op determination never becomes a work item."""
    declaration = {"dataset_id": SERVED_REPO, "dataset_revision": REVISION}
    assert (
        receipt_binding_gap(
            source_id=SOURCE_ID,
            intended_use=IntendedUse.TRAIN,
            declaration=declaration,
            receipt=census_receipt(REVISION),
            producer=PREFLIGHT_PRODUCER,
            declaration_sha256=SHA,
        )
        is None
    )
    assert (
        receipt_binding_gap(
            source_id=SOURCE_ID,
            intended_use=IntendedUse.TRAIN,
            declaration=declaration,
            receipt=None,
            producer=PREFLIGHT_PRODUCER,
            declaration_sha256=SHA,
        )
        is None
    )
    # A declaration that selects no census binding has nothing to reconcile.
    assert (
        receipt_binding_gap(
            source_id=SOURCE_ID,
            intended_use=IntendedUse.TRAIN,
            declaration=declaration,
            receipt=census_receipt(OTHER_REVISION),
            producer=PREFLIGHT_PRODUCER,
            declaration_sha256=SHA,
        )
        is None
    )


def served_improve_policy(changes: tuple[str, ...], upstream_revision: str = REVISION) -> IngestConfig:
    evidence = (
        f"atlas://gaps/{SOURCE_ID}/receipt-binding-stale.json"
        if "binding-reconciliation" in changes
        else f"hf://datasets/{SERVED_REPO}@{upstream_revision}/record.json"
    )
    payload = {
        "source_id": SOURCE_ID,
        "upstream": {"repository": SERVED_REPO, "revision": upstream_revision, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-08a",
        "mode": "improve",
        "improvement": {
            "changes": list(changes),
            "evidence": evidence,
            **({"build_context_root": "s3://bucket/contexts/"} if "environment-rebuild" in changes else {}),
        },
    }
    return IngestConfig.model_validate(payload)


def declaration() -> dict:
    return {
        "id": SOURCE_ID,
        "status": "Available",
        "dataset_id": SERVED_REPO,
        "dataset_revision": REVISION,
        "task_count": 1215,
        "actor_census_input": {
            "dataset_id": SERVED_REPO,
            "dataset_revision": REVISION,
            "converter_version": "2026.11.29.fixture",
            "converter_revision": "d" * 40,
            "measured_tasks": 1215,
            "task_specs_sha256": SHA,
            "evidence_url": f"s3://bucket/census/{REVISION}.json",
        },
    }


def test_served_receipt_mismatch_refuses_a_version_creating_execution() -> None:
    policy = served_improve_policy(("environment-rebuild",))
    with pytest.raises(ValueError, match=r"SERVED_RECEIPT_MISMATCH.*binding-reconciliation work item"):
        eligible_improve(policy, {SOURCE_ID: declaration()}, served_receipt=expected(OTHER_REVISION))


def test_served_receipt_mismatch_never_refuses_the_remedy() -> None:
    """The reconciliation class is the entry the mismatch opens, not a dead end."""
    policy = served_improve_policy(("binding-reconciliation",))
    starting = eligible_improve(policy, {SOURCE_ID: declaration()}, served_receipt=expected(OTHER_REVISION))
    assert starting.dataset_revision == REVISION


def test_served_receipt_mismatch_never_fires_without_a_measured_mismatch() -> None:
    """The refusal only fires when the producer measured the mismatch; otherwise the gate passes."""
    policy = served_improve_policy(("environment-rebuild",))
    starting = eligible_improve(policy, {SOURCE_ID: declaration()}, served_receipt=None)
    assert starting.dataset_revision == REVISION


def test_gap_record_seals_as_json(tmp_path: Path) -> None:
    gap = binding_gap()
    path = tmp_path / "improvement-gap.json"
    path.write_text(json.dumps(gap.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    restored = ImprovementGap.model_validate_json(path.read_text())
    assert restored.intake_identity() == gap.intake_identity()
