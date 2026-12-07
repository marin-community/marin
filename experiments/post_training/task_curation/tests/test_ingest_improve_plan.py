# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve plan: re-entry stages, allowed fields, and the guarded handler set."""

import pytest

from experiments.post_training.task_curation.ingest_stages.carry_forward import carry_forward_stage
from experiments.post_training.task_curation.ingest_stages.improve_plan import (
    ALLOWED_FIELD_PREFIXES,
    ImprovementPlan,
    improve_plan,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestConfig,
    IngestStage,
)
from experiments.post_training.task_curation.ingest_stages.worker import execution_handlers

REVISION = "0" * 40
SHA = "0" * 64


def config(changes: tuple[str, ...], mode: str = "improve", carry: dict | None = None, **overrides) -> dict:
    payload = {
        "source_id": "RST:laion/rts-1k-rootless-apptainer",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-08a",
        "mode": mode,
    }
    if mode == "improve":
        payload["improvement"] = {"changes": list(changes), "evidence": f"hf://datasets/a/b@{REVISION}/record.json"}
        if "environment-rebuild" in changes:
            payload["improvement"]["build_context_root"] = "s3://bucket/contexts/"
    if carry is not None:
        payload["carry_forward"] = {"receipts": carry}
    payload.update(overrides)
    return payload


def test_plan_reenters_at_stage_upstream_for_version_creating_classes() -> None:
    """A version-creating class re-stages the candidate bytes: its upstream differs from
    the served pin once a row changes, so the parent's staged-bytes artifact cannot be
    provided unchanged (coordinator ruling 2026-11-30)."""
    policy = IngestConfig.model_validate(config(("environment-rebuild", "ruled-row-exclusion")))
    plan = improve_plan(policy)
    assert plan.changes == (ImprovementChange.ENVIRONMENT_REBUILD, ImprovementChange.RULED_ROW_EXCLUSION)
    assert plan.reentry_stage is IngestStage.STAGE_UPSTREAM
    for change in (ImprovementChange.GRADER_REPAIR, ImprovementChange.ROW_CONTENT_REPAIR):
        single = improve_plan(IngestConfig.model_validate(config((change.value,))))
        assert single.reentry_stage is IngestStage.STAGE_UPSTREAM
    assert (
        plan.allowed_fields[ImprovementChange.ENVIRONMENT_REBUILD]
        == ALLOWED_FIELD_PREFIXES[ImprovementChange.ENVIRONMENT_REBUILD]
    )
    assert plan.allowed_fields[ImprovementChange.RULED_ROW_EXCLUSION] == ()


def test_plan_reenters_at_census_for_exclusion_and_reconciliation() -> None:
    exclusion = improve_plan(IngestConfig.model_validate(config(("ruled-row-exclusion",))))
    assert exclusion.reentry_stage is IngestStage.CENSUS
    reconciliation = improve_plan(IngestConfig.model_validate(config(("binding-reconciliation",))))
    assert reconciliation.reentry_stage is IngestStage.CENSUS
    assert reconciliation.allowed_fields[ImprovementChange.BINDING_RECONCILIATION] == ()


def test_plan_refuses_non_improve_policy() -> None:
    repair_policy = IngestConfig.model_validate(config(("ruled-row-exclusion",), mode="repair"))
    with pytest.raises(ValueError, match="requires an improve policy"):
        improve_plan(repair_policy)


def test_re_measures_boundaries() -> None:
    plan = improve_plan(IngestConfig.model_validate(config(("environment-rebuild",))))
    assert not plan.re_measures(IngestStage.CLAIM)
    assert not plan.re_measures(IngestStage.LICENSE)
    assert plan.re_measures(IngestStage.STAGE_UPSTREAM)
    assert plan.re_measures(IngestStage.CONVERT)
    assert plan.re_measures(IngestStage.SAMPLE_QC)
    census_plan = improve_plan(IngestConfig.model_validate(config(("binding-reconciliation",))))
    assert not census_plan.re_measures(IngestStage.CONVERT)
    assert census_plan.re_measures(IngestStage.CENSUS)
    # The compound re-enters at the earliest class's re-entry point.
    compound = improve_plan(IngestConfig.model_validate(config(("ruled-row-exclusion", "environment-rebuild"))))
    assert compound.reentry_stage is IngestStage.STAGE_UPSTREAM


def test_execution_handlers_refuse_pre_reentry_and_declare() -> None:
    """A census-re-entry class refuses its uncovered pre-re-entry stages; the license gate
    always re-measures from the registered receipt."""
    policy = IngestConfig.model_validate(config(("ruled-row-exclusion",)))
    plan = improve_plan(policy)
    generic = {stage: lambda job: {"out": None} for stage in IngestStage}
    handlers = execution_handlers(policy, plan, generic)
    assert handlers[IngestStage.LICENSE] is generic[IngestStage.LICENSE]
    with pytest.raises(ValueError, match="carries stage-upstream forward"):
        handlers[IngestStage.STAGE_UPSTREAM](None)
    # DECLARE runs the generic qualification publication plus the conservation record.
    assert handlers[IngestStage.DECLARE] is generic[IngestStage.DECLARE]
    # The claim stage behaves generically for improve (the synthetic work claim).
    assert handlers[IngestStage.CLAIM] is generic[IngestStage.CLAIM]
    # Re-measured stages pass through to the generic handlers.
    assert handlers[IngestStage.CONVERT] is generic[IngestStage.CONVERT]
    assert handlers[IngestStage.CENSUS] is generic[IngestStage.CENSUS]
    assert isinstance(plan, ImprovementPlan)


def test_execution_handlers_guard_census_reentry_classes() -> None:
    policy = IngestConfig.model_validate(config(("binding-reconciliation",)))
    plan = improve_plan(policy)
    generic = {stage: lambda job: {"out": None} for stage in IngestStage}
    handlers = execution_handlers(policy, plan, generic)
    # CONVERT is never guarded for improve: it computes the conservation diff.
    assert handlers[IngestStage.CONVERT] is generic[IngestStage.CONVERT]
    with pytest.raises(ValueError, match="carries dedup forward"):
        handlers[IngestStage.DEDUP](None)
    assert handlers[IngestStage.CENSUS] is generic[IngestStage.CENSUS]
    # DECLARE runs the generic qualification publication plus the conservation record.
    assert handlers[IngestStage.DECLARE] is generic[IngestStage.DECLARE]


def test_execution_handlers_select_the_carry_verifier_in_every_mode() -> None:
    """A covered stage runs the shared carry-forward verifier for ingest, repair and
    improve alike; uncovered stages keep each workflow's own behavior."""
    generic = {stage: lambda job: {"out": None} for stage in IngestStage}
    carry = {"license": [{"uri": "s3://bucket/receipt.json", "sha256": SHA}]}

    for mode in ("ingest", "repair"):
        plain = IngestConfig.model_validate(config(("ruled-row-exclusion",), mode=mode))
        handlers = execution_handlers(plain, None, generic)
        assert handlers[IngestStage.LICENSE] is generic[IngestStage.LICENSE]
        covered = IngestConfig.model_validate(config(("ruled-row-exclusion",), mode=mode, carry=carry))
        handlers = execution_handlers(covered, None, generic)
        assert handlers[IngestStage.LICENSE] is carry_forward_stage
        assert handlers[IngestStage.CENSUS] is generic[IngestStage.CENSUS]
    policy = IngestConfig.model_validate(config(("environment-rebuild",)))
    handlers = execution_handlers(policy, improve_plan(policy), generic)
    # The improve license gate always re-measures from the registered receipt: carrying a
    # license stage receipt is a config error (validated), and the guard never refuses it.
    assert handlers[IngestStage.LICENSE] is generic[IngestStage.LICENSE]
    assert handlers[IngestStage.STAGE_UPSTREAM] is generic[IngestStage.STAGE_UPSTREAM]


def test_improve_license_carry_refuses() -> None:
    """The license gate re-measures from the registered receipt: a carried license stage
    receipt cannot bind the acquisition's current-inputs assessment (the RST prepare's
    measured failure)."""
    carry = {"license": [{"uri": "s3://bucket/receipt.json", "sha256": SHA}]}
    with pytest.raises(ValueError, match="the improve license gate re-measures"):
        IngestConfig.model_validate(config(("environment-rebuild",), carry=carry))


def test_improve_license_never_carries_and_never_refuses(monkeypatch) -> None:
    """The improve guard sends LICENSE to the generic handler: the registered receipt
    carries the determination through the license context."""
    policy = IngestConfig.model_validate(config(("environment-rebuild",)))
    plan = improve_plan(policy)
    generic = {stage: lambda job: {"out": None} for stage in IngestStage}
    generic[IngestStage.LICENSE] = lambda job: {"assessment": None}
    handlers = execution_handlers(policy, plan, generic)
    assert handlers[IngestStage.LICENSE] is generic[IngestStage.LICENSE]
