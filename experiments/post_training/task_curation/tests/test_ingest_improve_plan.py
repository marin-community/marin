# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve plan: re-entry stages, allowed fields, and the guarded handler set."""

import pytest

from experiments.post_training.task_curation.ingest_stages.improve_plan import (
    ALLOWED_FIELD_PREFIXES,
    ImprovementPlan,
    improve_plan,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestConfig,
)
from experiments.post_training.task_curation.ingest_stages.receipts import IngestStage
from experiments.post_training.task_curation.ingest_stages.worker import improve_handlers

REVISION = "0" * 40


def config(changes: tuple[str, ...], mode: str = "improve", **overrides) -> dict:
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
    payload.update(overrides)
    return payload


def test_plan_reenters_at_convert_for_environment_rebuild() -> None:
    policy = IngestConfig.model_validate(config(("environment-rebuild", "ruled-row-exclusion")))
    plan = improve_plan(policy)
    assert plan.changes == (ImprovementChange.ENVIRONMENT_REBUILD, ImprovementChange.RULED_ROW_EXCLUSION)
    assert plan.reentry_stage is IngestStage.CONVERT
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
    assert not plan.re_measures(IngestStage.STAGE_UPSTREAM)
    assert plan.re_measures(IngestStage.CONVERT)
    assert plan.re_measures(IngestStage.SAMPLE_QC)
    census_plan = improve_plan(IngestConfig.model_validate(config(("binding-reconciliation",))))
    assert not census_plan.re_measures(IngestStage.CONVERT)
    assert census_plan.re_measures(IngestStage.CENSUS)


def test_improve_handlers_refuse_pre_reentry_and_declare() -> None:
    plan = improve_plan(IngestConfig.model_validate(config(("environment-rebuild",))))
    generic = {stage: lambda job: {"out": None} for stage in IngestStage}
    handlers = improve_handlers(plan, generic)
    with pytest.raises(ValueError, match="carries license forward"):
        handlers[IngestStage.LICENSE](None)
    with pytest.raises(ValueError, match="carries stage-upstream forward"):
        handlers[IngestStage.STAGE_UPSTREAM](None)
    with pytest.raises(ValueError, match="conservation declare body"):
        handlers[IngestStage.DECLARE](None)
    # The claim stage behaves generically for improve (the synthetic work claim).
    assert handlers[IngestStage.CLAIM] is generic[IngestStage.CLAIM]
    # Re-measured stages pass through to the generic handlers.
    assert handlers[IngestStage.CONVERT] is generic[IngestStage.CONVERT]
    assert handlers[IngestStage.BACKEND_ORACLE] is generic[IngestStage.BACKEND_ORACLE]
    assert isinstance(plan, ImprovementPlan)


def test_improve_handlers_guard_census_reentry_classes() -> None:
    plan = improve_plan(IngestConfig.model_validate(config(("binding-reconciliation",))))
    generic = {stage: lambda job: {"out": None} for stage in IngestStage}
    handlers = improve_handlers(plan, generic)
    with pytest.raises(ValueError, match="carries convert forward"):
        handlers[IngestStage.CONVERT](None)
    assert handlers[IngestStage.CENSUS] is generic[IngestStage.CENSUS]
    with pytest.raises(ValueError, match="conservation declare body"):
        handlers[IngestStage.DECLARE](None)
