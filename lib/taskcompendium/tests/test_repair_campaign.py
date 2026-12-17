# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from taskcompendium.identity import canonical_sha256
from taskcompendium.models import Source
from taskcompendium.pipeline.repair_campaign import (
    BoundRepair,
    DetectedRepair,
    RepairCampaign,
    RepairChain,
    RepairIdentity,
    RepairStage,
    RepairStepResult,
    run_repair_source,
)
from taskcompendium.pipeline.repair_records import RepairFinding, RepairReceipt, RepairStatus

SOURCE = Source(dataset="fixture", revision="1", row="0", importer_revision="1")
PIN = "1" * 64


def identify(row):
    return RepairIdentity(SOURCE, canonical_sha256(row))


def stage(name, before, after, *, reject=False, stale=False, output_sha256=None):
    async def detect(row):
        if row != before:
            return None
        finding = RepairFinding(
            repair_id=name,
            repair_version="1",
            defect=name,
            source=SOURCE,
            input_sha256="0" * 64 if stale else identify(row).sha256,
        )

        async def verify():
            if reject:
                return RepairStepResult(RepairReceipt(finding=finding, status=RepairStatus.CONTROLS_FAILED, reason="no"))
            return RepairStepResult(
                RepairReceipt(
                    finding=finding,
                    status=RepairStatus.VERIFIED,
                    reason="yes",
                    output_sha256=output_sha256 or identify(after).sha256,
                ),
                after,
            )

        return DetectedRepair(finding, verify)

    return RepairStage("fixture", "1", detect)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["detect", "repair"])
async def test_source_plan_selects_an_order_and_only_chains_verified_outputs(mode):
    config = RepairCampaign.model_validate(
        {
            "sources": {
                "fixture-release": {
                    "input_sha256": PIN,
                    "row_kind": "fixture",
                    "repairs": ["first", "hold", "second"],
                    "mode": mode,
                },
                "other-release": {"input_sha256": "2" * 64, "row_kind": "fixture", "repairs": ["unselected"]},
            }
        }
    )
    original, first, second = {"value": 0}, {"value": 1}, {"value": 2}
    stages = {
        "first": stage("first", original, first),
        "hold": stage("hold", first, {"value": 99}, reject=True),
        "second": stage("second", first, second),
    }
    (result,) = [
        item
        async for item in run_repair_source(
            config.sources["fixture-release"], input_sha256=PIN, rows=[original], identify=identify, stages=stages
        )
    ]
    if mode == "detect":
        assert result.row == original
        assert [item.repair_id for item in result.findings] == ["first"]
        assert not result.receipts
    else:
        assert result.row == second
        assert [item.finding.repair_id for item in result.receipts] == ["first", "hold", "second"]
        first_receipt, hold, second_receipt = result.receipts
        assert hold.status == RepairStatus.CONTROLS_FAILED
        assert second_receipt.finding.input_sha256 == first_receipt.output_sha256


@pytest.mark.asyncio
async def test_nested_chain_works_where_a_single_repair_does():
    before, middle, after = ({"value": index} for index in range(3))
    first = BoundRepair("first", stage("first", before, middle), identify)
    second = BoundRepair("second", stage("second", middle, after), identify)
    nested = RepairChain("fixture", repairs=(RepairChain("fixture", repairs=(first,)), second))
    result = await nested(before, mode="repair")
    assert result.row == after
    assert [receipt.finding.repair_id for receipt in result.receipts] == ["first", "second"]
    assert result.findings[1].input_sha256 == result.receipts[0].output_sha256
    with pytest.raises(ValueError, match="support row kind"):
        RepairChain("incompatible", repairs=(nested,))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("digest", "kind", "expected"),
    [
        ("2" * 64, "fixture", "configured input digest"),
        (PIN, "other", "does not support row kind"),
        (PIN, "fixture", "does not match its input"),
    ],
)
async def test_rejects_wrong_artifact_kind_or_finding(digest, kind, expected):
    config = RepairCampaign.model_validate(
        {"sources": {"fixture-release": {"input_sha256": PIN, "row_kind": kind, "repairs": ["first"]}}}
    )
    original = {"value": 0}
    with pytest.raises(ValueError, match=expected):
        await anext(
            run_repair_source(
                config.sources["fixture-release"],
                input_sha256=digest,
                rows=[original],
                identify=identify,
                stages={"first": stage("first", original, {"value": 1}, stale=True)},
            )
        )


@pytest.mark.asyncio
async def test_rejects_a_verified_receipt_for_a_different_replacement():
    plan = RepairCampaign.model_validate(
        {"sources": {"fixture": {"input_sha256": PIN, "row_kind": "fixture", "repairs": ["first"], "mode": "repair"}}}
    ).sources["fixture"]
    original = {"value": 0}
    with pytest.raises(ValueError, match="wrong replacement"):
        await anext(
            run_repair_source(
                plan,
                input_sha256=PIN,
                rows=[original],
                identify=identify,
                stages={"first": stage("first", original, {"value": 1}, output_sha256="0" * 64)},
            )
        )
