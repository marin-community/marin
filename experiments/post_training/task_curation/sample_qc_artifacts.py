# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen sample panels and their informational content-review artifacts.

The panel and inventory records live with the pipeline's freeze
(``taskcompendium.pipeline.sample_panel``); this module re-exports them for
the QC lane and holds the review artifact and the pinned reviewer identities.
"""

from typing import Literal

from finestore.rl.curation import SourceQualityResult
from marin.execution.artifact import Artifact
from taskcompendium.pipeline.sample_panel import SampleInventory as SampleInventory
from taskcompendium.pipeline.sample_panel import SamplePanel as SamplePanel

PINNED_REVIEWER_V3_SHA256 = "cad081d2e6c013e083ee1737ea42d65a175117ebaae9b56dfacbc8fb1cd2489a"
PINNED_REVIEWER_V4_SHA256 = "9c0d83d65755be99ec382ac5c061c05db36ade8a2a800d3d48ddd82f7a88f3dc"
# The pinned reviewer identities each payload revision may produce. Payload
# revision 6 admits both the V3 and the V4 profile; V4 receipts keep the V4
# identity verbatim and V3 receipts stay untouched.
SAMPLE_REVIEWER_SHA256_BY_PAYLOAD_REVISION = {
    "4": frozenset({"a3e17ee0607a1bf59bdbb8e0b9bffda2e8788390aaf41c7ab73c20b68325c9ea"}),
    "5": frozenset({"0a00cdd8682fe13ae169d724cb630c73ebab9be1dab3b4d6d971eca04fa0e308"}),
    "6": frozenset({PINNED_REVIEWER_V3_SHA256, PINNED_REVIEWER_V4_SHA256}),
}
SAMPLE_REVIEWER_SHAS = {
    "v3": PINNED_REVIEWER_V3_SHA256,
    "v4": PINNED_REVIEWER_V4_SHA256,
}
"""The pinned reviewer identity per SAMPLE profile version."""


class SampleQCReview(Artifact):
    panel: SamplePanel
    reviewer: dict
    rubric: dict
    scope: Literal["sample_content"] = "sample_content"
    qualification_status: Literal["pending"] = "pending"
    panel_coverage_complete: bool
    attempted_count: int
    result: SourceQualityResult
    records_path: str
    records_sha256: str
    batch_receipts: list[str]
