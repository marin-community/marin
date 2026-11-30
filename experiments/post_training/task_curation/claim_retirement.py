# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The typed, receipted retirement of a superseded manual exclusion claim.

``atlas-repair`` landing a REPAIR admission retires the source's manual
exclusion claim in the same landing: the checked-in claims document loses the
row, and a content-addressed decision records what was retired and which
admission superseded it. Hand edits to the registry are forbidden — this
transition is the workflow. The retirement fails closed when the admission
names another source (foreign), is not a repair, or the row does not parse
(mismatched); a source with no manual claim row is a no-op (its exclusion is
admission-derived and the new admission supersedes those receipts directly).
"""

import hashlib
import json
from pathlib import Path
from typing import Literal

from finestore.rl.status_taxonomy import ExclusionReason
from pydantic import BaseModel, Field

from experiments.post_training.task_curation.exclusion_registry import (
    CLAIMS_DOCUMENT_RELPATH,
    parse_claim_row,
    receipt_anchor,
    refresh_claims_document,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.registry import RegistryReference

RECORD_DIRECTORY = Path("experiments/post_training/task_curation/datasets/claim_retirements")


class RetiredClaim(BaseModel):
    reason: ExclusionReason
    evidence_sha256: str | None = None


class ClaimRetirement(BaseModel):
    kind: Literal["atlas-repair-claim-retirement-v1"] = "atlas-repair-claim-retirement-v1"
    source_id: str
    receipt_anchor: str = Field(pattern=r"^[0-9a-f]{32}$")
    """The first 32 hex of the admission pointer's digest: the receipt that
    authorizes a workflow-automated retirement."""
    repair_admission: RegistryReference
    retired: tuple[RetiredClaim, ...]

    def encoded(self) -> bytes:
        return (json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode()

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.encoded()).hexdigest()


def retire_claim(
    checkout: Path, source_id: str, policy: IngestConfig, admission_reference: RegistryReference
) -> ClaimRetirement | None:
    """Retire the source's manual exclusion claims beside a REPAIR admission.

    Returns ``None`` when the source carries no manual claim row (nothing to
    retire); fails closed on a foreign admission, a non-repair mode, or a
    malformed row.
    """
    if policy.source_id != source_id:
        raise ValueError(f"Claim retirement names a foreign admission: {policy.source_id} != {source_id}")
    if policy.mode is not IngestMode.REPAIR:
        raise ValueError(f"Claim retirement requires a repair admission, not {policy.mode}")
    document_path = checkout / CLAIMS_DOCUMENT_RELPATH
    if not document_path.exists():
        # A sealed revision predating the claims document carries no claims to
        # retire: the landing flow runs current code against the sealed tree, and
        # the multiturnchat landing hit exactly this on its df26ef1af7 tree.
        return None
    document = json.loads(document_path.read_text())
    rows = document["claims"]
    if source_id not in rows:
        return None
    parsed = parse_claim_row(source_id, rows[source_id])
    del rows[source_id]
    document_path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    refresh_claims_document()
    record = ClaimRetirement(
        source_id=source_id,
        receipt_anchor=receipt_anchor(admission_reference),
        repair_admission=admission_reference,
        retired=tuple(
            RetiredClaim(
                reason=claim.reason,
                evidence_sha256=claim.evidence.sha256 if claim.evidence else None,
            )
            for claim in parsed
        ),
    )
    record_path = checkout / RECORD_DIRECTORY / (record.digest + ".json")
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_bytes(record.encoded())
    return record
