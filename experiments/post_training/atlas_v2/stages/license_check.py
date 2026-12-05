# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 1: license_check backed directly by canonical finestore.rl.licenses policy."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
)
from finestore.rl.licenses import (
    LicenseVerdict as CanonicalLicenseVerdict,
)
from finestore.rl.licenses import (
    license_verdict as canonical_license_verdict,
)

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    RegistryRow,
    RLSource,
    RunVerb,
    SourceStatus,
    StageName,
    StageReceipt,
    UpstreamPin,
    sha256_json,
)

LICENSE_LEASE_TTL = 120


class LicenseDisposition(StrEnum):
    PERMIT = "permit"
    BAN = "ban"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class LicenseEvidence:
    spdx_ids: tuple[str, ...]
    evidence_uri: str
    raw_metadata: dict[str, str] = field(default_factory=dict)
    upstream_origin: "LicenseEvidence | None" = None

    @property
    def sha256(self) -> str:
        return sha256_json(
            {
                "spdx_ids": list(self.spdx_ids),
                "evidence_uri": self.evidence_uri,
                "raw_metadata": self.raw_metadata,
                "upstream_origin": self.upstream_origin.sha256 if self.upstream_origin else None,
            }
        )


@dataclass(frozen=True)
class LicensePolicyResult:
    disposition: LicenseDisposition
    spdx_ids: list[str]
    reason: str
    policy_version: str = LICENSE_RESOLVER_VERSION


class LicenseFetcher(Protocol):
    """Fetches immutable license metadata at an exact upstream pin."""

    def fetch(self, upstream: UpstreamPin) -> LicenseEvidence: ...


class StaticLicenseFetcher:
    """In-memory license fetcher keyed by (repo, revision) or repo."""

    def __init__(self, licenses: dict[str, tuple[str, ...]]) -> None:
        self._licenses = licenses

    def fetch(self, upstream: UpstreamPin) -> LicenseEvidence:
        key = f"{upstream.repo}@{upstream.revision}"
        spdx = self._licenses.get(key, self._licenses.get(upstream.repo, ()))
        return LicenseEvidence(
            spdx_ids=spdx,
            evidence_uri=f"{upstream.host.value}://{upstream.repo}@{upstream.revision}/LICENSE",
            raw_metadata={"repo": upstream.repo, "revision": upstream.revision},
        )


def evaluate_license_policy(evidence: LicenseEvidence) -> LicensePolicyResult:
    """Evaluate license evidence using canonical finestore.rl.licenses.license_verdict."""
    normalized = tuple(s.strip().lower() for s in evidence.spdx_ids if s.strip())
    if evidence.upstream_origin is not None:
        origin_res = evaluate_license_policy(evidence.upstream_origin)
        if origin_res.disposition != LicenseDisposition.PERMIT:
            return LicensePolicyResult(
                disposition=origin_res.disposition,
                spdx_ids=sorted(set(normalized) | set(origin_res.spdx_ids)),
                reason=f"repackager origin rejected: {origin_res.reason}",
            )

    canonical = canonical_license_verdict(normalized)
    if canonical == CanonicalLicenseVerdict.ALLOWED:
        return LicensePolicyResult(
            disposition=LicenseDisposition.PERMIT,
            spdx_ids=sorted(set(normalized)),
            reason="permitted by finestore.rl.licenses",
        )
    if canonical == CanonicalLicenseVerdict.REJECTED:
        return LicensePolicyResult(
            disposition=LicenseDisposition.BAN,
            spdx_ids=sorted(set(normalized)),
            reason="rejected by finestore.rl.licenses",
        )
    return LicensePolicyResult(
        disposition=LicenseDisposition.UNRESOLVED,
        spdx_ids=sorted(set(normalized)),
        reason="needs review or missing license metadata",
    )


def _assert_valid_entry_state(row: RegistryRow | None, verb: RunVerb) -> None:
    if row is None:
        return
    if verb == RunVerb.INGEST and row.status == SourceStatus.AVAILABLE:
        raise ValueError(f"{row.source_id}: already Available; use improve or repair")


def run_license_check(
    *,
    db: AtlasDb,
    fetcher: LicenseFetcher,
    source: RLSource,
    verb: RunVerb,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    on_main: bool = False,
) -> StageReceipt:
    """Execute Stage 1 (license_check) atomically for a single source."""
    with db.stage_lease(
        source_id=source.source_id,
        stage=StageName.LICENSE_CHECK,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=LICENSE_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source.source_id, StageName.LICENSE_CHECK):
            return existing

        row = db.get_registry_row(source.source_id)
        _assert_valid_entry_state(row, verb)

        evidence = fetcher.fetch(source.upstream)
        origin = db.lookup_repackager_origin(source.source_id, source.upstream.repo)
        if origin is not None:
            evidence = LicenseEvidence(
                spdx_ids=evidence.spdx_ids,
                evidence_uri=evidence.evidence_uri,
                raw_metadata=evidence.raw_metadata,
                upstream_origin=fetcher.fetch(origin),
            )

        verdict = evaluate_license_policy(evidence)
        digests = source.component_digests()

        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source.source_id,
                stage=StageName.LICENSE_CHECK,
                stage_commit_sha=stage_commit_sha,
                input_pin=source.upstream.to_dict(),
                output_ref={
                    "disposition": verdict.disposition.value,
                    "spdx_ids": verdict.spdx_ids,
                    "reason": verdict.reason,
                    "evidence_sha256": evidence.sha256,
                    "evidence_uri": evidence.evidence_uri,
                    "policy_version": verdict.policy_version,
                },
            )
            if verdict.disposition != LicenseDisposition.PERMIT:
                exclusion = "license-ban" if verdict.disposition == LicenseDisposition.BAN else "license-missing"
                tx.upsert_registry_status(
                    source_id=source.source_id,
                    status=SourceStatus.EXCLUDED,
                    exclusion_reason=exclusion,
                    upstream=source.upstream,
                    digests=digests,
                    spec_commit_sha=source.spec_commit_sha,
                    on_main=on_main,
                )
            else:
                tx.upsert_registry_status(
                    source_id=source.source_id,
                    status=SourceStatus.PENDING,
                    exclusion_reason=None,
                    upstream=source.upstream,
                    digests=digests,
                    spec_commit_sha=source.spec_commit_sha,
                    on_main=on_main,
                )
            tx.release_source_lock(lock)
        return receipt
