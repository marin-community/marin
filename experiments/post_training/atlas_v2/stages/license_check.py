# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 1: license_check backed directly by canonical finestore.rl.licenses policy."""

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from finestore.rl.licenses import LicenseCheckRule, LicenseDecisionKind, LicenseReceipt, check_license, require_license
from finestore.rl.licenses import (
    LicenseVerdict as CanonicalLicenseVerdict,
)
from finestore.rl.licenses import (
    license_verdict as canonical_license_verdict,
)
from finestore.rl.status_taxonomy import ExclusionReason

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
    evidence_uri: str | None
    raw_metadata: dict[str, str] = field(default_factory=dict)
    upstream_origin: "LicenseEvidence | None" = None
    pinned_receipt: LicenseReceipt | None = None
    requires_receipt: bool = False

    @property
    def sha256(self) -> str:
        return sha256_json(
            {
                "spdx_ids": list(self.spdx_ids),
                "evidence_uri": self.evidence_uri,
                "raw_metadata": self.raw_metadata,
                "upstream_origin": self.upstream_origin.sha256 if self.upstream_origin else None,
                "pinned_receipt": self.pinned_receipt.model_dump(mode="json") if self.pinned_receipt else None,
            }
        )


@dataclass(frozen=True)
class LicensePolicyResult:
    disposition: LicenseDisposition
    spdx_ids: list[str]
    reason: str
    policy_version: str | None = None
    rule_id: str | None = None
    evidence_uri: str | None = None


class LicenseFetcher(Protocol):
    """Fetches immutable license metadata at an exact upstream pin."""

    def fetch(self, upstream: UpstreamPin, *, source_id: str) -> LicenseEvidence: ...


class StaticLicenseFetcher:
    """In-memory license fetcher keyed by (repo, revision) or repo."""

    def __init__(self, licenses: dict[str, tuple[str, ...]]) -> None:
        self._licenses = licenses

    def fetch(self, upstream: UpstreamPin, *, source_id: str) -> LicenseEvidence:
        key = f"{upstream.repo}@{upstream.revision}"
        spdx = self._licenses.get(key, self._licenses.get(upstream.repo, ()))
        return LicenseEvidence(
            spdx_ids=spdx,
            evidence_uri=f"{upstream.host.value}://{upstream.repo}@{upstream.revision}/LICENSE",
            raw_metadata={"repo": upstream.repo, "revision": upstream.revision},
        )


def evaluate_license_policy(evidence: LicenseEvidence) -> LicensePolicyResult:
    """Evaluate SPDX evidence for a fixture or recorded replay."""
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


def _evaluate_source_license(source: RLSource, evidence: LicenseEvidence) -> LicensePolicyResult:
    if not evidence.requires_receipt:
        return evaluate_license_policy(evidence)
    receipt = evidence.pinned_receipt
    if receipt is None or not receipt.evidence:
        return LicensePolicyResult(LicenseDisposition.UNRESOLVED, [], "Pinned license evidence is missing")
    check = check_license(receipt)
    try:
        # The fetcher already bound this receipt to the source and its pin. An archive
        # declaration names its tarball as the upstream repo, so the receipt's own identity is
        # what the policy evaluates rather than that archive name.
        require_license(
            receipt,
            source.source_id,
            receipt.dataset_id,
            receipt.revision,
            source.intended_use,
            ban=None,
        )
    except ValueError as error:
        scoped_ban = next(
            (
                decision
                for decision in receipt.decisions
                if (decision.source_id, decision.dataset_id, decision.revision)
                == (source.source_id, source.upstream.repo, source.upstream.revision)
                and source.intended_use in decision.scope
                and (not decision.approved or decision.kind == LicenseDecisionKind.BAN)
            ),
            None,
        )
        if scoped_ban is not None:
            return LicensePolicyResult(
                LicenseDisposition.BAN,
                list(receipt.license_ids),
                scoped_ban.rationale,
                receipt.resolver_version,
                LicenseCheckRule.BANNED,
                scoped_ban.evidence_urls[0],
            )
        rejected = check.rule_id in {LicenseCheckRule.BANNED, LicenseCheckRule.RESTRICTED}
        disposition = LicenseDisposition.BAN if rejected else LicenseDisposition.UNRESOLVED
        return LicensePolicyResult(
            disposition,
            list(receipt.license_ids),
            str(error),
            receipt.resolver_version,
            check.rule_id,
            check.evidence_url,
        )
    return LicensePolicyResult(
        LicenseDisposition.PERMIT,
        list(receipt.license_ids),
        check.quote,
        receipt.resolver_version,
        check.rule_id,
        check.evidence_url,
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

        evidence = fetcher.fetch(source.upstream, source_id=source.source_id)
        origin = db.lookup_repackager_origin(source.source_id, source.upstream.repo)
        if origin is not None and evidence.requires_receipt:
            receipt = evidence.pinned_receipt
            resolved = receipt.resolved_source if receipt is not None else None
            if resolved is None or (resolved.dataset_id, resolved.revision) != (origin.repo, origin.revision):
                evidence = replace(evidence, pinned_receipt=None, evidence_uri=None)
        elif origin is not None:
            evidence = replace(
                evidence,
                upstream_origin=fetcher.fetch(origin, source_id=source.source_id),
            )

        verdict = _evaluate_source_license(source, evidence)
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
                    "evidence_uri": verdict.evidence_uri or evidence.evidence_uri,
                    "policy_version": verdict.policy_version,
                    "rule_id": verdict.rule_id,
                },
            )
            if verdict.disposition == LicenseDisposition.BAN or (
                verdict.disposition != LicenseDisposition.PERMIT and (row is None or row.status != SourceStatus.DRIFTED)
            ):
                exclusion = (
                    ExclusionReason.LICENSE_BAN
                    if verdict.disposition == LicenseDisposition.BAN
                    else ExclusionReason.LICENSE_MISSING
                )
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
                tx.admit_registry_pending(
                    source_id=source.source_id,
                    exclusion_reason=None,
                    upstream=source.upstream,
                    digests=digests,
                    spec_commit_sha=source.spec_commit_sha,
                    on_main=on_main,
                )
            tx.release_source_lock(lock)
        return receipt
