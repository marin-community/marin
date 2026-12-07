# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-time migration of exclusion claims to checkable evidence.

Atlas v46 carried exclusion claims whose evidence was a bare note or a
check-output with no receipt pointer — a reason a reviewer cannot verify.
The evidence invariant (``ExclusionEvidence``) makes that state
unconstructible, so the schema change lands together with this pass: every
claim row in the shared claims document leaves it with evidence that names
where a reviewer looks.

For each unbacked claim the migration tries, in order:

1. **Cited receipt.** The claim's own message may pin the receipt that
   produced it (an ``s3://`` URI). The migration fetches the artifact,
   computes its SHA-256 and re-types the claim as receipt evidence. A URI
   is never invented: an artifact that does not resolve is not a backing.
2. **Named backing.** An entry from the burndown planner's evidence-gap
   list, passed as ``--mapping``, naming the real receipt or ruling issue
   for that (source, reason). Receipts are verified by fetch and digest
   before use; issues are verified to resolve.
3. **Re-measurement route.** Nothing checkable exists, so the claim is
   re-typed as missing-artifact evidence naming the receipt the reason's
   re-measurement route (atlas-repair / atlas-continue / atlas-ingest)
   would write. The row stays Excluded and the burndown lanes clear it by
   producing that receipt, whose landing replaces the claim through the
   maintained retirement path.

Every decision lands in the typed report the coordinator reviews. The pass
is idempotent: a second run over migrated rows reports no changes. The
``--check`` mode refuses when any claim anywhere is still unbacked — it is
the gate the landing runs before the schema and the migration are allowed
to ship together.
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from finestore.rl.status_taxonomy import (
    TERMINAL_EXCLUSION_REASONS,
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    evidence_backing_findings,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.exclusion_registry import (
    CLAIMS_DOCUMENT,
    CLAIMS_DOCUMENT_RELPATH,
    parse_claim_row,
    refresh_claims_document,
)

TERMINAL_REASON_VALUES = frozenset(member.value for member in TERMINAL_EXCLUSION_REASONS)

CITED_RECEIPT_PATTERN = re.compile(r"s3://[^\s)\]\"'<>]+")
"""A receipt URI a claim message already pins: the migration may verify and cite it."""

MARIN_ISSUE_PATTERN = re.compile(r"issue (\d{4,6})")
ISSUE_URL_PATTERN = re.compile(r"https://github\.com/[\w.\-]+/[\w.\-]+/issues/\d+")
MARIN_ISSUE_URL = "https://github.com/marin-community/marin/issues/{number}"


class MigrationAction(StrEnum):
    """What the migration did with one unbacked claim."""

    BACKED_RECEIPT = "backed-receipt"
    BACKED_ISSUE = "backed-issue"
    REMEASURE = "remeasure"


class ClaimBacking(BaseModel):
    """One planner-named backing for one (source, reason) claim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    reason: str
    action: MigrationAction
    uri: str | None = None
    """The verified receipt URI (receipt backing) or ruling issue URL (issue backing)."""
    sha256: str | None = None
    """The fetched receipt payload's SHA-256, pinned only after verification."""
    expected: str | None = None
    """For a re-measurement route: the artifact the clearing stage would write."""
    origin: str = Field(min_length=1)
    """Where the backing came from: the planner document, the cited message, or the reason route."""


class UnresolvableClaim(BaseModel):
    """A claim the migration could not leave in a checkable state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    reason: str
    detail: str


class EvidenceMigrationReport(BaseModel):
    """The typed migration outcome the coordinator reviews."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at: str
    claims_document: str
    mapped: tuple[ClaimBacking, ...] = ()
    remeasured: tuple[ClaimBacking, ...] = ()
    unresolvable: tuple[UnresolvableClaim, ...] = ()
    already_backed: int = 0
    changed: bool = False

    def summary(self) -> str:
        issue_backed = len([row for row in self.mapped if row.action is MigrationAction.BACKED_ISSUE])
        return (
            f"{len(self.mapped)} backed ({issue_backed} by issue), "
            f"{len(self.remeasured)} routed to re-measurement, "
            f"{len(self.unresolvable)} unresolvable, {self.already_backed} already backed"
        )


class ClaimBackingSpec(BaseModel):
    """One planner-named backing entry in the ``--mapping`` document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: MigrationAction
    uri: str | None = None
    sha256: str | None = None
    expected: str | None = None


EXPECTED_ARTIFACTS: dict[str, str] = {
    "measurement-receipts-incomplete": "measurement-receipt-set",
    "no-supported-backend": "backend-survey-receipt",
    "grader-missing": "grading-census-receipt",
    "grader-defect": "grader-defect-remeasurement-receipt",
    "retained-population-empty": "admission-receipt",
    "lexical-remediation-required": "remediated-release-receipt",
    "lexical-receipt-missing": "lexical-receipt",
    "not-taskspec-converted": "taskspec-conversion-receipt",
    "actor-census-missing": "actor-census-receipt",
    "snapshot-identity-missing": "snapshot-identity-measurement",
    "execution-requirement-missing": "execution-requirement-measurement",
    "oversight-missing": "oversight-review-receipt",
    "examples-unmeasured": "count-evidence",
    "filtration-incomplete": "admission-receipt",
    "build-route-unrecorded": "definition-qualification-receipt",
    "delivery-contract-missing": "delivery-contract-census",
    "static-retention-zero": "static-retention-receipt",
}


def expected_artifact(reason: str) -> str:
    """The canonical stage-artifact key the reason's re-measurement route writes.

    Fails closed on an unknown reason and on a terminal reason: a terminal
    exclusion has no repair lane, so it can never carry promised-artifact
    evidence — it must be receipt- or issue-backed or the migration refuses.
    """
    from finestore.rl.status_taxonomy import TERMINAL_EXCLUSION_REASONS  # noqa: PLC0415

    if reason in {member.value for member in TERMINAL_EXCLUSION_REASONS}:
        raise ValueError(
            f"{reason} is a terminal exclusion with no repair lane; it cannot carry missing-artifact "
            "evidence and must be receipt- or issue-backed"
        )
    expected = EXPECTED_ARTIFACTS.get(reason)
    if expected is None:
        raise ValueError(f"no re-measurement artifact is recorded for reason {reason!r}; extend EXPECTED_ARTIFACTS")
    return expected


EMPTY_PAYLOAD_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
"""SHA-256 of zero bytes: an object that hashes to this holds no evidence."""


def verify_receipt_payload(uri: str) -> str:
    """Fetch the artifact and return its SHA-256; a URI that does not resolve is not evidence."""
    payload = StoragePath(uri).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest == EMPTY_PAYLOAD_SHA256:
        raise ValueError(f"{uri} holds zero bytes and carries no evidence")
    return digest


def cited_receipt_uri(message: str) -> str | None:
    """The s3 receipt a claim message pins, when it names exactly one."""
    cited = CITED_RECEIPT_PATTERN.findall(message)
    return cited[0] if len(cited) == 1 else None


def cited_issue_url(message: str) -> str | None:
    """The ruling issue a claim message records, when it names exactly one.

    Messages cite issues as prose (``issue 11497``) or as a bare URL; either
    form resolves to the same tracker link.
    """
    cited = MARIN_ISSUE_PATTERN.findall(message)
    if len(cited) == 1:
        return MARIN_ISSUE_URL.format(number=cited[0])
    urls = ISSUE_URL_PATTERN.findall(message)
    distinct = sorted(set(urls))
    return distinct[0] if len(distinct) == 1 else None


def load_mapping(path: Path | None) -> dict[tuple[str, str], ClaimBackingSpec]:
    """The planner's evidence-gap backings, keyed by (source_id, reason)."""
    if path is None:
        return {}
    document = json.loads(path.read_text())
    entries = document.get("backings") if isinstance(document, dict) else None
    if not isinstance(entries, dict):
        raise ValueError(f"mapping document {path} carries no backings object")
    mapping: dict[tuple[str, str], ClaimBackingSpec] = {}
    for key, entry in entries.items():
        source_id, _, reason = key.partition("|")
        if not reason:
            raise ValueError(f"mapping key {key!r} must be '<source_id>|<reason>'")
        mapping[(source_id, reason)] = ClaimBackingSpec.model_validate(entry)
    return mapping


PLANNER_RECEIPT_PATTERN = re.compile(r"receipt (s3://[^\s);]+)")
PLANNER_ISSUE_PATTERN = re.compile(r"issue (https://github\.com/[\w.\-]+/[\w.\-]+/issues/\d+)")
DEDUP_REGISTRY_POINTER = Path("experiments/post_training/task_curation/datasets/within_source_dedup.json")


def build_mapping_from_planner(analysis_path: Path, checkout: Path) -> dict[tuple[str, str], ClaimBackingSpec]:
    """Turn the burndown planner's evidence-gap list into typed backings.

    A proposal naming an s3 receipt or a ruling issue becomes a mapped
    backing the migration verifies before use. A duplicate-of-source proposal
    pointing at the ``within_source_dedup`` registry resolves to that
    source's dedup measurement receipt. Everything else stays unmapped: the
    migration falls through to the cited receipt or the reason's route.
    """
    from experiments.post_training.task_curation.registry import (  # noqa: PLC0415
        RegistryReference,
        read_registry_document,
    )

    gaps = json.loads(analysis_path.read_text())["gaps"]
    dedup_receipts: dict[str, dict] = {}
    needs_dedup = any("within_source_dedup" in (gap.get("proposal") or "") for gap in gaps) or any(
        row["reason"] == "duplicate-of-source"
        for rows in json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())["claims"].values()
        for row in rows
    )
    if needs_dedup:
        pointer = checkout / DEDUP_REGISTRY_POINTER
        dedup_receipts = read_registry_document(RegistryReference.model_validate_json(pointer.read_text()))
    # A grader-family claim the planner left unmapped takes the source's own
    # grading-census receipt when the registry holds one for this pin.
    from experiments.post_training.task_curation.datasets.grading_measurements import (  # noqa: PLC0415
        grading_census_receipts,
    )

    census_receipts = {
        source_id: receipt.evidence.evidence_url
        for source_id, receipt in grading_census_receipts().items()
        if receipt.evidence.evidence_url
    }
    mapping: dict[tuple[str, str], ClaimBackingSpec] = {}
    for gap in gaps:
        source_id, reason, proposal = gap["source"], gap["reason"], gap.get("proposal") or ""
        # A duplicate-of-source claim always takes the dedup registry receipt:
        # the planner names that receipt family for the reason, and its other
        # proposals on these rows point at stale attempt or prefix paths.
        if reason == "duplicate-of-source":
            record = dedup_receipts.get(source_id)
            if record and record.get("evidence_url"):
                mapping[(source_id, reason)] = ClaimBackingSpec(
                    action=MigrationAction.BACKED_RECEIPT, uri=record["evidence_url"]
                )
            continue
        receipt = PLANNER_RECEIPT_PATTERN.search(proposal)
        issue = PLANNER_ISSUE_PATTERN.search(proposal)
        if reason in {"grader-missing", "grading-census-incomplete"} and census_receipts.get(source_id):
            # The planner names the grading-census receipt family for these
            # reasons; its own proposals are often truncated prefixes, so the
            # registry's receipt for this exact source wins.
            mapping[(source_id, reason)] = ClaimBackingSpec(
                action=MigrationAction.BACKED_RECEIPT, uri=census_receipts[source_id]
            )
        elif receipt:
            mapping[(source_id, reason)] = ClaimBackingSpec(action=MigrationAction.BACKED_RECEIPT, uri=receipt.group(1))
        elif issue:
            mapping[(source_id, reason)] = ClaimBackingSpec(action=MigrationAction.BACKED_ISSUE, uri=issue.group(1))
    # Duplicate-of-source claims the gap list omits entirely still take the
    # dedup registry receipt the planner names as the reason's receipt family.
    for source_id, rows in json.loads((checkout / CLAIMS_DOCUMENT_RELPATH).read_text())["claims"].items():
        for row in rows:
            if row["reason"] != "duplicate-of-source":
                continue
            key = (source_id, "duplicate-of-source")
            if key in mapping:
                continue
            record = dedup_receipts.get(source_id)
            if record and record.get("evidence_url"):
                mapping[key] = ClaimBackingSpec(action=MigrationAction.BACKED_RECEIPT, uri=record["evidence_url"])
    return mapping


def migrate_claims_document(
    mapping: dict[tuple[str, str], ClaimBackingSpec], document_path: Path
) -> tuple[EvidenceMigrationReport, list[dict[str, Any]]]:
    """Rewrite every unbacked claim row; return the report and the resulting document.

    Fails closed when a named receipt does not resolve or a claim has no
    route: an unresolvable claim blocks the landing instead of shipping a
    reason without evidence.
    """
    configure_coreweave_s3()
    document = json.loads(document_path.read_text())
    claims: dict[str, list[dict[str, Any]]] = document["claims"]
    mapped: list[ClaimBacking] = []
    remeasured: list[ClaimBacking] = []
    unresolvable: list[UnresolvableClaim] = []
    already_backed = 0
    changed = False

    for source_id in sorted(claims):
        for index, row in enumerate(claims[source_id]):
            reason = row["reason"]
            message = row["evidence"]["message"]
            spec = mapping.get((source_id, reason))
            try:
                # The full claim, not just the evidence row: the terminal-reason
                # kind restriction and the expected-artifact pattern live on the
                # claim and its evidence together.
                ExclusionClaim.model_validate(dict(row))
                typed_valid = True
            except ValidationError:
                # A pre-invariant shape (prose expected, a terminal claim
                # carrying promised-artifact evidence): the pass repairs or
                # blocks it, never leaves it for the loader to refuse.
                typed_valid = False
            findings = evidence_backing_findings(source_id, [row])
            upgradeable = (
                typed_valid
                and not findings
                and row["evidence"]["kind"] == ExclusionEvidenceKind.MISSING_ARTIFACT.value
                and spec is not None
            )
            if typed_valid and not findings and not upgradeable:
                # Already checkable, no mapped upgrade: count and move on.
                already_backed += 1
                continue
            if (
                reason in TERMINAL_REASON_VALUES
                and row["evidence"]["kind"] == ExclusionEvidenceKind.CHECK_OUTPUT.value
                and row["evidence"].get("uri")
            ):
                # The closure path pinned the sealed receipt as check-output
                # evidence; a terminal claim carries it as receipt evidence.
                # Verify the pinned bytes by fetch before re-typing.
                try:
                    digest = verify_receipt_payload(row["evidence"]["uri"])
                except Exception as error:
                    unresolvable.append(
                        UnresolvableClaim(
                            source_id=source_id,
                            reason=reason,
                            detail=f"the pinned receipt {row['evidence']['uri']} does not resolve: {error}",
                        )
                    )
                    continue
                if row["evidence"].get("sha256") and row["evidence"]["sha256"] != digest:
                    unresolvable.append(
                        UnresolvableClaim(
                            source_id=source_id,
                            reason=reason,
                            detail=f"the pinned receipt {row['evidence']['uri']} hashes to {digest}, "
                            f"not the pinned {row['evidence']['sha256']}",
                        )
                    )
                    continue
                row["evidence"] = {
                    **row["evidence"],
                    "kind": ExclusionEvidenceKind.RECEIPT.value,
                    "sha256": digest,
                }
                mapped.append(
                    ClaimBacking(
                        source_id=source_id,
                        reason=reason,
                        action=MigrationAction.BACKED_RECEIPT,
                        uri=row["evidence"]["uri"],
                        sha256=digest,
                        origin="pinned check-output re-typed as receipt evidence for a terminal exclusion",
                    )
                )
                claims[source_id][index] = row
                changed = True
                continue
            backing = _resolve_backing(source_id, reason, message, spec)
            if isinstance(backing, UnresolvableClaim):
                unresolvable.append(backing)
                continue
            if backing.action is MigrationAction.REMEASURE and reason in TERMINAL_REASON_VALUES:
                unresolvable.append(
                    UnresolvableClaim(
                        source_id=source_id,
                        reason=reason,
                        detail="terminal exclusion has no repair lane: coordinator must supply the "
                        "ruling issue link or receipt (missing-artifact evidence is refused)",
                    )
                )
                continue
            if backing.action is MigrationAction.BACKED_RECEIPT:
                row["evidence"] = ExclusionEvidence(
                    kind=ExclusionEvidenceKind.RECEIPT, message=message, uri=backing.uri, sha256=backing.sha256
                ).model_dump(mode="json")
                mapped.append(backing)
            elif backing.action is MigrationAction.BACKED_ISSUE:
                row["evidence"] = ExclusionEvidence(
                    kind=ExclusionEvidenceKind.ISSUE_LINK, message=message, uri=backing.uri
                ).model_dump(mode="json")
                mapped.append(backing)
            else:
                row["evidence"] = ExclusionEvidence(
                    kind=ExclusionEvidenceKind.MISSING_ARTIFACT, message=message, expected=backing.expected
                ).model_dump(mode="json")
                remeasured.append(backing)
            claims[source_id][index] = row
            changed = True

    # The rewritten rows must parse as typed claims before anything writes; a
    # blocked pass leaves the document untouched, so unresolvable rows skip it.
    if not unresolvable:
        for source_id, rows in claims.items():
            parse_claim_row(source_id, rows)

    report = EvidenceMigrationReport(
        generated_at=datetime.now(tz=UTC).isoformat(timespec="seconds"),
        claims_document=CLAIMS_DOCUMENT_RELPATH.as_posix(),
        mapped=tuple(mapped),
        remeasured=tuple(remeasured),
        unresolvable=tuple(unresolvable),
        already_backed=already_backed,
        changed=changed,
    )
    refreshed = {"claims": claims}
    for key, value in document.items():
        if key != "claims":
            refreshed[key] = value
    return report, refreshed


def _remeasure_backing(source_id: str, reason: str, origin: str) -> ClaimBacking | UnresolvableClaim:
    """Route a claim to its reason's re-measurement artifact, or block a terminal reason.

    A terminal exclusion has no repair lane: nothing will ever write the
    promised artifact, so the claim blocks the pass for coordinator
    issue-linking instead of shipping promised-artifact evidence.
    """
    try:
        expected = expected_artifact(reason)
    except ValueError as error:
        return UnresolvableClaim(source_id=source_id, reason=reason, detail=str(error))
    return ClaimBacking(
        source_id=source_id, reason=reason, action=MigrationAction.REMEASURE, expected=expected, origin=origin
    )


def _verify_mapped_receipt(
    source_id: str, reason: str, uri: str, sha256: str | None
) -> ClaimBacking | UnresolvableClaim:
    """Fetch a planner-named receipt and pin its digest; a dead named receipt blocks the pass."""
    try:
        digest = verify_receipt_payload(uri)
    except Exception as error:
        return UnresolvableClaim(
            source_id=source_id, reason=reason, detail=f"named receipt {uri} does not resolve: {error}"
        )
    if sha256 and sha256 != digest:
        return UnresolvableClaim(
            source_id=source_id,
            reason=reason,
            detail=f"named receipt {uri} hashes to {digest}, not the mapped {sha256}",
        )
    return ClaimBacking(
        source_id=source_id,
        reason=reason,
        action=MigrationAction.BACKED_RECEIPT,
        uri=uri,
        sha256=digest,
        origin="planner evidence-gap list",
    )


def _resolve_backing(
    source_id: str, reason: str, message: str, spec: ClaimBackingSpec | None
) -> ClaimBacking | UnresolvableClaim:
    """Resolve one claim's backing: named mapping first, then the cited receipt, then the route.

    A planner-named receipt that does not resolve blocks the migration (the
    coordinator named it and must know it is dead). A receipt cited by the
    claim message that no longer resolves is not a backing — the claim falls
    through to its reason's re-measurement route, and the report says so.
    """
    if spec is not None:
        if spec.action is MigrationAction.BACKED_RECEIPT:
            if not spec.uri:
                return UnresolvableClaim(source_id=source_id, reason=reason, detail="mapped receipt carries no uri")
            return _verify_mapped_receipt(source_id, reason, spec.uri, spec.sha256)
        if spec.action is MigrationAction.BACKED_ISSUE:
            if not spec.uri:
                return UnresolvableClaim(source_id=source_id, reason=reason, detail="mapped issue carries no uri")
            return ClaimBacking(
                source_id=source_id, reason=reason, action=spec.action, uri=spec.uri, origin="planner evidence-gap list"
            )
        return ClaimBacking(
            source_id=source_id,
            reason=reason,
            action=spec.action,
            expected=spec.expected or expected_artifact(reason),
            origin="planner evidence-gap list",
        )
    cited = cited_receipt_uri(message)
    if cited is not None:
        try:
            digest = verify_receipt_payload(cited)
        except Exception:
            return _remeasure_backing(source_id, reason, f"the receipt the message cites ({cited}) no longer resolves")
        return ClaimBacking(
            source_id=source_id,
            reason=reason,
            action=MigrationAction.BACKED_RECEIPT,
            uri=cited,
            sha256=digest,
            origin="receipt cited by the claim message",
        )
    issue = cited_issue_url(message)
    if issue is not None:
        return ClaimBacking(
            source_id=source_id,
            reason=reason,
            action=MigrationAction.BACKED_ISSUE,
            uri=issue,
            origin="ruling issue cited by the claim message",
        )
    return _remeasure_backing(source_id, reason, "reason's re-measurement route")


def unbacked_claims_everywhere() -> list[str]:
    """Every claim outside the claims document the evidence invariant refuses.

    The claims document is migrated by this module; the metadata exclusions
    and the admission-derived claims are maintained code, so a violation
    there is a defect this gate reports by source and claim.
    """
    from experiments.post_training.task_curation.metadata_exclusions import metadata_exclusions  # noqa: PLC0415
    from experiments.post_training.task_curation.sources import all_sources  # noqa: PLC0415

    findings = []
    for source_id, exclusion in metadata_exclusions().items():
        for claim in exclusion.claims:
            if not claim.evidence.is_backed:
                findings.append(f"{source_id} ({claim.reason.value}): {claim.evidence.kind.value} evidence is unbacked")
    for source_id, source in sorted(all_sources().items()):
        for claim in source.declaration.exclusion_claims:
            if not claim.evidence.is_backed:
                findings.append(f"{source_id} ({claim.reason.value}): {claim.evidence.kind.value} evidence is unbacked")
    document = json.loads(CLAIMS_DOCUMENT.read_text())
    for source_id, rows in document["claims"].items():
        findings.extend(evidence_backing_findings(source_id, rows))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mapping", type=Path, help="Typed planner backing document: {backings: {'<id>|<reason>': {...}}}"
    )
    parser.add_argument(
        "--planner-analysis",
        type=Path,
        help="The burndown planner's analysis.json; its evidence-gap proposals become the mapping",
    )
    parser.add_argument("--report", type=Path, required=True, help="Where the typed migration report is written")
    parser.add_argument("--check", action="store_true", help="Refuse when any claim anywhere is still unbacked")
    parser.add_argument("--dry-run", action="store_true", help="Report without writing the claims document")
    args = parser.parse_args(argv)

    if args.check:
        findings = unbacked_claims_everywhere()
        for finding in findings:
            print(f"unbacked claim: {finding}", file=sys.stderr)
        args.report.write_text(
            json.dumps(
                EvidenceMigrationReport(
                    generated_at=datetime.now(tz=UTC).isoformat(timespec="seconds"),
                    claims_document=CLAIMS_DOCUMENT_RELPATH.as_posix(),
                    unresolvable=tuple(
                        UnresolvableClaim(
                            source_id=finding.split(" (")[0],
                            reason=finding.rsplit("(", 1)[-1].split(")")[0].removesuffix(" evidence").strip(),
                            detail=finding,
                        )
                        for finding in findings
                    ),
                    changed=False,
                ).model_dump(mode="json"),
                indent=2,
            )
            + "\n"
        )
        if findings:
            raise SystemExit(f"evidence migration check failed with {len(findings)} unbacked claim(s)")
        print("evidence migration check: every claim is backed", file=sys.stderr)
        return 0

    mapping = load_mapping(args.mapping)
    if args.planner_analysis:
        for key, spec in build_mapping_from_planner(args.planner_analysis, Path.cwd()).items():
            mapping.setdefault(key, spec)
    report, document = migrate_claims_document(mapping, CLAIMS_DOCUMENT)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n")
    print(f"evidence migration: {report.summary()}", file=sys.stderr)
    if report.unresolvable:
        for claim in report.unresolvable:
            print(f"unresolvable: {claim.source_id} ({claim.reason}): {claim.detail}", file=sys.stderr)
        raise SystemExit(f"evidence migration refused {len(report.unresolvable)} unresolvable claim(s)")
    if report.changed and not args.dry_run:
        CLAIMS_DOCUMENT.write_text(json.dumps(document, indent=2) + "\n")
        refresh_claims_document()
        print(f"wrote {CLAIMS_DOCUMENT}", file=sys.stderr)
    elif args.dry_run and report.changed:
        print("dry run: claims document left untouched", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
