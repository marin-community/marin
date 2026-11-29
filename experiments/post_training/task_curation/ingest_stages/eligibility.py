# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate unknown-source ingest from repair of pinned Atlas exclusions."""

from collections.abc import Mapping

from finestore.rl.status_taxonomy import ExclusionClaim, SourceStatus
from pydantic import BaseModel, ConfigDict, Field
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.ingest_stages.ingest_config import GIT_REVISION, IngestConfig, IngestMode
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id, canonical_source_map


class ExcludedSource(BaseModel):
    """Authoritative starting declaration, carried into the worker's provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    dataset_id: str
    dataset_revision: str = Field(pattern=GIT_REVISION)
    exclusion_claims: tuple[ExclusionClaim, ...] = Field(min_length=1)
    declaration_sha256: str


class RequalifiedSource(BaseModel):
    """Authoritative starting declaration for a requalification of an admitted or pending pin."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    dataset_id: str
    dataset_revision: str = Field(pattern=GIT_REVISION)
    status: str
    defect: str
    evidence: str
    build_context_root: str
    declaration_sha256: str


def eligible_requalify(policy: IngestConfig, declarations: Mapping[str, dict]) -> RequalifiedSource:
    """Reject unknown, unpinned, finished-or-excluded or evidence-less requalification inputs.

    A requalification re-drives evidence for an admitted or Pending source with a typed
    defect: the declaration must exist, its status must be Available or Pending (an
    Excluded source belongs to the repair workflow), and the config must carry the
    typed requalification block whose evidence pins a record inside the config's
    upstream release — the candidate pin whose admission the requalification unlocks.
    The declaration's current dataset pin stays untouched; it moves only when the
    requalified evidence lands. The config cannot create a declaration or supply its
    own status.
    """
    if policy.requalification is None:
        raise ValueError("atlas-requalify requires a typed requalification block")
    source_id = canonical_source_id(policy.source_id)
    declaration = canonical_source_map(declarations).get(source_id)
    if declaration is None:
        raise ValueError("atlas-requalify requires a source already declared in Atlas")
    if canonical_source_id(declaration["id"]) != source_id:
        raise ValueError("Atlas declaration identity differs from its source key")
    status = declaration["status"]
    if status not in (SourceStatus.AVAILABLE, SourceStatus.PENDING):
        raise ValueError(
            "atlas-requalify requires an admitted (Available) or Pending Atlas source; "
            "an Excluded source belongs to atlas-repair"
        )
    evidence = policy.requalification.evidence
    if policy.upstream.repository not in evidence or policy.upstream.revision not in evidence:
        raise ValueError(
            "the requalification's evidence pin does not name the config's upstream release "
            f"({policy.upstream.repository}@{policy.upstream.revision})"
        )
    return RequalifiedSource(
        source_id=source_id,
        dataset_id=declaration["dataset_id"],
        dataset_revision=declaration["dataset_revision"],
        status=status,
        defect=policy.requalification.defect.value,
        evidence=evidence,
        build_context_root=policy.requalification.build_context_root,
        declaration_sha256=canonical_sha256(declaration),
    )


def eligible_source(policy: IngestConfig, declarations: Mapping[str, dict]) -> ExcludedSource:
    """Reject unknown, unpinned, non-Excluded or reasonless repair inputs.

    The config cannot create a declaration or supply its own status or Reasons.
    Dataset identity must agree with the existing declaration's immutable pin.
    """
    source_id = canonical_source_id(policy.source_id)
    current = canonical_source_map(declarations)
    declaration = current.get(source_id)
    if declaration is None:
        raise ValueError("atlas-repair requires a source already declared in Atlas")
    if canonical_source_id(declaration["id"]) != source_id:
        raise ValueError("Atlas declaration identity differs from its source key")
    if declaration["status"] != SourceStatus.EXCLUDED:
        raise ValueError("atlas-repair requires an Excluded Atlas source")
    starting = ExcludedSource(
        source_id=source_id,
        dataset_id=declaration["dataset_id"],
        dataset_revision=declaration["dataset_revision"],
        exclusion_claims=declaration.get("exclusion_claims", ()),
        declaration_sha256=canonical_sha256(declaration),
    )
    if (starting.dataset_id, starting.dataset_revision) != (policy.upstream.repository, policy.upstream.revision):
        raise ValueError("ingest config differs from the existing Atlas dataset pin")
    return starting


def require_starting_state(
    policy: IngestConfig, declarations: Mapping[str, dict]
) -> ExcludedSource | RequalifiedSource | None:
    """Ingest accepts unknown and pending-intake sources; repair accepts only pinned exclusions;
    requalify accepts only pinned admitted-or-pending sources with a typed defect.

    A pending-intake source is declared Pending in the starting map — the Atlas measures it
    through the claimed candidates row before admission — so only a known non-Pending
    declaration redirects to the repair flow.
    """
    if policy.mode is IngestMode.REPAIR:
        return eligible_source(policy, declarations)
    if policy.mode is IngestMode.REQUALIFY:
        return eligible_requalify(policy, declarations)
    entry = canonical_source_map(declarations).get(canonical_source_id(policy.source_id))
    if entry is not None and entry.get("status") != "Pending":
        raise ValueError("atlas-ingest requires an unknown or pending source; use atlas-repair for an Excluded source")
    return None
