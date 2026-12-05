# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate unknown-source ingest from repair of pinned Atlas exclusions."""

from collections.abc import Mapping

from finestore.rl.status_taxonomy import ExclusionClaim, PendingClaim, SourceStatus
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_store import AtlasDbStore, configured_atlas_store
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    GIT_REVISION,
    ExpectedSelection,
    ImprovementChange,
    IngestConfig,
    IngestMode,
)
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id, canonical_source_map


class ExcludedSource(BaseModel):
    """Authoritative starting declaration, carried into the worker's provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    dataset_id: str
    dataset_revision: str = Field(pattern=GIT_REVISION)
    exclusion_claims: tuple[ExclusionClaim, ...] = Field(min_length=1)
    declaration_sha256: str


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
    starting = _starting_declaration(
        ExcludedSource,
        source_id,
        dataset_id=declaration["dataset_id"],
        dataset_revision=declaration["dataset_revision"],
        exclusion_claims=declaration.get("exclusion_claims", ()),
        declaration_sha256=canonical_sha256(declaration),
    )
    if (starting.dataset_id, starting.dataset_revision) != (policy.upstream.repository, policy.upstream.revision):
        raise ValueError("ingest config differs from the existing Atlas dataset pin")
    return starting


class PendingSource(BaseModel):
    """Authoritative starting declaration for a Pending source's continuation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    dataset_id: str
    dataset_revision: str = Field(pattern=GIT_REVISION)
    pending_claims: tuple[PendingClaim, ...] = Field(min_length=1)
    declaration_sha256: str


def eligible_continue(policy: IngestConfig, declarations: Mapping[str, dict]) -> PendingSource:
    """Reject unknown, unpinned, non-Pending or reasonless continuation inputs.

    A continuation claims a source's existing Pending declaration and typed pending
    reasons: the declaration must exist, its status must be Pending, the config's
    upstream pin must equal the declaration's immutable pin, and the declaration must
    carry at least one typed PendingClaim. An Available source cannot continue (it is
    finished or re-enters through another workflow), an Excluded source belongs to
    atlas-repair, and a source without typed pending reasons has nothing to continue.
    The config cannot create a declaration or supply its own status or reasons.
    """
    source_id = canonical_source_id(policy.source_id)
    declaration = canonical_source_map(declarations).get(source_id)
    if declaration is None:
        raise ValueError("atlas-continue requires a source already declared in Atlas")
    if canonical_source_id(declaration["id"]) != source_id:
        raise ValueError("Atlas declaration identity differs from its source key")
    if declaration["status"] != SourceStatus.PENDING:
        raise ValueError("atlas-continue requires a Pending Atlas source")
    claims = declaration.get("pending_claims") or ()
    if not claims:
        raise ValueError("atlas-continue requires typed pending reasons on the declaration")
    if (declaration["dataset_id"], declaration["dataset_revision"]) != (
        policy.upstream.repository,
        policy.upstream.revision,
    ):
        raise ValueError("continue config differs from the existing Atlas dataset pin")
    return _starting_declaration(
        PendingSource,
        source_id,
        dataset_id=declaration["dataset_id"],
        dataset_revision=declaration["dataset_revision"],
        pending_claims=claims,
        declaration_sha256=canonical_sha256(declaration),
    )


def _starting_declaration[T: BaseModel](model: type[T], source_id: str, **fields) -> T:
    """Build one starting declaration, naming the source when its claims refuse.

    Reason-without-evidence is unreachable: a declare stage that starts from a
    declaration carrying unbacked claims fails with the source ID and the
    claim, not a bare pydantic error.
    """
    try:
        return model.model_validate({"source_id": source_id, **fields})
    except ValidationError as error:
        raise ValueError(f"Declare-stage claims on {source_id} are not checkable evidence: {error}") from error


class ImprovedSource(BaseModel):
    """Authoritative starting declaration for an improvement of an admitted pin."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    dataset_id: str
    dataset_revision: str = Field(pattern=GIT_REVISION)
    status: str
    changes: tuple[ImprovementChange, ...]
    evidence: str
    build_context_root: str | None
    declaration_sha256: str


def eligible_improve(
    policy: IngestConfig, declarations: Mapping[str, dict], served_receipt: ExpectedSelection | None = None
) -> ImprovedSource:
    """Reject unknown, unpinned, non-Available or evidence-less improve inputs.

    An improvement modifies an admitted (Available) source without violating its
    Available status: the declaration must exist, its status must be Available (Pending
    intake belongs to atlas-ingest; an Excluded source belongs to atlas-repair), and the
    config must carry the typed improvement block whose evidence names the config's
    upstream release — the candidate pin whose landing the improvement unlocks, or the
    served pin itself for a binding reconciliation. The declaration's served pin stays
    untouched; it moves only when the improved evidence lands. The config cannot create a
    declaration or supply its own status.

    A served census receipt binding that does not reconcile with the served declaration
    pin refuses the execution (``SERVED_RECEIPT_MISMATCH``) — except a binding
    reconciliation, which is the class that repairs it.
    """
    if policy.improvement is None:
        raise ValueError("atlas-improve requires a typed improvement block")
    improvement = policy.improvement
    if (ImprovementChange.ENVIRONMENT_REBUILD in improvement.changes) != (improvement.build_context_root is not None):
        raise ValueError(
            "the improve workflow requires a build-context root exactly when the changes include environment-rebuild"
        )
    source_id = canonical_source_id(policy.source_id)
    declaration = canonical_source_map(declarations).get(source_id)
    if declaration is None:
        raise ValueError("atlas-improve requires a source already declared in Atlas")
    if canonical_source_id(declaration["id"]) != source_id:
        raise ValueError("Atlas declaration identity differs from its source key")
    status = declaration["status"]
    if status != SourceStatus.AVAILABLE:
        raise ValueError(
            "atlas-improve requires an admitted (Available) Atlas source and never violates its status; "
            "a Pending source belongs to atlas-ingest and an Excluded source to atlas-repair"
        )
    evidence = improvement.evidence
    if ImprovementChange.BINDING_RECONCILIATION not in improvement.changes:
        # A candidate-release class's evidence names the release it answers to; a
        # reconciliation cites the gap record instead (its upstream re-states the served pin).
        if policy.upstream.repository not in evidence or policy.upstream.revision not in evidence:
            raise ValueError(
                "the improvement's evidence pin does not name the config's upstream release "
                f"({policy.upstream.repository}@{policy.upstream.revision})"
            )
    if ImprovementChange.BINDING_RECONCILIATION in improvement.changes:
        # A reconciliation has no candidate release: its upstream pin re-states the served
        # declaration pin byte-for-byte (DESIGN section 1); anything else manufactures a version.
        served_pin = (declaration["dataset_id"], declaration["dataset_revision"])
        if (policy.upstream.repository, policy.upstream.revision) != served_pin:
            raise ValueError(
                "binding-reconciliation re-states the served pin: its upstream pin must equal the "
                f"served declaration pin ({served_pin[0]}@{served_pin[1]}), with no candidate release"
            )
    elif served_receipt is not None:
        # The preflight producer measured the mismatch: the receipt family's binding does
        # not reconcile with the census binding the served declaration selects. Every class
        # except the reconciliation itself is refused until the binding reconciles.
        raise ValueError(
            f"SERVED_RECEIPT_MISMATCH: the served census receipt binds {served_receipt.dataset_id}@"
            f"{served_receipt.dataset_revision}, which does not reconcile with the census binding the served "
            "declaration selects; the execution is refused until the binding reconciles — a typed "
            "binding-reconciliation work item opens for the gap"
        )
    return ImprovedSource(
        source_id=source_id,
        dataset_id=declaration["dataset_id"],
        dataset_revision=declaration["dataset_revision"],
        status=status,
        changes=improvement.changes,
        evidence=evidence,
        build_context_root=improvement.build_context_root,
        declaration_sha256=canonical_sha256(declaration),
    )


def require_starting_state(
    policy: IngestConfig, declarations: Mapping[str, dict]
) -> ExcludedSource | ImprovedSource | PendingSource | None:
    """Ingest accepts unknown and pending-intake sources; repair accepts only pinned exclusions;
    improve accepts only pinned Available sources with a typed improvement; continue accepts
    only pinned Pending sources with typed pending reasons.

    A pending-intake source is declared Pending in the starting map — the Atlas measures it
    through the claimed candidates row before admission — so only a known non-Pending
    declaration redirects to the repair flow.
    """
    if policy.mode is IngestMode.REPAIR:
        return eligible_source(policy, declarations)
    if policy.mode is IngestMode.IMPROVE:
        return eligible_improve(policy, declarations)
    if policy.mode is IngestMode.CONTINUE:
        return eligible_continue(policy, declarations)
    entry = canonical_source_map(declarations).get(canonical_source_id(policy.source_id))
    if entry is not None and entry.get("status") != "Pending":
        raise ValueError("atlas-ingest requires an unknown or pending source; use atlas-repair for an Excluded source")
    return None


def require_db_starting_state(
    policy: IngestConfig, store: AtlasDbStore
) -> ExcludedSource | ImprovedSource | PendingSource | None:
    """Check current DB lifecycle; sealed snapshots cannot override a later decision."""
    source = store.source(canonical_source_id(policy.source_id))
    declarations = {} if source is None else {source.source_id: source.declaration()}
    return require_starting_state(policy, declarations)


def require_current_starting_state(policy: IngestConfig) -> ExcludedSource | ImprovedSource | PendingSource | None:
    with configured_atlas_store() as store:
        return require_db_starting_state(policy, store)
