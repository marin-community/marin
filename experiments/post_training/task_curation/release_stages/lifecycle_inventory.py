# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive the complete DB lifecycle inventory from maintained source records."""

from collections.abc import Iterable

from finestore.rl.curation import source_display_name
from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import REASON_ROUTES, ExclusionClaim, PendingClaim, PendingStage, SourceStatus
from pydantic import ValidationError

from experiments.post_training.task_curation.source_owners import PENDING_ADMISSION_OWNER, source_owner
from infra.marina.apps.rl_data_catalog.server.content_access import lifecycle_content_is_withheld
from infra.marina.apps.rl_data_catalog.server.restrictions import declaration_restriction
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id


def lifecycle_row(declaration: dict) -> LifecycleRow:
    source_id = canonical_source_id(declaration["id"])
    status = SourceStatus(declaration["status"])
    try:
        claims = tuple(ExclusionClaim.model_validate(claim) for claim in declaration.get("exclusion_claims") or [])
        pending = tuple(PendingClaim.model_validate(claim) for claim in declaration.get("pending_claims") or [])
    except ValidationError as error:
        # Fail closed with the source and the claim: reason-without-evidence is
        # unreachable, and a violation names the row it drifted into.
        raise ValueError(f"Lifecycle claims on {source_id} are not checkable evidence: {error}") from error
    record = source_owner(source_id)
    owner = record.owner if record else None
    if status is SourceStatus.PENDING:
        record = PENDING_ADMISSION_OWNER if pending else source_owner(source_id)
        if record is not None and not record.active:
            raise ValueError(f"Pending owner has no activity since the preceding release: {source_id} ({record.owner})")
        owner = record.owner if record is not None else None
    elif status is SourceStatus.EXCLUDED:
        routes = sorted((REASON_ROUTES[claim.reason] for claim in claims), key=lambda route: route.pipeline_order)
        owner = routes[0].owner.value if routes else None
    return LifecycleRow(
        id=source_id,
        display_name=source_display_name(source_id),
        status=status,
        stage=declaration.get("stage"),
        owner=owner,
        exclusion_claims=claims,
        pending_claims=pending,
        consumer_findings=tuple(declaration.get("consumer_findings") or ()),
        intended_use=declaration.get("intended_use"),
        data_restriction=declaration_restriction(declaration),
        content_withheld=lifecycle_content_is_withheld(declaration),
        method_tags=tuple(declaration.get("method_tags") or ()),
        replacement_source_id=declaration.get("replacement_source_id"),
        notes=declaration.get("notes") or "",
    )


def lifecycle_inventory(
    declarations: dict[str, dict], intake: Iterable[dict], metadata: Iterable[dict]
) -> tuple[LifecycleRow, ...]:
    """Deduplicate by canonical ID; registered declarations decide their own lifecycle."""
    rows = {}
    for row in (*intake, *metadata):
        stage = row.get("stage")
        status = row["status"]
        if status == SourceStatus.AVAILABLE:
            status = SourceStatus.PENDING
            stage = PendingStage.MEASUREMENTS_PENDING
        declared = {
            **row,
            "status": status,
            "stage": stage,
            "exclusion_claims": row.get("reasons") or [],
            "intended_use": row.get("use"),
        }
        result = lifecycle_row(declared)
        rows[result.id] = result
    for declaration in declarations.values():
        result = lifecycle_row(declaration)
        rows[result.id] = result
    return tuple(rows[source_id] for source_id in sorted(rows))
