# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 0: spec_sync front-boundary reconciler."""

from collections.abc import Sequence

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    RevocationEvent,
    RLSource,
    SourceStatus,
    StageName,
)


def run_spec_sync(
    db: AtlasDb,
    specs: Sequence[RLSource],
    git_commit_sha: str,
    on_main: bool,
    *,
    reconcile_removals: bool = False,
) -> list[RevocationEvent]:
    """Diff desired RLSource specs against atlas_v2_source_registry and revoke affected stages.

    A changed declared use or tag set refreshes the registry row without revoking a
    stage: the declaration is catalog metadata, so a source keeps every artifact it
    already published.
    No-op fast path performs zero DB writes when stored digests and declarations match.
    When ``reconcile_removals`` is True (for full-catalog syncs like ``snapshot_db``),
    non-derived registry rows absent from ``specs`` are marked ``Removed`` and revoked.
    """
    desired = {source.source_id: source for source in specs}
    stored = db.get_registry_digests(list(desired))
    stored_declarations = db.get_registry_declarations(list(desired))
    events: list[RevocationEvent] = []

    for source_id, source in desired.items():
        old = stored.get(source_id)
        new = source.component_digests()
        if old is None:
            with db.transaction() as tx:
                tx.register_pending_source(source, new, on_main)
            continue
        declaration = (source.intended_use, tuple(source.declared_tags))
        if stored_declarations.get(source_id) != declaration:
            with db.transaction() as tx:
                tx.update_registry_declaration(
                    source_id=source_id,
                    intended_use=source.intended_use,
                    declared_tags=source.declared_tags,
                )
        if old.spec_digest == new.spec_digest:
            continue

        stages_to_revoke: set[StageName] = set()
        reasons: list[str] = []

        if old.upstream_digest != new.upstream_digest:
            stages_to_revoke.add(StageName.LICENSE_CHECK)
            reasons.append("upstream pin changed")
        if old.converter_digest != new.converter_digest:
            stages_to_revoke.add(StageName.CONVERT)
            reasons.append("converter changed")
        if old.env_digest != new.env_digest:
            stages_to_revoke.add(StageName.BUILD_ENV)
            reasons.append("env_spec changed")
        if old.grader_digest != new.grader_digest:
            stages_to_revoke.add(StageName.RUNTIME_CHECK)
            reasons.append("grader changed")
        if old.modes_digest != new.modes_digest:
            old_modes = old.modes
            new_modes = new.modes
            if old_modes.get("build_mode") != new_modes.get("build_mode"):
                stages_to_revoke.add(StageName.BUILD_ENV)
                reasons.append("build_mode changed")
            if old_modes.get("runtime_mode") != new_modes.get("runtime_mode"):
                stages_to_revoke.add(StageName.RUNTIME_CHECK)
                reasons.append("runtime_mode changed")
            if old_modes.get("qc_mode") != new_modes.get("qc_mode") or old_modes.get("qc_tier") != new_modes.get(
                "qc_tier"
            ):
                stages_to_revoke.add(StageName.QC_REVIEW)
                reasons.append("qc_mode/qc_tier changed")
            if old_modes.get("decontam_mode") != new_modes.get("decontam_mode"):
                stages_to_revoke.add(StageName.DECONTAMINATE)
                reasons.append("decontam_mode changed")

        with db.transaction() as tx:
            if stages_to_revoke:
                event = tx.revoke_stages(
                    source_id=source_id,
                    stages=sorted(stages_to_revoke, key=lambda s: s.value),
                    revoked_by_stage="spec_sync",
                    revoked_reason=f"{'; '.join(reasons)} @ {git_commit_sha[:10]}",
                )
            else:
                event = RevocationEvent(source_id=source_id, revoked_stages=[], reasons=reasons)
            tx.update_registry_digests(
                source_id=source_id,
                upstream=source.upstream,
                digests=new,
                spec_commit_sha=git_commit_sha,
                on_main=on_main,
            )
            events.append(event)

    if reconcile_removals and desired:
        for row in db.list_registry_rows():
            if row.source_id in desired or row.status == SourceStatus.REMOVED or row.parent_source_id is not None:
                continue
            with db.transaction() as tx:
                event = tx.revoke_stages(
                    source_id=row.source_id,
                    stages=[StageName.LICENSE_CHECK],
                    revoked_by_stage="spec_sync",
                    revoked_reason=f"source removed from desired specs @ {git_commit_sha[:10]}",
                )
                tx.set_source_status(row.source_id, SourceStatus.REMOVED)
                events.append(event)

    return events
