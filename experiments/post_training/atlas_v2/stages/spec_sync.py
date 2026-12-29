# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 0: spec_sync front-boundary reconciler."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from finestore.rl.status_taxonomy import DriftComponent

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    RegistryDigests,
    RevocationEvent,
    RLSource,
    SourceDrift,
    SourceStatus,
    StageName,
)


@dataclass(frozen=True)
class _SpecDiff:
    """The stages and components one stored declaration diff invalidates."""

    stages: frozenset[StageName]
    components: tuple[DriftComponent, ...]
    reasons: tuple[str, ...]

    @property
    def entry_stage(self) -> StageName:
        """The earliest invalidated stage, in pipeline order."""
        return next(stage for stage in PER_SOURCE_STAGES if stage in self.stages)


def _diff_specs(old: RegistryDigests, new: RegistryDigests) -> _SpecDiff:
    """Map a stored declaration diff onto the stages its components feed."""
    stages: set[StageName] = set()
    components: set[DriftComponent] = set()
    reasons: list[str] = []

    if old.upstream_digest != new.upstream_digest:
        # User ruling 2026-11-27: license is ingest-time provenance for a source_id.
        # An upstream-pin revision of an existing source inherits its ingest-time
        # license_check receipt and re-enters at archive; only a new source_id runs
        # a fresh license_check.
        stages.add(StageName.ARCHIVE)
        components.add(DriftComponent.UPSTREAM)
        reasons.append("upstream pin changed")
    if old.converter_digest != new.converter_digest:
        stages.add(StageName.CONVERT)
        components.add(DriftComponent.CONVERTER)
        reasons.append("converter changed")
    if old.env_digest != new.env_digest:
        stages.add(StageName.BUILD_ENV)
        components.add(DriftComponent.ENV)
        reasons.append("env_spec changed")
    if old.grader_digest != new.grader_digest:
        stages.add(StageName.RUNTIME_CHECK)
        components.add(DriftComponent.GRADER)
        reasons.append("grader changed")
    if old.modes_digest != new.modes_digest:
        old_modes = old.modes
        new_modes = new.modes
        if old_modes.get("build_mode") != new_modes.get("build_mode"):
            stages.add(StageName.BUILD_ENV)
            components.add(DriftComponent.MODES)
            reasons.append("build_mode changed")
        if old_modes.get("runtime_mode") != new_modes.get("runtime_mode"):
            stages.add(StageName.RUNTIME_CHECK)
            components.add(DriftComponent.MODES)
            reasons.append("runtime_mode changed")
        if old_modes.get("qc_mode") != new_modes.get("qc_mode") or old_modes.get("qc_tier") != new_modes.get("qc_tier"):
            stages.add(StageName.QC_REVIEW)
            components.add(DriftComponent.MODES)
            reasons.append("qc_mode/qc_tier changed")
        if old_modes.get("decontam_mode") != new_modes.get("decontam_mode"):
            stages.add(StageName.DECONTAMINATE)
            components.add(DriftComponent.MODES)
            reasons.append("decontam_mode changed")
    if not stages:
        # The spec digest moved on a field the component digests do not name (intended_use).
        # Revisit the converted task rows rather than leaving stale receipts valid.
        stages.add(StageName.CONVERT)
        components.add(DriftComponent.CONVERTER)
        reasons.append("intended_use changed")
    return _SpecDiff(frozenset(stages), tuple(sorted(components, key=lambda c: c.value)), tuple(reasons))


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
    A served (``Available``) source whose declaration changed becomes ``Drifted``: its last
    committed task release stays usable and the recorded drift names the entry stage its
    re-run resumes from. When ``reconcile_removals`` is True (for full-catalog syncs like
    ``snapshot_db``), non-derived registry rows absent from ``specs`` are marked ``Removed``
    and revoked.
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

        diff = _diff_specs(old, new)
        revoked_reason = f"{'; '.join(diff.reasons)} @ {git_commit_sha[:10]}"
        drift = SourceDrift(
            entry_stage=diff.entry_stage,
            changed_components=diff.components,
            old_digests=old,
            new_digests=new,
            spec_commit_sha=git_commit_sha,
            detected_at=datetime.now(UTC),
        )

        with db.transaction() as tx:
            event = tx.revoke_stages(
                source_id=source_id,
                stages=sorted(diff.stages, key=lambda stage: stage.value),
                revoked_by_stage="spec_sync",
                revoked_reason=revoked_reason,
                drift=drift,
            )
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
