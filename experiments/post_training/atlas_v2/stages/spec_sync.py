# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 0: spec_sync front-boundary reconciler and report-only drift detection."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    RegistryRow,
    RevocationEvent,
    RLSource,
    SourceStatus,
    StageName,
)

# Component digests that one spec change invalidates; `modes_digest` resolves per changed mode.
_COMPONENT_STAGES: dict[str, tuple[StageName, ...]] = {
    "upstream_digest": (StageName.LICENSE_CHECK,),
    "converter_digest": (StageName.CONVERT,),
    "env_digest": (StageName.BUILD_ENV,),
    "grader_digest": (StageName.RUNTIME_CHECK,),
}

_COMPONENT_DIGESTS: tuple[str, ...] = (*_COMPONENT_STAGES, "modes_digest")

# `env_spec` is optional, so a NULL stored env digest is a declared value rather than a missing stamp.
_NULLABLE_COMPONENTS = frozenset({"env_digest"})

_MODE_STAGES: tuple[tuple[str, StageName], ...] = (
    ("build_mode", StageName.BUILD_ENV),
    ("runtime_mode", StageName.RUNTIME_CHECK),
    ("qc_mode", StageName.QC_REVIEW),
    ("qc_tier", StageName.QC_REVIEW),
    ("decontam_mode", StageName.DECONTAMINATE),
)

_SHORT_DIGEST_CHARS = 12


class DigestDriftKind(StrEnum):
    """Why a stored component digest differs from the digest declared on main."""

    CHANGED = "changed_digest"
    UNINITIALIZED = "uninitialized_digest"


@dataclass(frozen=True)
class ComponentDrift:
    """One component digest difference between a declared spec and its registry row."""

    component: str
    kind: DigestDriftKind
    old_digest: str | None
    new_digest: str | None
    affected_stages: tuple[StageName, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "kind": self.kind.value,
            "old_digest": self.old_digest,
            "new_digest": self.new_digest,
            "affected_stages": [stage.value for stage in self.affected_stages],
        }


@dataclass(frozen=True)
class SourceDrift:
    """Component drift for one registered source, including rows that were never stamped."""

    source_id: str
    status: SourceStatus
    uninitialized: bool
    changed_components: tuple[ComponentDrift, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "status": self.status.value,
            "uninitialized": self.uninitialized,
            "changed_components": [change.to_dict() for change in self.changed_components],
        }


@dataclass(frozen=True)
class SpecDriftReport:
    """Report-only result of comparing main's declarations against the stored registry digests."""

    git_commit_sha: str
    detected_at: datetime
    sources_checked: int
    source_drifts: tuple[SourceDrift, ...] = ()
    new_sources: tuple[str, ...] = ()
    removed_sources: tuple[str, ...] = ()

    @property
    def has_drift(self) -> bool:
        """True when a stored digest changed, or a source was added to or removed from main.

        Unstamped digests are reported for visibility but do not count as drift: they carry no
        baseline, so they cannot show that main moved away from what was ingested.
        """
        return bool(
            self.new_sources
            or self.removed_sources
            or any(
                change.kind == DigestDriftKind.CHANGED
                for source in self.source_drifts
                for change in source.changed_components
            )
        )

    @property
    def uninitialized_sources(self) -> tuple[str, ...]:
        """Registered sources whose digests were never stamped, so they carry no drift baseline."""
        return tuple(source.source_id for source in self.source_drifts if source.uninitialized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "git_commit_sha": self.git_commit_sha,
            "detected_at": self.detected_at.isoformat(),
            "drift": self.has_drift,
            "sources_checked": self.sources_checked,
            "source_drifts": [source.to_dict() for source in self.source_drifts],
            "new_sources": list(self.new_sources),
            "removed_sources": list(self.removed_sources),
            "uninitialized_sources": list(self.uninitialized_sources),
        }


def _short(digest: str | None) -> str:
    return "unset" if digest is None else digest[:_SHORT_DIGEST_CHARS]


def _modes_affected_stages(old_modes: dict[str, str], new_modes: dict[str, str]) -> tuple[StageName, ...]:
    """Map a modes digest difference to the stages whose mode keys changed, in pipeline order."""
    changed = {stage for key, stage in _MODE_STAGES if old_modes.get(key) != new_modes.get(key)}
    if not changed:
        # A digest mismatch with no recognizable mode keys means unstamped or unrecognized modes:
        # every mode-gated stage needs re-running.
        changed = {stage for _, stage in _MODE_STAGES}
    return tuple(stage for stage in PER_SOURCE_STAGES if stage in changed)


def _component_stages(component: str, old_modes: dict[str, str], new_modes: dict[str, str]) -> tuple[StageName, ...]:
    if component == "modes_digest":
        return _modes_affected_stages(old_modes, new_modes)
    return _COMPONENT_STAGES[component]


def _source_drift(source: RLSource, row: RegistryRow) -> SourceDrift | None:
    new = source.component_digests()
    changes: list[ComponentDrift] = []
    for component in _COMPONENT_DIGESTS:
        old_digest = getattr(row, component)
        new_digest = new.modes_digest if component == "modes_digest" else getattr(new, component)
        if old_digest == new_digest:
            continue
        unstamped = old_digest is None and component not in _NULLABLE_COMPONENTS
        changes.append(
            ComponentDrift(
                component=component,
                kind=DigestDriftKind.UNINITIALIZED if unstamped else DigestDriftKind.CHANGED,
                old_digest=old_digest,
                new_digest=new_digest,
                affected_stages=_component_stages(component, row.modes, new.modes),
            )
        )
    uninitialized = row.spec_digest is None
    if not changes and not uninitialized:
        return None
    return SourceDrift(
        source_id=source.source_id,
        status=row.status,
        uninitialized=uninitialized,
        changed_components=tuple(changes),
    )


def detect_spec_drift(
    db: AtlasDb,
    specs: Sequence[RLSource],
    git_commit_sha: str,
    *,
    detected_at: datetime | None = None,
) -> SpecDriftReport:
    """Report how main's declared specs differ from the digests stored in ``atlas_v2_source_registry``.

    Reads the registry through ``list_registry_rows``: ``get_registry_digests`` drops rows whose
    ``spec_digest`` is NULL and stringifies NULL component digests, which would hide the pre-stamp
    backfill rows this report must distinguish from real drift. No write transaction is opened, and
    neither ``revoke_stages``, ``update_registry_digests``, nor ``register_pending_source`` is called.
    """
    desired = {spec.source_id: spec for spec in specs}
    stored = {row.source_id: row for row in db.list_registry_rows()}

    source_drifts: list[SourceDrift] = []
    for source_id in sorted(desired):
        row = stored.get(source_id)
        if row is None:
            continue
        drift = _source_drift(desired[source_id], row)
        if drift is not None:
            source_drifts.append(drift)
    new_sources = tuple(sorted(source_id for source_id in desired if source_id not in stored))
    # Derived rows and rows already marked Removed are not removal candidates; full-catalog
    # spec_sync reconciliation skips the same rows.
    removed_sources = tuple(
        sorted(
            source_id
            for source_id, row in stored.items()
            if source_id not in desired and row.parent_source_id is None and row.status != SourceStatus.REMOVED
        )
    )
    return SpecDriftReport(
        git_commit_sha=git_commit_sha,
        detected_at=detected_at if detected_at is not None else datetime.now(UTC),
        sources_checked=len(desired),
        source_drifts=tuple(source_drifts),
        new_sources=new_sources,
        removed_sources=removed_sources,
    )


def format_drift_summary(report: SpecDriftReport) -> str:
    """Render a drift report as operator-readable lines (the CLI default without ``--json``)."""
    lines = [
        f"spec drift at {report.git_commit_sha[:10]} ({report.detected_at.isoformat()})",
        f"sources checked: {report.sources_checked}",
    ]
    if not report.has_drift:
        lines.append("no drift: stored registry digests match the declared specs")
    for source in report.source_drifts:
        if source.uninitialized:
            lines.append(f"{source.source_id} [{source.status.value}]: digests never stamped")
        for change in source.changed_components:
            stages = ",".join(stage.value for stage in change.affected_stages)
            lines.append(
                f"{source.source_id} [{source.status.value}]: {change.component} {change.kind.value} "
                f"{_short(change.old_digest)} -> {_short(change.new_digest)} (revokes {stages})"
            )
    for source_id in report.new_sources:
        lines.append(f"{source_id}: declared on main, missing from the registry")
    for source_id in report.removed_sources:
        lines.append(f"{source_id}: registered, no longer declared on main")
    if report.uninitialized_sources:
        lines.append(f"unstamped registered sources: {len(report.uninitialized_sources)}")
    return "\n".join(lines)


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
