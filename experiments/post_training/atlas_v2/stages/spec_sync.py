# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 0: spec_sync front-boundary reconciler and report-only drift detection.

Converter changes are not drift. Atlas serves a source's archived converted tasks, so only the
upstream pin, environment, grader, and stage modes form the drift baseline.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from finestore.rl.status_taxonomy import DriftComponent

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    RegistryDigests,
    RegistryRow,
    RevocationEvent,
    RLSource,
    SourceDrift,
    SourceStatus,
    StageName,
    expand_cascade,
)

# Component digests that one spec change invalidates; `modes_digest` resolves per changed mode.
# `converter_digest` is deliberately absent: Atlas serves the archived converted tasks a source
# already produced, so the converter declared on main cannot invalidate CONVERT or anything after it.
_COMPONENT_STAGES: dict[str, tuple[StageName, ...]] = {
    # User ruling 2026-11-27: license is ingest-time provenance for a source_id, so an
    # upstream-pin revision of an existing source inherits its ingest-time license_check
    # receipt and re-enters at archive; only a new source_id runs a fresh license_check.
    "upstream_digest": (StageName.ARCHIVE,),
    "env_digest": (StageName.BUILD_ENV,),
    "grader_digest": (StageName.RUNTIME_CHECK,),
}

_COMPONENT_REASONS: dict[str, str] = {
    "upstream_digest": "upstream pin changed",
    "env_digest": "env_spec changed",
    "grader_digest": "grader changed",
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

_MODE_REASONS: dict[StageName, str] = {
    StageName.BUILD_ENV: "build_mode changed",
    StageName.RUNTIME_CHECK: "runtime_mode changed",
    StageName.QC_REVIEW: "qc_mode/qc_tier changed",
    StageName.DECONTAMINATE: "decontam_mode changed",
}

_SHORT_DIGEST_CHARS = 12

# Statuses that already take a source out of service, so its row is not a declaration gap to chase.
_OUT_OF_SERVICE_STATUSES = frozenset({SourceStatus.REMOVED, SourceStatus.EXCLUDED, SourceStatus.DEPRECATED})


class DigestDriftKind(StrEnum):
    """Why a stored component digest differs from the digest declared on main."""

    CHANGED = "changed_digest"
    UNINITIALIZED = "uninitialized_digest"


@dataclass(frozen=True)
class ComponentDrift:
    """One component digest difference between a declared spec and its registry row.

    ``affected_stages`` is the full set a real ``spec_sync`` revokes: the directly gated stage plus
    its downstream cascade, in pipeline order.
    """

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
class SourceDriftReport:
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
    """Report-only result of comparing main's declarations against the stored registry digests.

    ``new_sources`` are declared on the checked-out main with no registry row.
    ``undeclared_sources`` are in the catalog but not declared on the checked-out main. The bucket
    excludes derived rows and rows in the ``Removed``, ``Excluded`` or ``Deprecated`` statuses, so it
    names sources still in service that main no longer declares.
    """

    git_commit_sha: str
    detected_at: datetime
    sources_checked: int
    source_drifts: tuple[SourceDriftReport, ...] = ()
    new_sources: tuple[str, ...] = ()
    undeclared_sources: tuple[str, ...] = ()

    @property
    def has_drift(self) -> bool:
        """True when a stored digest changed, or the catalog and main disagree about which sources exist.

        Unstamped digests are reported for visibility but do not count as drift: they carry no
        baseline, so they cannot show that main moved away from what was ingested.
        """
        return bool(
            self.new_sources
            or self.undeclared_sources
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
            "undeclared_sources": list(self.undeclared_sources),
            "uninitialized_sources": list(self.uninitialized_sources),
        }


def _short(digest: str | None) -> str:
    return "unset" if digest is None else digest[:_SHORT_DIGEST_CHARS]


def _changed_mode_stages(old_modes: dict[str, str], new_modes: dict[str, str]) -> tuple[tuple[StageName, str], ...]:
    """Return the mode-gated stages whose mode keys changed, with the reason to record."""
    changed: dict[StageName, str] = {}
    for key, stage in _MODE_STAGES:
        if old_modes.get(key) != new_modes.get(key):
            changed.setdefault(stage, _MODE_REASONS[stage])
    return tuple(changed.items())


def _modes_affected_stages(old_modes: dict[str, str], new_modes: dict[str, str]) -> tuple[StageName, ...]:
    """Map a modes digest difference to the stages it touches, in pipeline order."""
    changed = {stage for stage, _ in _changed_mode_stages(old_modes, new_modes)}
    if not changed:
        # The stored row carries no recognizable mode keys, so every mode-gated stage is a candidate.
        changed = set(_MODE_REASONS)
    return tuple(stage for stage in PER_SOURCE_STAGES if stage in changed)


def _component_stages(component: str, old_modes: dict[str, str], new_modes: dict[str, str]) -> tuple[StageName, ...]:
    """Return every stage a real spec_sync revokes for one component, downstream cascade included."""
    direct = (
        _modes_affected_stages(old_modes, new_modes) if component == "modes_digest" else _COMPONENT_STAGES[component]
    )
    return tuple(expand_cascade(direct))


def _source_drift(source: RLSource, row: RegistryRow) -> SourceDriftReport | None:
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
    return SourceDriftReport(
        source_id=source.source_id,
        status=row.status,
        uninitialized=uninitialized,
        changed_components=tuple(changes),
    )


def _is_undeclared_row(row: RegistryRow, desired: Mapping[str, RLSource]) -> bool:
    """A registered row is undeclared when main does not declare it and it is neither derived nor retired.

    ``Removed``, ``Excluded`` and ``Deprecated`` rows are already out of service, so they never count
    as a declaration gap and a full sync leaves their status alone.
    """
    return row.source_id not in desired and row.parent_source_id is None and row.status not in _OUT_OF_SERVICE_STATUSES


def detect_spec_drift(
    db: AtlasDb,
    specs: Sequence[RLSource],
    git_commit_sha: str,
    *,
    detected_at: datetime | None = None,
    source_ids: Sequence[str] | None = None,
) -> SpecDriftReport:
    """Return how main's declared specs differ from the component digests stored in the registry.

    ``source_ids`` is the operator's filtered request. A filtered run loads only those declarations, so
    it can only judge the registry rows it asked about; every other registered source would otherwise
    be listed as undeclared. Without it the comparison covers the whole catalog.

    The comparison only reads: it opens no write transaction and leaves digests, receipts,
    statuses, and audit events unchanged.
    """
    desired = {spec.source_id: spec for spec in specs}
    scope = set(source_ids) if source_ids is not None else None
    # get_registry_digests would drop spec_digest IS NULL rows and stringify NULL component
    # digests, hiding the backfilled rows this report distinguishes from real drift.
    stored = {row.source_id: row for row in db.list_registry_rows()}

    source_drifts: list[SourceDriftReport] = []
    for source_id in sorted(desired):
        row = stored.get(source_id)
        if row is None:
            continue
        drift = _source_drift(desired[source_id], row)
        if drift is not None:
            source_drifts.append(drift)
    new_sources = tuple(sorted(source_id for source_id in desired if source_id not in stored))
    undeclared_sources = tuple(
        sorted(
            row.source_id
            for row in stored.values()
            if _is_undeclared_row(row, desired) and (scope is None or row.source_id in scope)
        )
    )
    return SpecDriftReport(
        git_commit_sha=git_commit_sha,
        detected_at=detected_at if detected_at is not None else datetime.now(UTC),
        sources_checked=len(desired),
        source_drifts=tuple(source_drifts),
        new_sources=new_sources,
        undeclared_sources=undeclared_sources,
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
    for source_id in report.undeclared_sources:
        lines.append(f"{source_id}: in the catalog, not declared on main")
    if report.uninitialized_sources:
        lines.append(f"unstamped registered sources: {len(report.uninitialized_sources)}")
    return "\n".join(lines)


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
    ``snapshot_db``), non-derived registry rows absent from ``specs`` that are still in
    service are marked ``Removed`` and revoked.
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
            if not _is_undeclared_row(row, desired):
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
