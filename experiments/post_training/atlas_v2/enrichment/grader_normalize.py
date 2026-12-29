# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Async enrichment: grader_normalize (read-only cross-source grader consolidation report)."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    RLSource,
    SourceStatus,
    StageName,
)


@dataclass(frozen=True)
class ImproveMigrationPlan:
    source_id: str
    from_grader: str
    to_canonical_grader: str
    revoke_stage: StageName
    revoke_reason: str


@dataclass(frozen=True)
class GraderConsolidationProposal:
    capability_key: str
    canonical_grader: str
    duplicate_graders: list[str]
    migrations: list[ImproveMigrationPlan]


def _capability_key(source: RLSource) -> str:
    family = str(source.grader.config.get("family") or source.grader.grader_type.value).strip().lower()
    turns = str(source.grader.config.get("turns") or "single-turn").strip().lower()
    return f"{source.grader.grader_type.value}:{family}:{turns}"


def _grader_impl_id(source: RLSource) -> str:
    return f"{source.grader.name}@{source.grader.version}"


def propose_grader_consolidations(
    *,
    db: AtlasDb,
    specs: Sequence[RLSource],
    upstream_changed_sources: set[str] | None = None,
) -> list[GraderConsolidationProposal]:
    """Detect duplicate grader implementations across Available sources and emit report-only plans.

    Consolidation proposals are intentionally read-only: operators update the source
    declarations in a PR and let Stage 0 `spec_sync` revoke the edited sources rather than
    demoting live sources before their declarations change.
    """
    available_ids = {r.source_id for r in db.list_registry_rows() if r.status == SourceStatus.AVAILABLE}
    available_specs = [s for s in specs if s.source_id in available_ids]
    upstream_changed = upstream_changed_sources or set()

    by_cap: dict[str, list[RLSource]] = {}
    for spec in available_specs:
        by_cap.setdefault(_capability_key(spec), []).append(spec)

    proposals: list[GraderConsolidationProposal] = []
    for cap_key, group in sorted(by_cap.items()):
        impl_counts = Counter(_grader_impl_id(s) for s in group)
        if len(impl_counts) < 2:
            continue

        canonical = sorted(impl_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        duplicates = sorted(impl for impl in impl_counts if impl != canonical)

        migrations: list[ImproveMigrationPlan] = []
        for spec in sorted(group, key=lambda s: s.source_id):
            impl = _grader_impl_id(spec)
            if impl == canonical:
                continue
            revoke_stage = StageName.ARCHIVE if spec.source_id in upstream_changed else StageName.CONVERT
            migrations.append(
                ImproveMigrationPlan(
                    source_id=spec.source_id,
                    from_grader=impl,
                    to_canonical_grader=canonical,
                    revoke_stage=revoke_stage,
                    revoke_reason=f"grader_normalize: consolidate {impl} -> {canonical} ({cap_key})",
                )
            )
        proposals.append(
            GraderConsolidationProposal(
                capability_key=cap_key,
                canonical_grader=canonical,
                duplicate_graders=duplicates,
                migrations=migrations,
            )
        )
    return proposals
