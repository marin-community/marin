# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Uncached ownership warnings at the entry to every Atlas build."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import SourceStatus

from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.source_owners import source_owner
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id


@dataclass(frozen=True)
class PendingWarning:
    source_id: str
    owner: str
    question: str = "does someone own this?"


def pending_warnings(
    sources: Mapping[str, RlDataSource], intake: Iterable[dict], lifecycle: Iterable[LifecycleRow] = ()
) -> tuple[PendingWarning, ...]:
    """Inventory Pending rows across configured sources and the intake queue."""
    configured = {canonical_source_id(source.info.id) for source in sources.values()}
    pending = {
        canonical_source_id(row["id"])
        for row in intake
        if row["status"] in {SourceStatus.PENDING, SourceStatus.AVAILABLE}
        and canonical_source_id(row["id"]) not in configured
    }
    pending.update(
        canonical_source_id(source.info.id) for source in sources.values() if source.status == SourceStatus.PENDING
    )
    stored = {row.id: row for row in lifecycle if row.status is SourceStatus.PENDING}
    pending.update(stored)
    warnings = []
    for source_id in sorted(pending):
        owner = source_owner(source_id)
        owner_name = owner.owner if owner else (stored[source_id].owner if source_id in stored else "UNOWNED")
        warnings.append(PendingWarning(source_id, owner_name or "UNOWNED"))
    return tuple(warnings)
