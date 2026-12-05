# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 0: spec_sync front-boundary reconciler."""

from collections.abc import Sequence

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    RevocationEvent,
    RLSource,
    StageName,
)


def run_spec_sync(
    db: AtlasDb,
    specs: Sequence[RLSource],
    git_commit_sha: str,
    on_main: bool,
) -> list[RevocationEvent]:
    """Diff desired RLSource specs against atlas_source_registry and revoke affected stages.

    No-op fast path performs zero DB writes when stored digests match desired specs.
    """
    desired = {s.source_id: s.component_digests() for s in specs}
    stored = db.get_registry_digests(list(desired.keys()))

    changed = {sid: d for sid, d in desired.items() if sid not in stored or stored[sid].spec_digest != d.spec_digest}
    if not changed:
        return []

    events: list[RevocationEvent] = []
    for source_id, new in changed.items():
        old = stored.get(source_id)
        if old is None:
            # Brand-new source; Stage 1 creates its registry row and records initial digests.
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
                digests=new,
                spec_commit_sha=git_commit_sha,
                on_main=on_main,
            )
            events.append(event)

    return events
