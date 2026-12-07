# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve class allowlist as code: re-entry stages and allowed changed fields."""


from pydantic import BaseModel, ConfigDict

from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestConfig,
    IngestMode,
    IngestStage,
)

REENTRY_STAGES: dict[ImprovementChange, IngestStage] = {
    ImprovementChange.ENVIRONMENT_REBUILD: IngestStage.STAGE_UPSTREAM,
    ImprovementChange.GRADER_REPAIR: IngestStage.STAGE_UPSTREAM,
    ImprovementChange.ROW_CONTENT_REPAIR: IngestStage.STAGE_UPSTREAM,
    ImprovementChange.RULED_ROW_EXCLUSION: IngestStage.CENSUS,
    ImprovementChange.BINDING_RECONCILIATION: IngestStage.CENSUS,
}
"""The earliest stage each class re-measures; earlier stages run as carry-forward verifiers.

A version-creating class re-stages the candidate release's bytes: its upstream differs from
the served pin once a row changes, so the parent's staged-bytes artifact cannot be provided
unchanged and STAGE_UPSTREAM must re-measure (coordinator ruling 2026-11-30; the carried
stages before its re-entry point are LICENSE alone). The row/binding classes change no
TaskSpec bytes and re-enter at CENSUS.
"""

ALLOWED_FIELD_PREFIXES: dict[ImprovementChange, tuple[str, ...]] = {
    ImprovementChange.ENVIRONMENT_REBUILD: (
        "environment_requirements.docker_build",
        "environment_requirements.docker_image",
        "grader.environment.docker_build",
        "grader.environment.docker_image",
        "grader.environment.packages_lock",
        "labels",
        "resources.oracle",
    ),
    ImprovementChange.GRADER_REPAIR: ("grader",),
    ImprovementChange.ROW_CONTENT_REPAIR: (),
    ImprovementChange.RULED_ROW_EXCLUSION: (),
    ImprovementChange.BINDING_RECONCILIATION: (),
}
"""TaskSpec field-path prefixes each class may change (DESIGN section 2).

An empty tuple means the class has no static prefix list: ``row-content-repair``
validates its diffs against the pinned rule's declared fields, and the row/binding
classes change no TaskSpec fields at all.
"""


class ImprovementPlan(BaseModel):
    """The execution plan derived from one reviewed config's allowlisted changes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    changes: tuple[ImprovementChange, ...]
    reentry_stage: IngestStage
    allowed_fields: dict[ImprovementChange, tuple[str, ...]]

    def re_measures(self, stage: IngestStage) -> bool:
        """Whether the graph re-measures this stage (at or after the re-entry point)."""
        order = list(IngestStage)
        return order.index(stage) >= order.index(self.reentry_stage)


def improve_plan(policy: IngestConfig) -> ImprovementPlan:
    """Derive the improve plan from a reviewed policy; anything else is a schema error."""
    if policy.mode is not IngestMode.IMPROVE or policy.improvement is None:
        raise ValueError("the improve plan requires an improve policy with a typed improvement block")
    changes = policy.improvement.changes
    order = list(IngestStage)
    reentry = min((REENTRY_STAGES[change] for change in changes), key=order.index)
    return ImprovementPlan(
        changes=changes,
        reentry_stage=reentry,
        allowed_fields={change: ALLOWED_FIELD_PREFIXES[change] for change in changes},
    )
