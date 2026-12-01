# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen source-population selection shared by review and release workflows."""

from finestore.rl.curation import RuledTaskExclusion
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImproveCounts(BaseModel):
    """The served→candidate row accounting an improve publication carries.

    An improve execution's candidate release drops its ruled rows before the
    retention selection runs, so the selection's own conservation identity (raw =
    retained + combined + ruled) cannot carry those drops — the ruled rows are
    absent from the selection's input. This block records the full served→candidate
    arithmetic beside the plan's counts instead of relaxing any sealed check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    served_count: int = Field(ge=0)
    """The served release's row count at the sealed improve-diff manifest."""
    candidate_count: int = Field(ge=0)
    """The candidate release's row count at the sealed improve-diff manifest."""
    ruled_dropped_at_candidate: int = Field(ge=0)
    """The ruled rows the candidate release dropped; the sealed improve-diff
    manifest's DROPPED_RULED entries witness each one."""

    @model_validator(mode="after")
    def _conserves(self) -> "ImproveCounts":
        if self.served_count != self.candidate_count + self.ruled_dropped_at_candidate:
            raise ValueError(
                "ImproveCounts does not conserve: served rows must equal candidate rows "
                "plus the ruled rows dropped at the candidate"
            )
        return self


class RetentionPlan(BaseModel):
    source_id: str
    source_dataset_id: str
    source_revision: str
    converter_revision: str
    converter_version: str
    input_artifact: str
    task_specs_sha256: str
    raw_count: int = Field(ge=0)
    combined_drop_count: int = Field(ge=0)
    ruled_drop_count: int = Field(default=0, ge=0)
    """Coordinator-ruled task exclusions dropped from the selection; a typed drop
    category beside the combined lexical/duplicate drops, zero on archived plans."""
    ruled_exclusions: tuple[RuledTaskExclusion, ...] = ()
    """The ruled exclusions' typed records, each carrying its typed reason and
    sealed evidence receipt; zero entries on archived plans."""
    ruled_applied_at_parent: tuple[RuledTaskExclusion, ...] = ()
    """Ruled exclusions the PARENT release's plan already applied: the rows left
    at the parent's publication, so this plan records them without dropping or
    shifting any count (ruling 2026-12-01). Kept out of the
    raw/retained/combined/ruled conservation — the parent's counts carried them."""
    improve_counts: ImproveCounts | None = None
    """The improve execution's ruled-drop accounting, beside the carried counts
    (ruling 2026-12-01): the candidate release already dropped the ruled rows
    before this publication's selection ran, so the plan's own counts cannot
    carry the drop. The block keeps the arithmetic auditable: served rows =
    candidate rows + ruled rows dropped at the candidate."""
    retained_count: int = Field(ge=0)
    combined_drop_manifest_uri: str
    lexical_use: str
