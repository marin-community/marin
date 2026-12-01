# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen source-population selection shared by review and release workflows."""

from finestore.rl.curation import RuledTaskExclusion
from pydantic import BaseModel, Field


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
    retained_count: int = Field(ge=0)
    combined_drop_manifest_uri: str
    lexical_use: str
