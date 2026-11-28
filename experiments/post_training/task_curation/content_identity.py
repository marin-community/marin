# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed per-task byte-identity between two conversions of one pinned population.

A population re-measurement can re-serialize the same TaskSpec bytes into a
different artifact layout, changing the artifact-level ``task_specs_sha256``
without changing any task. This module records when that happened: a receipt
binding the two artifact digests to a verified per-task byte-hash equality.
Archived evidence pinned to the original artifact stays valid for the reissued
one through such a receipt; any differing task refuses the receipt, so the
equality is exact or absent.
"""

from finestore.rl.source_identity import SourceId
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PopulationDigest(BaseModel):
    """One converted population's artifact pin and its own content digest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact: str
    task_specs_sha256: str
    task_count: int


class ContentIdentityReceipt(BaseModel):
    """Per-task TaskSpec byte-hash equality between two conversions of one pin.

    ``identity_sha256`` digests the sorted task-id to TaskSpec-byte-hash map the
    builder verified identical on both sides. The bound digest pair is exact:
    archived evidence may ride the reissued population only when its recorded
    digest and the lineage's input digest are exactly this pair.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: SourceId
    dataset_id: str
    dataset_revision: str
    original: PopulationDigest
    reissued: PopulationDigest
    identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_url: str

    @model_validator(mode="after")
    def _same_population(self) -> "ContentIdentityReceipt":
        if self.original.task_count != self.reissued.task_count:
            raise ValueError(f"Content identity requires equal task counts: {self.source_id}")
        return self

    def binds(self, source_id: str, left_sha256: str, right_sha256: str) -> bool:
        """Whether this receipt binds exactly this source's digest pair."""
        if source_id != self.source_id:
            return False
        return {left_sha256, right_sha256} == {self.original.task_specs_sha256, self.reissued.task_specs_sha256}
