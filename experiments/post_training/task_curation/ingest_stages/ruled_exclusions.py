# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The checked-in ruled task-exclusion document consumed by the ingest stages.

A coordinator ruling may rule a task out of a source's qualification on a
measured task-level defect: the backend stage waives the task's sampled
controls and replaces them with the next same-stratum task in seeded order,
and the retained publication drops the task from the selection as a typed
plan drop. The exclusions bind through this checked-in document — reusing
the ``RuledTaskExclusion`` schema from ``finestore.rl.curation`` that the
release flow's replacement already carries (task id, typed reason,
ruling text, evidence receipt URIs and sha256) — and every consumer derives
from it, never from run artifacts.

The document lives beside the stage code and is hash-attested by the checkout
witness; its evidence entries point at the sealed refused-controls receipts
the ruling names.
"""

from functools import cache
from pathlib import Path

from finestore.rl.curation import RuledTaskExclusion
from pydantic import BaseModel, ConfigDict, Field, model_validator

HERE = Path(__file__).parent
DOCUMENT_PATH = HERE / "ruled_task_exclusions.json"


class RuledExclusionDocument(BaseModel):
    """The checked-in ruled-exclusion document, keyed by canonical source id."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sources: dict[str, tuple[RuledTaskExclusion, ...]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def one_entry_per_task(self):
        seen: set[str] = set()
        for entries in self.sources.values():
            for entry in entries:
                if entry.task_id in seen:
                    raise ValueError(f"ruled exclusion document repeats task {entry.task_id}")
                seen.add(entry.task_id)
        return self


@cache
def ruled_exclusion_document() -> RuledExclusionDocument:
    """The checked-in ruled-exclusion document; its absence is a packaging error."""
    if not DOCUMENT_PATH.exists():
        raise FileNotFoundError(f"The checked-in ruled-exclusion document is missing: {DOCUMENT_PATH}")
    return RuledExclusionDocument.model_validate_json(DOCUMENT_PATH.read_bytes())


def load_ruled_exclusions(source_id: str) -> tuple[RuledTaskExclusion, ...]:
    """The coordinator-ruled exclusions for one source, from the checked-in document."""
    return ruled_exclusion_document().sources.get(source_id, ())
