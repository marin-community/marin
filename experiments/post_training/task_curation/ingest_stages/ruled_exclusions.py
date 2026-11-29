# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The checked-in ruled task-exclusion document consumed by the ingest stages.

A coordinator ruling may waive one task's backend controls: the sampled
controls skip the ruled task and replace it with the next same-stratum task
in the original seeded order. The exclusions bind through this checked-in
document — reusing the release agent's ``RuledTaskExclusion`` schema (task
id, typed reason, ruling text, evidence receipt URIs and sha256) — and every
consumer derives from it, never from run artifacts.

The document lives beside the stage code and is hash-attested by the checkout
witness; its evidence entries point at the sealed refused-controls receipts
the ruling names.
"""

import json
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
    """The checked-in ruled-exclusion document; an absent file means no rulings."""
    if not DOCUMENT_PATH.exists():
        return RuledExclusionDocument()
    return RuledExclusionDocument.model_validate_json(DOCUMENT_PATH.read_bytes())


def load_ruled_exclusions(source_id: str) -> tuple[RuledTaskExclusion, ...]:
    """The coordinator-ruled exclusions for one source, from the checked-in document."""
    return ruled_exclusion_document().sources.get(source_id, ())


def ruled_excluded_task_ids(source_id: str) -> frozenset[str]:
    """The task ids ruled excluded for one source."""
    return frozenset(entry.task_id for entry in load_ruled_exclusions(source_id))


def load_document_bytes() -> bytes:
    """The checked-in document's raw bytes."""
    return DOCUMENT_PATH.read_bytes() if DOCUMENT_PATH.exists() else b""


def dump_document(document: RuledExclusionDocument) -> None:
    """Write the ruled-exclusion document (landing preparation; never run-side)."""
    DOCUMENT_PATH.write_text(json.dumps(json.loads(document.model_dump_json()), indent=2) + "\n")
