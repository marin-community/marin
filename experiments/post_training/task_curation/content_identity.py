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

import argparse
import json
import logging
from pathlib import Path

import pyarrow as pa
from finestore.rl.registry_reference import read_registry_json
from finestore.rl.source_identity import SourceId
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rigging.filesystem.s3_compat import configure_coreweave_s3

LOGGER = logging.getLogger(__name__)

CONTENT_IDENTITY_RECEIPTS_PATH = Path(__file__).with_name("datasets") / "content_identity_receipts.json"

TASK_DIGEST_SCHEMA = pa.schema(
    [("task_id", pa.string()), ("original_sha256", pa.string()), ("reissued_sha256", pa.string())]
)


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


def _counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def read_content_identity_receipts(
    path: Path = CONTENT_IDENTITY_RECEIPTS_PATH,
    *,
    load_json=read_registry_json,
) -> dict[str, ContentIdentityReceipt]:
    """Load the pinned content-identity receipts through their registry reference."""
    return {source_id: ContentIdentityReceipt.model_validate(record) for source_id, record in load_json(path).items()}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--original-artifact", required=True)
    parser.add_argument("--reissued-artifact", required=True)
    parser.add_argument("--evidence-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    receipt = build_identity_receipt(
        args.source_id,
        args.dataset_id,
        args.dataset_revision,
        args.original_artifact,
        args.reissued_artifact,
        args.evidence_url,
    )
    args.output.write_text(json.dumps(receipt.model_dump(mode="json"), indent=2) + "\n")
    print(json.dumps({"source_id": receipt.source_id, "identity_sha256": receipt.identity_sha256}))


if __name__ == "__main__":
    main()
