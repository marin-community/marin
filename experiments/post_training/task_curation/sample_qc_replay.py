# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a sealed SAMPLE-QC receipt against its sealed request cache.

The replay serves every review from the sealed batch evidence — the receipts'
own batch attempt payloads, whose identity digests the replay recomputes. The
serving is fail-closed: a task the sealed cache cannot answer aborts the
replay instead of submitting a live request.

The sealed panels are schema-vintage artifacts (the sealed branch serialized
TaskSpecs under the pre-0.31 field names), so the replay consumes the sealed
contracts and review records exactly as receipted, without re-parsing sealed
TaskSpec bytes; the live lane keeps its own TaskSpec-keyed review path.
"""

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.models import ReviewRecord, ReviewStatus

from experiments.post_training.task_curation.full_qc_review import write_observations
from experiments.post_training.task_curation.review_quality import quality_result
from experiments.post_training.task_curation.sample_qc_artifacts import (
    SampleInventory,
    SamplePanel,
    SampleQCReview,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SealedBatch:
    """One sealed batch's contracts, digest and receipt URI."""

    index: int
    contracts: list[dict]
    digest: str
    uri: str


def _batch_digest(uri: str) -> str:
    """The identity digest a batch receipt URI was filed under."""
    return StoragePath(uri).parent.parent.name


def _load_sealed_batches(receipt: dict) -> tuple[list[SealedBatch], dict[str, ReviewRecord]]:
    """Verify every sealed batch's self-describing identity; collect its evidence.

    Each batch attempt payload carries the identity the sealed run filed it
    under — contracts, rubric and reviewer — and the batch URI's directory name
    is that identity's digest. A payload that disagrees with its URI, with the
    receipt's pins, or with another batch's evidence about the same task
    refuses the replay.
    """
    review = receipt["review"]
    batches: list[SealedBatch] = []
    evidence: dict[str, ReviewRecord] = {}
    for index, uri in enumerate(review["batch_receipts"]):
        payload = json.loads(StoragePath(uri).read_text())
        identity = payload["identity"]
        if canonical_sha256(identity) != _batch_digest(uri):
            raise ValueError(f"Sealed batch evidence does not match its identity digest: {uri}")
        if identity["rubric"] != review["rubric"] or identity["reviewer"] != review["reviewer"]:
            raise ValueError(f"Sealed batch identity disagrees with the receipt's pins: {uri}")
        for row in payload["reviews"]:
            record = ReviewRecord.model_validate_json(json.dumps(row))
            previous = evidence.get(record.task_id)
            if previous is not None and previous != record:
                raise ValueError(f"Sealed batch evidence disagrees about task {record.task_id}: {uri}")
            evidence[record.task_id] = record
        batches.append(SealedBatch(index, identity["contracts"], canonical_sha256(identity), uri))
    return batches, evidence


def _verify_panel(panel: SamplePanel) -> dict[str, dict]:
    """Check the frozen panel's bytes and inventory evidence; return its task rows."""
    if SampleInventory.model_validate_json(StoragePath(panel.evidence_url).read_text()).qc_panel() != panel:
        raise ValueError(f"Sample panel differs from its complete-population census: {panel.source_id}")
    path = StoragePath(panel.panel_path)
    if file_sha256(path) != panel.panel_sha256:
        raise ValueError(f"Frozen sample panel changed: {panel.source_id}")
    with path.open("rb") as stream:
        return {row["task_id"]: row for row in pq.read_table(stream).to_pylist()}


def replay_receipt(receipt: dict, output: StoragePath) -> dict:
    """Re-review the sealed panel from the sealed request cache and compare every artifact.

    Returns a summary of the replay; every step raises rather than serving a
    live request when the sealed evidence cannot answer the machinery.
    """
    review = receipt["review"]
    panel = SamplePanel.model_validate(review["panel"])
    panel_rows = _verify_panel(panel)
    batches, evidence = _load_sealed_batches(receipt)
    covered = [contract["task_id"] for batch in batches for contract in batch.contracts]
    if len(covered) != len(panel_rows) or set(covered) != set(panel_rows) or len(set(covered)) != len(covered):
        raise ValueError(f"Sealed batch evidence does not cover the frozen panel exactly once: {panel.source_id}")
    unanswered = sorted(set(covered) - set(evidence))
    if unanswered:
        raise ValueError(f"The sealed request cache cannot answer {len(unanswered)} panel tasks: {unanswered[:3]}")

    def batches_to_write():
        for batch in batches:
            reviews = []
            for contract in batch.contracts:
                record = evidence.get(contract["task_id"])
                if record is None:
                    raise ValueError(f"The sealed request cache cannot answer task {contract['task_id']}")
                if record.task_id != contract["task_id"]:
                    raise ValueError(f"Sealed review belongs to another contract: {record.task_id}")
                reviews.append(record)
            # The replayed attempt file carries the same identity payload the
            # sealed batch filed, so the receipt's batch digests stay valid.
            yield batch, reviews, _write_replayed_batch(output, batch, reviews, review["rubric"], review["reviewer"])

    observations = write_observations(str(output), batches_to_write())
    produced = SampleQCReview(
        path=str(observations.records_path.parent),
        panel=panel,
        reviewer=review["reviewer"],
        rubric=review["rubric"],
        panel_coverage_complete=all(record.status is ReviewStatus.REVIEWED for record in observations.reviews),
        attempted_count=len(observations.reviews),
        result=quality_result(observations.reviews),
        records_path=str(observations.records_path),
        records_sha256=file_sha256(observations.records_path),
        batch_receipts=observations.batch_receipts,
    )
    sealed = SampleQCReview.model_validate(review)
    if produced.result != sealed.result:
        raise ValueError(f"Replayed Result differs from the sealed receipt: {receipt['source_id']}")
    if (
        produced.attempted_count != sealed.attempted_count
        or produced.panel_coverage_complete != sealed.panel_coverage_complete
        or produced.rubric != sealed.rubric
        or produced.reviewer != sealed.reviewer
    ):
        raise ValueError(f"Replayed review differs from the sealed receipt: {receipt['source_id']}")
    _verify_records_equal(sealed, produced, receipt["source_id"])
    LOGGER.info(
        "%s: replayed %d observations from %d sealed batches; result %s (issues %d/%d reviewed)",
        receipt["source_id"],
        len(observations.reviews),
        len(batches),
        produced.result.verdict,
        produced.result.issue_count,
        produced.result.reviewed,
    )
    return {
        "source_id": receipt["source_id"],
        "attempted_count": produced.attempted_count,
        "panel_coverage_complete": produced.panel_coverage_complete,
        "verdict": produced.result.verdict,
        "issue_count": produced.result.issue_count,
        "reviewed": produced.result.reviewed,
        "unavailable_count": produced.result.unavailable_count,
        "records_path": produced.records_path,
    }


def _write_replayed_batch(
    output: StoragePath, batch: Any, reviews: list[ReviewRecord], rubric: dict, reviewer: dict
) -> str:
    """File one replayed batch under its sealed identity digest with a fresh attempt file."""
    identity = {"contracts": batch.contracts, "rubric": rubric, "reviewer": reviewer}
    if canonical_sha256(identity) != batch.digest:
        raise ValueError(f"Replayed batch identity does not name the sealed evidence: {batch.uri}")
    path = StoragePath(output) / "batches" / batch.digest / "attempts" / f"{uuid4().hex}.json"
    with path.open("w", auto_mkdir=True) as stream:
        json.dump(
            {
                "identity": identity,
                "reviews": [record.model_dump(mode="json") for record in reviews],
                "attempts": [],
            },
            stream,
            ensure_ascii=False,
        )
    return str(path)


def _verify_records_equal(sealed: SampleQCReview, produced: SampleQCReview, source_id: str) -> None:
    """Every replayed observation must equal its sealed record byte for byte."""
    if file_sha256(StoragePath(sealed.records_path)) != sealed.records_sha256:
        raise ValueError(f"Sealed observations changed after review: {source_id}")
    sealed_rows = _read_records(sealed.records_path)
    produced_rows = _read_records(produced.records_path)
    if set(sealed_rows) != set(produced_rows):
        raise ValueError(f"Replayed observations cover different tasks than the sealed records: {source_id}")
    for task_id, sealed_row in sealed_rows.items():
        produced_row = produced_rows[task_id]
        content = ("task_sha256", "runtime_sha256", "review")
        if tuple(produced_row[key] for key in content) != tuple(sealed_row[key] for key in content):
            raise ValueError(f"Replayed observation differs from the sealed record for {task_id}: {source_id}")


def _read_records(records_path: str) -> dict[str, dict]:
    with StoragePath(records_path).open("rb") as stream:
        return {row["task_id"]: row for row in pq.read_table(stream).to_pylist()}


def _load_receipt_shard(reference: str, sha256: str | None) -> dict:
    """Load one registry shard from a storage path or a pinned ``hf://`` reference.

    ``hf://<repo>@<revision>/<path>`` fetches through the Hugging Face hub;
    ``sha256`` is required there so the replay pins the exact bytes it reads.
    """
    if not reference.startswith("hf://"):
        return json.loads(StoragePath(reference).read_text())
    repo, rest = reference[len("hf://") :].split("@", 1)
    revision, path = rest.split("/", 1)
    if sha256 is None:
        raise ValueError("A pinned registry shard requires --receipt-sha256")
    download = hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision, filename=path)
    with open(download, "rb") as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Registry shard changed against its pin: {reference}")
    return json.loads(data)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt-shard",
        required=True,
        help="Registry shard: a storage path or hf://<repo>@<revision>/<path>",
    )
    parser.add_argument("--receipt-sha256", help="Required shard sha256 for an hf:// reference")
    parser.add_argument("--source", required=True, help="Canonical source ID whose receipt to replay")
    parser.add_argument("--output", required=True, help="Scratch root for the replayed review batches")
    parser.add_argument("--evidence-output", help="Write the replay summary JSON here when set")
    args = parser.parse_args()
    configure_coreweave_s3()
    row = _load_receipt_shard(args.receipt_shard, args.receipt_sha256)[args.source]
    summary = replay_receipt(row, StoragePath(args.output))
    if args.evidence_output:
        StoragePath(args.evidence_output).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
