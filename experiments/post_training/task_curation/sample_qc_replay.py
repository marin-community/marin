# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a sealed SAMPLE-QC receipt against its sealed request cache.

Every review is served from the sealed batch evidence: the reviewer session is
fail-closed, so a task the cache cannot answer aborts the replay instead of
submitting a live request. The replay also proves the ported machinery names
the sealed evidence identically — each batch's canonical identity digest must
equal the digest the sealed batch URI was filed under — and that the replayed
observations and recomputed Result equal the sealed receipt's.
"""

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.models import ReviewRecord, ReviewStatus
from taskcompendium.pipeline.review import ReviewBatchResult

from experiments.post_training.task_curation.full_qc import REVIEW_RUBRIC
from experiments.post_training.task_curation.full_qc_review import (
    REVIEW_BATCH_SIZE,
    ContractBatch,
    review_batch,
    write_observations,
)
from experiments.post_training.task_curation.review_quality import quality_result
from experiments.post_training.task_curation.sample_qc import panel_tasks
from experiments.post_training.task_curation.sample_qc_artifacts import SamplePanel, SampleQCReview

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheBackedReviewer:
    """Serve every review from the sealed batch evidence; never submit a request."""

    identity_payload: dict[str, Any]
    evidence: dict[str, ReviewRecord]

    @property
    def identity(self) -> dict[str, Any]:
        return self.identity_payload

    def review(
        self,
        tasks,
        rubric,
        *,
        originals=None,
        cached=None,
    ) -> ReviewBatchResult:
        served = []
        for task in tasks:
            record = self.evidence.get(task.id)
            if record is None:
                raise ValueError(f"The sealed request cache cannot answer task {task.id}")
            served.append(record)
        return ReviewBatchResult(served, [])

    def read_cache(self, batches, rubric):
        return [None] * len(batches)


def _batch_digest(uri: str) -> str:
    """The identity digest a batch receipt URI was filed under."""
    return StoragePath(uri).parent.parent.name


def load_batch_evidence(receipt: dict) -> dict[str, ReviewRecord]:
    """Verify each sealed batch's self-describing identity and collect its task reviews."""
    evidence: dict[str, ReviewRecord] = {}
    for uri in receipt["review"]["batch_receipts"]:
        payload = json.loads(StoragePath(uri).read_text())
        if canonical_sha256(payload["identity"]) != _batch_digest(uri):
            raise ValueError(f"Sealed batch evidence does not match its identity digest: {uri}")
        for row in payload["reviews"]:
            record = ReviewRecord.model_validate_json(json.dumps(row))
            previous = evidence.get(record.task_id)
            if previous is not None and previous != record:
                raise ValueError(f"Sealed batch evidence disagrees about task {record.task_id}: {uri}")
            evidence[record.task_id] = record
    return evidence


def _verify_batch_naming(receipt: dict, tasks, contracts) -> None:
    """The replayed batches must carry the sealed identity digests, in the sealed order."""
    sealed = [_batch_digest(uri) for uri in receipt["review"]["batch_receipts"]]
    replayed = []
    for start in range(0, len(tasks), REVIEW_BATCH_SIZE):
        identity = {
            "contracts": contracts[start : start + REVIEW_BATCH_SIZE],
            "rubric": receipt["review"]["rubric"],
            "reviewer": receipt["review"]["reviewer"],
        }
        replayed.append(canonical_sha256(identity))
    if sealed != replayed:
        raise ValueError(
            "The replayed batch identities do not name the sealed evidence: "
            f"sealed={sealed[:2]}... replayed={replayed[:2]}..."
        )


def replay_receipt(receipt: dict, output: StoragePath) -> dict:
    """Re-review the sealed panel from the sealed request cache and compare every artifact.

    Returns a summary of the replay; every step raises rather than serving a
    live request when the sealed evidence cannot answer the machinery.
    """
    review = receipt["review"]
    panel = SamplePanel.model_validate(review["panel"])
    tasks, contracts = panel_tasks(panel)
    evidence = load_batch_evidence(receipt)
    unanswered = sorted({task.id for task in tasks} - set(evidence))
    if unanswered:
        raise ValueError(f"The sealed request cache cannot answer {len(unanswered)} panel tasks: {unanswered[:3]}")
    _verify_batch_naming(receipt, tasks, contracts)

    reviewer = CacheBackedReviewer(review["reviewer"], evidence)

    def batches():
        for start in range(0, len(tasks), REVIEW_BATCH_SIZE):
            batch = ContractBatch(
                start // REVIEW_BATCH_SIZE,
                tasks[start : start + REVIEW_BATCH_SIZE],
                contracts[start : start + REVIEW_BATCH_SIZE],
            )
            reviews, receipt_uri = review_batch(batch.tasks, batch.contracts, REVIEW_RUBRIC, reviewer, output)
            yield batch, reviews, receipt_uri

    observations = write_observations(str(output), batches())
    produced = SampleQCReview(
        path=str(observations.records_path.parent),
        panel=panel,
        reviewer=review["reviewer"],
        rubric=review["rubric"],
        panel_coverage_complete=all(row.status is ReviewStatus.REVIEWED for row in observations.reviews),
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
        "%s: replayed %d observations; result %s (issues %d/%d reviewed)",
        receipt["source_id"],
        len(observations.reviews),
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


def _read_records(records_path: str) -> dict[str, dict]:
    with StoragePath(records_path).open("rb") as stream:
        return {row["task_id"]: row for row in pq.read_table(stream).to_pylist()}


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
