# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthesized sealed-shaped SAMPLE-QC evidence for behavior tests.

The builder produces the same byte shapes the sealed ``sample_qc_receipts``
family carries — panel parquet, inventory evidence, batch attempt JSONs under
their identity digest, an observations records parquet, and the review
artifact record — so the receipt recompute and the replay harness run against
local files with no network or serving.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import (
    Confidence,
    Defect,
    Quality,
    ReferenceStatus,
    ReviewRecord,
    ReviewStatus,
    ReviewVerdict,
)
from taskcompendium.pipeline.sample_panel import SAMPLE_SEED

from experiments.post_training.task_curation.full_qc import REVIEW_RUBRIC, ReviewerVersion, local_reviewer
from experiments.post_training.task_curation.full_qc_inputs import task_contract
from experiments.post_training.task_curation.full_qc_review import RECORD_SCHEMA, REVIEW_BATCH_SIZE
from experiments.post_training.task_curation.review_quality import quality_result
from experiments.post_training.task_curation.sample_qc_artifacts import (
    SampleInventory,
    SamplePanel,
    SampleQCReview,
)


def conclusive_reviews(tasks: list[TaskSpec]) -> list[ReviewRecord]:
    """One clean conclusive review per task, in order."""
    return [
        ReviewRecord(task_id=task.id, status=ReviewStatus.REVIEWED, verdict=review_verdict(task.id), detail="")
        for task in tasks
    ]


def unavailable_reviews(tasks: list[TaskSpec]) -> list[ReviewRecord]:
    """One unavailable observation per task, in order."""
    return [
        ReviewRecord(task_id=task.id, status=ReviewStatus.UNAVAILABLE, verdict=None, detail="no judge response")
        for task in tasks
    ]


PANEL_SCHEMA = pa.schema(
    [("task_id", pa.string()), ("task_spec", pa.string()), ("runtime", pa.string())],
)


def review_verdict(
    task_id: str,
    *,
    quality: Quality = Quality.GOOD,
    confidence: Confidence = Confidence.HIGH,
    defects: tuple[Defect, ...] = (),
    reference: ReferenceStatus = ReferenceStatus.CONSISTENT,
    evidence: str = "The task, grader and reference agree.",
) -> ReviewVerdict:
    return ReviewVerdict(
        task_id=task_id,
        quality=quality,
        confidence=confidence,
        reference_status=reference,
        defects=list(defects),
        evidence=evidence,
    )


def pinned_reviewer_identity(version: ReviewerVersion = ReviewerVersion.V3, payload_revision: str = "4") -> dict:
    """The pinned reviewer profile's full serving identity, as sealed receipts record it.

    Receipts record the serving reviewer's identity, whose ``mode`` names the
    serving lane; the receipt recompute strips it before hashing the pin.
    """
    return {**local_reviewer(version, payload_revision=payload_revision).identity, "mode": "chat"}


def source_tasks(count: int) -> list[TaskSpec]:
    """``count`` distinct minimal text tasks with stable ids."""
    return [
        TaskSpec(
            id=f"fixture-source-{index:04d}",
            context=ConversationInput(events=(TextMessage(role="user", content=f"Question {index}: 2+{index}?"),)),
            environment_requirements=EnvironmentRequirements(),
            answer_type=AnswerType.TEXT,
            answer_format=PlainText(),
            grader=NoGrader(reason="fixture"),
            source=Source(dataset="fixture-source", revision="v1", row=str(index), importer_revision="1"),
        )
        for index in range(count)
    ]


def panel_rows(tasks: list[TaskSpec], runtimes: list[dict] | None = None) -> list[dict]:
    return [
        {
            "task_id": task.id,
            "task_spec": task.model_dump_json(),
            "runtime": json.dumps(runtime, sort_keys=True),
        }
        for task, runtime in zip(tasks, runtimes if runtimes is not None else [{} for _ in tasks], strict=True)
    ]


def write_panel(root: Path, source_id: str, tasks: list[TaskSpec], runtimes: list[dict] | None = None) -> SamplePanel:
    """Write the frozen panel parquet and its inventory evidence; return the panel pin."""
    panel_dir = root / "sample-panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(panel_rows(tasks, runtimes), key=lambda row: row["task_id"])
    panel_path = panel_dir / "panel.parquet"
    with panel_path.open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows, schema=PANEL_SCHEMA), stream)
    inventory = SampleInventory(
        source_id=source_id,
        dataset_id=f"open-athena/{source_id.split(':')[-1]}-taskspec",
        dataset_revision="0" * 40,
        converter_version="test-converter-v1",
        input_artifact=str(root / "input"),
        task_specs_sha256=canonical_sha256([row["task_spec"] for row in rows]),
        scanned_task_specs_sha256=canonical_sha256([row["task_spec"] for row in rows]),
        retained_tasks=len(rows),
        sample_seed=SAMPLE_SEED,
        sample_size=min(len(rows), 100),
        panel_path=str(panel_path),
        panel_sha256=file_sha256(panel_path),
        evidence_url=str(root / "summary.json"),
        oracle_tasks=0,
        execution_qualification="not_assessed",
    )
    (root / "summary.json").write_text(inventory.model_dump_json())
    return inventory.qc_panel()


def batch_digest(contracts: list[dict], reviewer: dict) -> str:
    """The batch directory name: the canonical identity of contracts, rubric and reviewer."""
    return canonical_sha256({"contracts": contracts, "rubric": asdict(REVIEW_RUBRIC), "reviewer": reviewer})


def batch_contracts(tasks: list[TaskSpec], runtimes: list[dict] | None = None) -> list[dict]:
    return [task_contract(task, runtime) for task, runtime in zip(tasks, runtimes or [{} for _ in tasks], strict=True)]


def write_batch_attempts(
    root: Path,
    tasks: list[TaskSpec],
    reviews: list[ReviewRecord],
    reviewer: dict,
    runtimes: list[dict] | None = None,
) -> list[str]:
    """Write one attempt JSON per review batch under its identity digest; return the receipt paths."""
    contracts = batch_contracts(tasks, runtimes)
    receipts = []
    for start in range(0, len(tasks), REVIEW_BATCH_SIZE):
        stop = start + REVIEW_BATCH_SIZE
        identity = {
            "contracts": contracts[start:stop],
            "rubric": asdict(REVIEW_RUBRIC),
            "reviewer": reviewer,
        }
        attempts_dir = root / "batches" / canonical_sha256(identity) / "attempts"
        attempts_dir.mkdir(parents=True, exist_ok=True)
        path = attempts_dir / f"{start:04d}.json"
        path.write_text(
            json.dumps(
                {
                    "identity": identity,
                    "reviews": [row.model_dump(mode="json") for row in reviews[start:stop]],
                    "attempts": [],
                }
            )
        )
        receipts.append(str(path))
    return receipts


def write_records(
    root: Path,
    tasks: list[TaskSpec],
    reviews: list[ReviewRecord],
    batch_receipts: list[str],
    runtimes: list[dict] | None = None,
) -> tuple[Path, str]:
    """Write the observations records parquet; return its path and sha256."""
    contracts = batch_contracts(tasks, runtimes)
    by_task = {row.task_id: row for row in reviews}
    rows = [
        {
            **contract,
            "review": by_task[contract["task_id"]].model_dump_json(),
            "batch_receipt": batch_receipts[index // REVIEW_BATCH_SIZE],
        }
        for index, contract in enumerate(contracts)
    ]
    records_path = root / "attempts" / "sealed" / "reviews.parquet"
    records_path.parent.mkdir(parents=True, exist_ok=True)
    with records_path.open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows, schema=RECORD_SCHEMA), stream)
    return records_path, file_sha256(records_path)


def write_review_artifact(
    root: Path,
    panel: SamplePanel,
    reviews: list[ReviewRecord],
    reviewer: dict,
    records_path: Path,
    records_sha256: str,
    batch_receipts: list[str],
) -> tuple[Path, SampleQCReview]:
    """Write the sampled review artifact record; return its path and the review."""
    review = SampleQCReview(
        path=str(root / "review"),
        panel=panel,
        reviewer=reviewer,
        rubric=asdict(REVIEW_RUBRIC),
        panel_coverage_complete=all(row.status is ReviewStatus.REVIEWED for row in reviews),
        attempted_count=len(reviews),
        result=quality_result(reviews),
        records_path=str(records_path),
        records_sha256=records_sha256,
        batch_receipts=batch_receipts,
    )
    review_path = root / "review"
    write_record(
        ArtifactRecord(
            output_path=str(review_path),
            result_type=result_type_name(SampleQCReview),
            result=review.result_payload(),
        )
    )
    return review_path, review


def sealed_row(
    root: Path,
    source_id: str,
    tasks: list[TaskSpec],
    reviews: list[ReviewRecord],
    reviewer: dict | None = None,
    runtimes: list[dict] | None = None,
) -> tuple[Path, dict]:
    """Build one sealed receipt row end to end: panel, batches, records, review artifact."""
    reviewer = reviewer if reviewer is not None else pinned_reviewer_identity()
    panel = write_panel(root, source_id, tasks, runtimes)
    batch_receipts = write_batch_attempts(root, tasks, reviews, reviewer, runtimes)
    records_path, records_sha256 = write_records(root, tasks, reviews, batch_receipts, runtimes)
    review_path, review = write_review_artifact(
        root, panel, reviews, reviewer, records_path, records_sha256, batch_receipts
    )
    return review_path, {
        "source_id": source_id,
        "artifact_sha256": hashlib.sha256((review_path / ".artifact.json").read_bytes()).hexdigest(),
        "review": review.model_dump(mode="json"),
        "missing_observations": [
            {
                "review": row.model_dump(mode="json"),
                "batch_receipt": {
                    "uri": batch_receipts[index // REVIEW_BATCH_SIZE],
                    "sha256": file_sha256(Path(batch_receipts[index // REVIEW_BATCH_SIZE])),
                },
            }
            for index, row in enumerate(reviews)
            if row.status is not ReviewStatus.REVIEWED
        ],
    }
