# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The sampled receipt recompute against synthesized sealed-shaped evidence."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.pipeline.models import ReviewRecord, ReviewStatus

from experiments.post_training.task_curation.sample_qc_artifacts import SampleQCReview
from experiments.post_training.task_curation.sample_qc_binding import SampleQCReceipt
from experiments.post_training.task_curation.sample_qc_receipts import sample_qc_receipt
from experiments.post_training.task_curation.tests.sample_qc_fixtures import (
    pinned_reviewer_identity,
    review_verdict,
    sealed_row,
    source_tasks,
)


def _conclusive(tasks):
    return [
        ReviewRecord(task_id=task.id, status=ReviewStatus.REVIEWED, verdict=review_verdict(task.id), detail="")
        for task in tasks
    ]


def _unavailable(tasks):
    return [
        ReviewRecord(task_id=task.id, status=ReviewStatus.UNAVAILABLE, verdict=None, detail="no judge response")
        for task in tasks
    ]


def _rewrite_records(records_path: Path, column: str, values) -> str:
    with records_path.open("rb") as stream:
        table = pq.read_table(stream)
    index = table.schema.get_field_index(column)
    table = table.set_column(index, column, pa.array(values, type=table.schema.field(index).type))
    with records_path.open("wb") as stream:
        pq.write_table(table, stream)
    return file_sha256(records_path)


def _repin_review(review_path: Path, review: SampleQCReview) -> None:
    write_record(
        ArtifactRecord(
            output_path=str(review_path),
            result_type=result_type_name(SampleQCReview),
            result=review.result_payload(),
        )
    )


def test_receipt_recomputes_from_its_observations(tmp_path):
    tasks = source_tasks(4)
    review_path, _ = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks))
    receipt = sample_qc_receipt(str(review_path))
    assert receipt.source_id == "Fixtures:demo"
    assert receipt.review.result.reviewed == 4
    assert receipt.review.result.verdict.value == "good"
    assert receipt.missing_observations == ()


def test_receipt_enumerates_missing_observations_with_batch_evidence(tmp_path):
    tasks = source_tasks(40)
    reviews = _conclusive(tasks[:38]) + _unavailable(tasks[38:])
    review_path, row = sealed_row(tmp_path, "Fixtures:demo", tasks, reviews)
    assert len(row["missing_observations"]) == 2
    receipt = sample_qc_receipt(str(review_path))
    assert {row.review.task_id for row in receipt.missing_observations} == {tasks[38].id, tasks[39].id}
    assert all(
        row.batch_receipt.uri in receipt.review.batch_receipts and row.batch_receipt.sha256
        for row in receipt.missing_observations
    )


def test_receipt_rejects_changed_observations(tmp_path):
    tasks = source_tasks(4)
    review_path, row = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks))
    records_path = Path(row["review"]["records_path"])
    _rewrite_records(records_path, "review", ["tampered" for _ in tasks])
    with pytest.raises(ValueError, match="changed after review"):
        sample_qc_receipt(str(review_path))


def test_receipt_rejects_observation_off_its_frozen_contract(tmp_path):
    tasks = source_tasks(4)
    review_path, row = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks))
    records_path = Path(row["review"]["records_path"])
    with records_path.open("rb") as stream:
        original = pq.read_table(stream)
    drifted = [sha + "0" for sha in original.column("task_sha256").to_pylist()]
    records_sha256 = _rewrite_records(records_path, "task_sha256", drifted)
    review = SampleQCReview.model_validate(row["review"])
    _repin_review(
        review_path,
        review.model_copy(update={"records_sha256": records_sha256}),
    )
    with pytest.raises(ValueError, match="differs from its frozen task/runtime contract"):
        sample_qc_receipt(str(review_path))


def test_receipt_rejects_an_unpinned_reviewer(tmp_path):
    tasks = source_tasks(4)
    reviewer = pinned_reviewer_identity()
    reviewer["temperature"] = 0.5
    review_path, _ = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks), reviewer=reviewer)
    with pytest.raises(ValueError, match="another reviewer or rubric"):
        sample_qc_receipt(str(review_path))


def test_receipt_requires_conclusive_coverage(tmp_path):
    tasks = source_tasks(40)
    reviews = _conclusive(tasks[:37]) + _unavailable(tasks[37:])
    review_path, _ = sealed_row(tmp_path, "Fixtures:demo", tasks, reviews)
    with pytest.raises(ValueError, match="at least 95% reviewed rows"):
        sample_qc_receipt(str(review_path))


def test_receipt_refuses_a_mismatched_source_identity(tmp_path):
    tasks = source_tasks(4)
    review_path, _ = sealed_row(tmp_path, "Fixtures:demo", tasks, _conclusive(tasks))
    receipt = sample_qc_receipt(str(review_path))
    with pytest.raises(ValueError, match="belongs to another source"):
        SampleQCReceipt.model_validate({**receipt.model_dump(mode="json"), "source_id": "Fixtures:other"})
