# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The multiturnchat improve converter: pinned claimed rows, verbatim conversion."""

import hashlib
import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.tasktrove.multiturn_empty_pre_measurement import (
    CANDIDATE_CONTEXT_CHAR_LIMIT,
    SERVED_CONTEXT_CHAR_LIMIT,
)
from experiments.post_training.task_curation.datasets.tasktrove.multiturn_improve import (
    CANDIDATE_ROW_IDS,
    IMPROVE_ROW_CLAIMS,
    INGEST_CONVERTER,
    REPOSITORY,
    REVISION,
)
from experiments.post_training.task_curation.ingest_stages.improve_plan import ALLOWED_FIELD_PREFIXES
from experiments.post_training.task_curation.ingest_stages.ingest_config import ImprovementChange
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions

SERVED_REPOSITORY = (
    "open-athena/task-trove-laion-nemotron-gym-instruc-bc32107b-retained-df26ef1af7527db4d28eb27aaf6e256f91124cd2"
)
SERVED_REVISION = "8326df449788f1938bdb3e88fc5b570ac75787d7"
RULED_COUNT = 125
CANDIDATE_COUNT = 1856


def staged_row(doc_id: str, spec: str, *, task_sha256: str | None = None) -> RawRow:
    return RawRow(
        f"multiturn-improve-{doc_id}",
        Source(dataset="fixture", revision="0" * 40, row="tasks.parquet:0", importer_revision="v"),
        {"id": doc_id, "task_spec": spec, "task_sha256": task_sha256 or hashlib.sha256(spec.encode()).hexdigest()},
    )


@pytest.mark.data_integration
def test_claims_match_the_pinned_candidate_release() -> None:
    """The measured partition is a whole-population grader repair: the claims cover every
    candidate release row (the constants are the release's stable TaskSpec identities) and
    the ruled rows claim nothing (they are absent from the candidate)."""
    local = hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
    release_ids = {record["id"] for record in pq.read_table(local).to_pylist()}
    assert CANDIDATE_ROW_IDS == release_ids
    assert len(release_ids) == CANDIDATE_COUNT
    assert IMPROVE_ROW_CLAIMS[ImprovementChange.GRADER_REPAIR.value] == sorted(CANDIDATE_ROW_IDS)
    assert IMPROVE_ROW_CLAIMS[ImprovementChange.RULED_ROW_EXCLUSION.value] == []


def test_claims_use_the_stable_row_identity_keys() -> None:
    """The diff's claimed keys are the stable TaskSpec identities, not positional locators."""
    claims = IMPROVE_ROW_CLAIMS[ImprovementChange.GRADER_REPAIR.value]
    assert all(key.startswith("TaskTrove:laion__nemotron-gym-instruction-following-multiturnchat-v4-") for key in claims)
    assert len(set(claims)) == len(claims)


def test_converter_selects_every_staged_row() -> None:
    """The conservation diff partitions the full candidate population: nothing is deselected."""
    context = ConversionContext.__new__(ConversionContext)
    row = staged_row("fixture-a", json.dumps({"id": "fixture-a"}))
    assert INGEST_CONVERTER.select is not None
    assert INGEST_CONVERTER.select(row, context) is True


@pytest.mark.data_integration
def test_converter_binds_the_staged_identity() -> None:
    """One real candidate row converts verbatim at the pipeline's identity."""
    local = hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
    record = pq.read_table(local).slice(0, 1).to_pylist()[0]
    context = ConversionContext.__new__(ConversionContext)
    row = staged_row(record["id"], record["task_spec"])
    normalized = INGEST_CONVERTER.convert(row, context)
    assert normalized.task is not None
    assert normalized.task.id == row.id
    assert normalized.task.source.row == "tasks.parquet:0"
    assert normalized.task.grader.parameters["context_char_limit"] == CANDIDATE_CONTEXT_CHAR_LIMIT


@pytest.mark.data_integration
def test_converter_refuses_a_mismatched_hash() -> None:
    """A staged row whose bytes differ from its recorded hash refuses."""
    local = hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
    record = pq.read_table(local).slice(0, 1).to_pylist()[0]
    tampered = record["task_spec"][:-2] + "xx"
    context = ConversionContext.__new__(ConversionContext)
    with pytest.raises(ValueError, match="differs from its recorded content hash"):
        INGEST_CONVERTER.convert(staged_row(record["id"], tampered, task_sha256=record["task_sha256"]), context)


@pytest.mark.data_integration
def test_converter_refuses_a_mismatched_staged_identity() -> None:
    local = hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
    records = pq.read_table(local).slice(0, 2).to_pylist()
    context = ConversionContext.__new__(ConversionContext)
    other = TaskSpec.model_validate_json(records[1]["task_spec"])
    with pytest.raises(ValueError, match="id differs from its TaskSpec"):
        INGEST_CONVERTER.convert(staged_row(records[0]["id"], other.model_dump_json()), context)


@pytest.mark.data_integration
def test_measured_changed_paths_stay_inside_the_grader_surface() -> None:
    """The measured partition against the real pins (2026-12-01): every candidate row
    changes exactly the judge context limit, nothing else; the 125 ruled rows drop and no
    candidate row escapes the grader-repair allowed surface."""
    allowed = ALLOWED_FIELD_PREFIXES[ImprovementChange.GRADER_REPAIR]

    def allow_path(path: str) -> bool:
        return any(path == prefix or path.startswith(prefix + ".") for prefix in allowed)

    def walk(old, new, prefix=""):
        for key in sorted(set(old) | set(new)):
            current = f"{prefix}.{key}" if prefix else key
            left, right = old.get(key), new.get(key)
            if isinstance(left, dict) and isinstance(right, dict):
                yield from walk(left, right, current)
            elif left != right:
                yield current

    served_rows = {
        record["id"]: record
        for record in pq.read_table(
            hf_hub_download(SERVED_REPOSITORY, "tasks.parquet", repo_type="dataset", revision=SERVED_REVISION)
        ).to_pylist()
    }
    candidate_rows = {
        record["id"]: record
        for record in pq.read_table(
            hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
        ).to_pylist()
    }
    assert set(CANDIDATE_ROW_IDS) == set(candidate_rows)
    histogram = {}
    for identity, row in candidate_rows.items():
        served_document = json.loads(served_rows[identity]["task_spec"])
        candidate_document = json.loads(row["task_spec"])
        assert served_document["grader"]["parameters"]["context_char_limit"] == SERVED_CONTEXT_CHAR_LIMIT
        for path in walk(served_document, candidate_document):
            histogram[path] = histogram.get(path, 0) + 1
        bad = [path for path in walk(served_document, candidate_document) if not allow_path(path)]
        assert not bad, (identity, bad)
    assert histogram == {"grader.parameters.context_char_limit": CANDIDATE_COUNT}


def ruled_locators() -> set[str]:
    return {
        entry.task_id
        for entry in load_ruled_exclusions("TaskTrove:laion__nemotron-gym-instruction-following-multiturnchat-v4")
    }


@pytest.mark.data_integration
def test_the_dropped_rows_are_exactly_the_ruled_document_rows() -> None:
    """The candidate drops exactly the 125 ruled document rows: the served-minus-candidate
    identities translate through the served pin's own positional order to the ruled
    document's locators."""
    served = pq.read_table(
        hf_hub_download(SERVED_REPOSITORY, "tasks.parquet", repo_type="dataset", revision=SERVED_REVISION)
    ).to_pylist()
    candidate = pq.read_table(
        hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
    ).to_pylist()
    served_ids = {record["id"] for record in served}
    candidate_ids = {record["id"] for record in candidate}
    dropped = served_ids - candidate_ids
    assert len(dropped) == RULED_COUNT
    index = {record["id"]: position for position, record in enumerate(served)}
    dropped_locators = {f"tasks.parquet:{index[identity]}" for identity in dropped}
    assert dropped_locators == ruled_locators()
    assert not (candidate_ids - served_ids)
