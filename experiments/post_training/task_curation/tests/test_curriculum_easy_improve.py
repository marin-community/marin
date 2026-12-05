# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The curriculum-easy improve: a whole-population environment rebuild plus the 48-row
ruled exclusion at the served v1 pin (#12695)."""

import hashlib
import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.tasktrove.curriculum_easy_improve import (
    CANDIDATE_ROW_IDS,
    IMPROVE_ROW_CLAIMS,
    INGEST_CONVERTER,
    REPOSITORY,
    REVISION,
)
from experiments.post_training.task_curation.ingest_stages.improve_plan import ALLOWED_FIELD_PREFIXES
from experiments.post_training.task_curation.ingest_stages.ingest_config import ImprovementChange
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions

SERVED_REPOSITORY = "open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-retained-20261116-v1"
SERVED_REVISION = "7a71017f7c78bfc7938a42e28709467fa0b08908"
V2_REPOSITORY = "open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-retained-20261202-v2"
V2_REVISION = "f61abc3d9ce9ef53f4eaeda9e9cd4399e877a2cc"
RULED_SOURCE = "TaskTrove:DCAgent__exp_rpt_curriculum-easy"
RULED_COUNT = 48
AUDIT_COUNT = 17
CONTROL_COUNT = 6
CANDIDATE_COUNT = 457


def staged_row(doc_id: str, spec: str, *, task_sha256: str | None = None) -> RawRow:
    return RawRow(
        f"curriculum-easy-improve-{doc_id}",
        Source(dataset="fixture", revision="0" * 40, row="tasks.parquet:0", importer_revision="v"),
        {"id": doc_id, "task_spec": spec, "task_sha256": task_sha256 or hashlib.sha256(spec.encode()).hexdigest()},
    )


def rows(repository: str, revision: str) -> list[dict]:
    local = hf_hub_download(repository, "tasks.parquet", repo_type="dataset", revision=revision)
    return pq.read_table(local).to_pylist()


@pytest.mark.data_integration
def test_the_candidate_release_is_the_v2_bytes_minus_the_audit_and_control_rows() -> None:
    """The candidate pin's rows are the run-consumed v2 release's own rows minus the 17
    audit rows and the 6 control-verified grader defects, byte-identical; the ruled
    document binds the served pin's positional locators, which is where all 48 drops
    are recorded."""
    served = {record["id"]: record for record in rows(SERVED_REPOSITORY, SERVED_REVISION)}
    v2 = {record["id"]: record for record in rows(V2_REPOSITORY, V2_REVISION)}
    candidate = rows(REPOSITORY, REVISION)
    assert len(candidate) == CANDIDATE_COUNT
    assert CANDIDATE_ROW_IDS == {record["id"] for record in candidate}
    for record in candidate:
        assert record["task_sha256"] == v2[record["id"]]["task_sha256"]
    # Every candidate row descends from a served row: no new population.
    assert set(record["id"] for record in candidate) <= set(served)


@pytest.mark.data_integration
def test_the_ruled_document_carries_exactly_the_48_measured_drops() -> None:
    """48 ruled rows: the 17 #105 control-audit rows (comment 7410691106), the 6
    control-verified grader defects (ruling message c37ae47a), and the 25 prior
    f3/env drops #12843 promised but never recorded. Together they are exactly the
    served rows the candidate lacks."""
    entries = load_ruled_exclusions(RULED_SOURCE)
    assert len(entries) == RULED_COUNT
    served = rows(SERVED_REPOSITORY, SERVED_REVISION)
    candidate = rows(REPOSITORY, REVISION)
    dropped = {record["id"] for record in served} - {record["id"] for record in candidate}
    assert len(dropped) == RULED_COUNT
    ruled_locators = {entry.task_id for entry in entries}
    assert ruled_locators == {f"tasks.parquet:{index}" for index in range(len(served))} - {
        f"tasks.parquet:{index}" for index, record in enumerate(served) if record["id"] not in dropped
    }
    assert IMPROVE_ROW_CLAIMS[ImprovementChange.RULED_ROW_EXCLUSION.value] == []
    assert IMPROVE_ROW_CLAIMS[ImprovementChange.ENVIRONMENT_REBUILD.value] == sorted(CANDIDATE_ROW_IDS)


@pytest.mark.data_integration
def test_the_measured_change_is_exactly_the_widened_environment_surface() -> None:
    """The measured partition against the real pins (2026-12-04): every candidate row
    changes exactly the environment surface — the multi-arch image digest and the
    grader's package lock — and zero rows escape the environment-rebuild allowlist."""
    allowed = ALLOWED_FIELD_PREFIXES[ImprovementChange.ENVIRONMENT_REBUILD]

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

    served = {record["id"]: json.loads(record["task_spec"]) for record in rows(SERVED_REPOSITORY, SERVED_REVISION)}
    for record in rows(REPOSITORY, REVISION):
        paths = tuple(walk(served[record["id"]], json.loads(record["task_spec"])))
        assert paths, f"the candidate row {record['id']} is unchanged against the served pin"
        assert all(allow_path(path) for path in paths), f"{record['id']} escapes the environment surface: {paths}"
        assert paths == (
            "environment_requirements.docker_image",
            "grader.environment.packages_lock",
        ), f"{record['id']} changed {paths}"


def test_converter_selects_every_staged_row() -> None:
    """The conservation diff partitions the full candidate population: nothing is deselected."""
    context = ConversionContext.__new__(ConversionContext)
    row = staged_row("fixture-a", json.dumps({"id": "fixture-a"}))
    assert INGEST_CONVERTER.select is not None
    assert INGEST_CONVERTER.select(row, context) is True


@pytest.mark.data_integration
def test_converter_binds_the_staged_identity() -> None:
    """One real candidate row converts verbatim at the pipeline's identity."""
    record = rows(REPOSITORY, REVISION)[0]
    context = ConversionContext.__new__(ConversionContext)
    row = staged_row(record["id"], record["task_spec"])
    normalized = INGEST_CONVERTER.convert(row, context)
    assert normalized.task is not None
    assert normalized.task.id == row.id
    assert normalized.task.source.row == "tasks.parquet:0"


@pytest.mark.data_integration
def test_converter_refuses_a_tampered_row() -> None:
    """A staged row whose bytes differ from its recorded hash refuses."""
    record = rows(REPOSITORY, REVISION)[0]
    tampered = record["task_spec"][:-2] + "xx"
    context = ConversionContext.__new__(ConversionContext)
    with pytest.raises(ValueError, match="differs from its recorded content hash"):
        INGEST_CONVERTER.convert(staged_row(record["id"], tampered, task_sha256=record["task_sha256"]), context)
