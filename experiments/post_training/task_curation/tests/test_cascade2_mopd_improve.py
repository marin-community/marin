# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Cascade-2 MOPD improve: a pure ruled-row exclusion at the served pin (#12714)."""

import hashlib
import json

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.cascade2_mopd_improve import (
    IMPROVE_ROW_CLAIMS,
    INGEST_CONVERTER,
    REPOSITORY,
    REVISION,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import ImprovementChange
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions

SERVED_REPOSITORY = "open-athena/nemotron-nemotron-cascade-2-rl-data-mopd-d9411399-retained-20261116-b-v1"
SERVED_REVISION = "7ac886010b3706345337eed86330b484111cfbf8"
RULED_COUNT = 3
CANDIDATE_COUNT = 3695
EXCLUDED_IDS = {
    "nemotron-cascade-2-mopd-1b4a3f322d1b2c7ded5bcd80cf525d2824b42483350cf163eb3fe4053ef55921",
    "nemotron-cascade-2-mopd-da1e04d8a22b782d9df2675d17aecf62d54f9bac30d050a0aa13784dce0db9c6",
    "nemotron-cascade-2-mopd-40cfc68c8233202c166317175ca5cded94b6eebb3692d738ef731aa65547d15a",
}


def staged_row(doc_id: str, spec: str, *, task_sha256: str | None = None) -> RawRow:
    return RawRow(
        f"mopd-improve-{doc_id}",
        Source(dataset="fixture", revision="0" * 40, row="tasks.parquet:0", importer_revision="v"),
        {"id": doc_id, "task_spec": spec, "task_sha256": task_sha256 or hashlib.sha256(spec.encode()).hexdigest()},
    )


@pytest.mark.data_integration
def test_the_candidate_release_drops_exactly_the_ruled_rows() -> None:
    """The candidate pin's rows are the served rows minus the ruled document's three locators,
    byte-identical; the ruled document names the served pin's positional locators."""
    served = hf_hub_download(SERVED_REPOSITORY, "tasks.parquet", repo_type="dataset", revision=SERVED_REVISION)
    served_rows = {record["id"]: record for record in pq.read_table(served).to_pylist()}
    candidate = hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
    candidate_rows = pq.read_table(candidate).to_pylist()
    assert len(candidate_rows) == CANDIDATE_COUNT
    assert {record["id"] for record in candidate_rows} == served_rows.keys() - EXCLUDED_IDS
    for record in candidate_rows:
        assert record["task_sha256"] == served_rows[record["id"]]["task_sha256"]
    entries = load_ruled_exclusions("Nemotron:Nemotron-Cascade-2-RL-data/MOPD")
    assert len(entries) == RULED_COUNT
    assert {entry.task_id for entry in entries} == {
        f"tasks.parquet:{index}"
        for index in (
            398,
            3207,
            944,
        )
    }
    assert IMPROVE_ROW_CLAIMS[ImprovementChange.RULED_ROW_EXCLUSION.value] == []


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
    assert json.loads(record["task_spec"])["id"] in record["id"]


@pytest.mark.data_integration
def test_converter_refuses_a_tampered_row() -> None:
    """A staged row whose bytes differ from its recorded hash refuses."""
    local = hf_hub_download(REPOSITORY, "tasks.parquet", repo_type="dataset", revision=REVISION)
    record = pq.read_table(local).slice(0, 1).to_pylist()[0]
    tampered = record["task_spec"][:-2] + "xx"
    context = ConversionContext.__new__(ConversionContext)
    with pytest.raises(ValueError, match="differs from its recorded content hash"):
        INGEST_CONVERTER.convert(staged_row(record["id"], tampered, task_sha256=record["task_sha256"]), context)
