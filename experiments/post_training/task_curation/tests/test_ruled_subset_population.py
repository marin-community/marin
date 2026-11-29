# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A ruled drop preserves the remaining stored tasks, runtime packets and census."""

import hashlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import ContentEvidenceReference, DatasetRelease, RuledTaskExclusion
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.retained_census import StoredPopulationInput, stored_spec_population
from experiments.post_training.task_curation.ruled_subset_population import write_ruled_subset
from experiments.post_training.task_curation.tests.admission_fixtures import actor_census_input
from experiments.post_training.task_curation.tests.ruled_subset_fixtures import stored_task_rows


def test_ruled_row_removal_keeps_byte_identity_and_measures_the_new_population(tmp_path):
    rows = stored_task_rows(("keep-a", "remove", "keep-b"))
    original = tmp_path / "original.parquet"
    pq.write_table(pa.Table.from_pylist(rows), original)
    digest = hashlib.sha256("".join(row["task_spec"] for row in rows).encode()).hexdigest()
    parent = actor_census_input("fixture/original", "a" * 40, "2026.11.13.1", 3).model_copy(
        update={"task_specs_sha256": digest}
    )
    exclusion = RuledTaskExclusion(
        task_id="remove",
        reason="environment-build-failed",
        ruling="Fixture ruling",
        evidence=[ContentEvidenceReference(uri="https://example.test/build", sha256="b" * 64)],
    )
    specs = tmp_path / "specs"
    specs.mkdir()
    output = specs / "tasks.parquet"
    measured = write_ruled_subset(original, output, parent, (exclusion,))
    assert pq.read_table(output).to_pylist() == [rows[0], rows[2]]
    assert {row.task_id for row in measured.retained} == {"keep-a", "keep-b"}
    assert all(row in measured.original for row in measured.retained)
    assert measured.tasks_parquet_sha256 == hashlib.sha256(output.read_bytes()).hexdigest()
    release = DatasetRelease(repo="fixture/subset", revision="c" * 40, url="https://example.test/subset")
    population = stored_spec_population(
        StoredPopulationInput("Fixture:source", release, str(specs), 2, "fixture-renderer"),
        str(tmp_path / "population"),
        "d" * 40,
    )
    assert population.task_count == 2 and population.task_specs_sha256 == measured.task_specs_sha256
    with (tmp_path / "population/outputs/main/part-000000.parquet").open("rb") as stream:
        text = pq.read_table(stream).to_pylist()
    assert [row["id"] for row in text] == ["keep-a", "keep-b"]
    assert len({row.public_text_sha256 for row in measured.retained}) == 1
    assert all(TaskSpec.model_validate_json(row["task_spec"]).id == row["original_column"] for row in rows)
    changed = [dict(row) for row in rows]
    changed[0]["task_spec"] = changed[0]["task_spec"].replace("Do the task.", "A different public task.")
    changed[0]["task_sha256"] = hashlib.sha256(changed[0]["task_spec"].encode()).hexdigest()
    pq.write_table(pa.Table.from_pylist(changed), original)
    with pytest.raises(ValueError, match="sealed parent census"):
        write_ruled_subset(original, tmp_path / "foreign.parquet", parent, (exclusion,))
