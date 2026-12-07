# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""The ruled locator space is positional over the staged parent bytes."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.post_training.task_curation.ingest_stages.publication import staged_parent_locators
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


def _staged(parquet_path) -> StagedUpstream:
    return StagedUpstream(
        inventory=ArtifactRef(uri="s3://bucket/inventory.json", sha256="0" * 64),
        worker_region="local",
        files={
            "tasks.parquet": ArtifactRef(
                uri=f"file://{parquet_path}",
                sha256=hashlib.file_digest(open(parquet_path, "rb"), "sha256").hexdigest(),
            )
        },
    )


@pytest.mark.parametrize("envelope", ["task_spec", "lowered_task_spec"])
def test_staged_parent_locators_are_positional_over_the_staged_bytes(tmp_path, envelope):
    """The ruled document binds tasks.parquet:<index> over the pinned upstream's file
    (the served-pin locator rule), and a second-order population re-stamps its rows
    with the parent release's positions. The parent stamp space is therefore
    positional over the staged bytes, whichever envelope shape carries the task —
    the pymethods2test-large repair's declare stage died on a cohort-carrier pin
    whose rows carry lowered_task_spec envelopes with original-name inner stamps
    (pymethods2test-3593), which are a different space."""
    rows = [
        {
            "path": f"pymethods2test-{index:04d}",
            envelope: (
                json.dumps({"id": f"t-{index}", "unparsable_as_task": True})
                if envelope == "task_spec"
                else json.dumps(
                    {
                        "task": {"id": f"t-{index}", "unparsable_as_task": True},
                        "runtime": {"task_machine": {"cpus": 2}, "verifier_machine": {"cpus": 2}},
                    }
                )
            ),
        }
        for index in range(3)
    ]
    parquet = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    stamps = staged_parent_locators(_staged(parquet), "tasks.parquet")
    assert stamps == {f"tasks.parquet:{index}" for index in range(3)}


def test_staged_parent_locators_cover_every_row_without_parsing(tmp_path):
    """The space is content-independent: rows that parse to no TaskSpec still carry
    their positional stamp (a content-derived space would silently narrow and could
    leave a ruled task unjudged)."""
    rows = [{"path": f"row-{index}", "task_spec": "not json at all {{{"} for index in range(5)]
    parquet = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    stamps = staged_parent_locators(_staged(parquet), "tasks.parquet")
    assert stamps == {f"tasks.parquet:{index}" for index in range(5)}
