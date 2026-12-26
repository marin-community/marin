# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from zephyr.context import ZephyrContext

from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.parquet_materialization import (
    MaterializationPlan,
    materialize_parquet,
    materialize_parquet_outputs,
    read_materialization_manifest,
)
from taskcompendium.pipeline.repair_deltas import (
    ArtifactRef,
    ParquetArtifact,
    ParquetSource,
    RepairVersion,
    RowReceipt,
    VerifiedReplacement,
    read_delta_manifest,
    read_verified_deltas,
    write_verified_deltas,
)


@pytest.fixture
def pinned_tasks(tmp_path):
    rows = [{"path": f"task-{i}", "task_spec": f'{{"id":{i}}}'} for i in range(4)]
    files = []
    for index, part in enumerate((rows[:2], rows[2:])):
        file = tmp_path / f"source-{index}.parquet"
        pq.write_table(pa.Table.from_pylist(part), file)
        files.append(
            ParquetArtifact(uri=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest(), rows=len(part))
        )
    return ParquetSource(revision="pinned-commit", files=tuple(files)), rows


def replacement(ordinal, row, value):
    edited = {**row, "control": value}
    return VerifiedReplacement(
        RowReceipt(
            ordinal=ordinal,
            input_sha256=canonical_sha256(row),
            output_sha256=canonical_sha256(edited),
            repairs=(RepairVersion(repair_id="example", version="1"),),
        ),
        edited,
    )


def write_edits(root, source, edits):
    schema = pa.schema([("path", pa.string()), ("task_spec", pa.string()), ("control", pa.string())])
    return write_verified_deltas(str(root), source=source, schema=schema, replacements=edits, part_rows=1)


def test_disjoint_verified_deltas_materialize_one_complete_parquet_in_zephyr(tmp_path, pinned_tasks):
    source, rows = pinned_tasks
    first = write_edits(tmp_path / "first", source, [replacement(1, rows[1], "first")])
    retry = write_edits(tmp_path / "retry", source, [replacement(3, rows[3], "retry")])
    unchanged = MaterializationPlan(source, (), str(tmp_path / "original-copy"))
    repaired = MaterializationPlan(
        source, (first, retry), str(tmp_path / "candidate"), (pa.field("control", pa.string()),)
    )

    with ZephyrContext(max_workers=2, name="parquet-materialization-test") as context:
        results = materialize_parquet_outputs([repaired, unchanged], context=context)

    manifests = [read_materialization_manifest(item) for item in results]
    by_path = {item.parquet.uri: item for item in manifests}
    result = by_path[str(tmp_path / "candidate" / "tasks.parquet")]
    assert pq.read_table(result.parquet.uri).to_pylist() == [
        {**row, "control": [None, "first", None, "retry"][index]} for index, row in enumerate(rows)
    ]
    assert pq.read_table(by_path[str(tmp_path / "original-copy" / "tasks.parquet")].parquet.uri).to_pylist() == rows
    assert result.applied_rows == 2 and result.parquet.rows == 4
    assert result.status == "ready" and result.conflicts is None
    assert hashlib.sha256(Path(result.parquet.uri).read_bytes()).hexdigest() == result.parquet.sha256


def test_conflicts_keep_original_and_hold_release_whilst_duplicates_apply_once(tmp_path, pinned_tasks):
    source, rows = pinned_tasks
    first = write_edits(tmp_path / "first", source, [replacement(0, rows[0], "same"), replacement(2, rows[2], "one")])
    second = write_edits(
        tmp_path / "second",
        source,
        [replacement(0, rows[0], "same"), replacement(1, rows[1], "disjoint"), replacement(2, rows[2], "two")],
    )
    plan = MaterializationPlan(source, (first, second), str(tmp_path / "held"), (pa.field("control", pa.string()),))

    result = read_materialization_manifest(materialize_parquet(plan))

    assert result.status == "needs_resolution"
    assert result.duplicate_replacements == 1 and result.conflicted_rows == 1 and result.applied_rows == 2
    assert pq.read_table(result.parquet.uri).to_pylist() == [
        {**row, "control": ["same", "disjoint", None, None][index]} for index, row in enumerate(rows)
    ]
    assert result.conflicts is not None
    [conflict] = Path(result.conflicts.uri).read_text().splitlines()
    document = json.loads(conflict)
    assert document["ordinal"] == 2
    assert {entry["manifest"]["uri"] for entry in document["replacements"]} == {first.uri, second.uri}
    assert "task_spec" not in conflict


def test_stale_input_cannot_emit_an_uploadable_manifest(tmp_path, pinned_tasks):
    source, rows = pinned_tasks
    stale = write_edits(tmp_path / "stale", source, [replacement(1, rows[0], "wrong row")])
    target = tmp_path / "candidate"
    plan = MaterializationPlan(source, (stale,), str(target), (pa.field("control", pa.string()),))

    with pytest.raises(ValueError, match="input digest mismatch at row 1"):
        materialize_parquet(plan)

    assert not (target / "manifest.json").exists()
    assert not (target / "tasks.parquet").exists()


def test_delta_reader_rejects_modified_receipt_bytes(tmp_path, pinned_tasks):
    source, rows = pinned_tasks
    ref = write_edits(tmp_path / "delta", source, [replacement(0, rows[0], "valid")])
    manifest = read_delta_manifest(ref)
    assert list(read_verified_deltas(manifest)) == [replacement(0, rows[0], "valid")]
    receipts = Path(manifest.parts[0].receipts.uri)
    receipts.write_bytes(receipts.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="Artifact SHA-256 mismatch"):
        list(read_verified_deltas(manifest))


def test_materializer_rejects_an_unrelated_source_revision(tmp_path, pinned_tasks):
    source, rows = pinned_tasks
    other = source.model_copy(update={"revision": "other-commit"})
    ref = write_edits(tmp_path / "other", other, [replacement(0, rows[0], "otherwise valid")])
    target = tmp_path / "candidate"
    plan = MaterializationPlan(source, (ArtifactRef(uri=ref.uri, sha256=ref.sha256),), str(target))

    with pytest.raises(ValueError, match="different source snapshot"):
        materialize_parquet(plan)

    assert not (target / "manifest.json").exists()
