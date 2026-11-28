# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The frozen seed-zero sample panel: determinism, binding and readback."""

import json

from rigging.filesystem.storage_path import StoragePath

from taskcompendium.pipeline.sample_panel import (
    SAMPLE_SEED,
    SAMPLE_SIZE,
    SamplePanelRecord,
    freeze_panel,
    panel_digest,
    population_documents,
)


def _rows(count: int) -> list[dict]:
    return [
        {
            "task_id": f"source-row-{index:04d}",
            "task_json": json.dumps({"id": f"source-row-{index:04d}", "prompt": f"q{index}"}),
            "runtime": {"packet": index},
        }
        for index in range(count)
    ]


def test_freeze_is_deterministic_across_row_order(tmp_path):
    first = freeze_panel(iter(_rows(7)), output=StoragePath(str(tmp_path / "first")))
    second = freeze_panel(iter(reversed(_rows(7))), output=StoragePath(str(tmp_path / "second")))
    assert first.panel_sha256 == second.panel_sha256
    assert first.panel_path != second.panel_path
    assert (first.retained_tasks, first.sample_seed, first.sample_size) == (7, SAMPLE_SEED, 7)


def test_freeze_covers_the_full_population_up_to_the_sample_size(tmp_path):
    record = freeze_panel(iter(_rows(SAMPLE_SIZE + 3)), output=StoragePath(str(tmp_path / "large")))
    assert record.retained_tasks == SAMPLE_SIZE + 3
    assert record.sample_size == SAMPLE_SIZE


def test_frozen_panel_reads_back_its_documents_and_runtimes(tmp_path):
    rows = _rows(3)
    record = freeze_panel(iter(rows), output=StoragePath(str(tmp_path / "panel")))
    documents = list(population_documents(record.panel_path))
    assert [document["id"] for document, _ in documents] == sorted(row["task_id"] for row in rows)
    assert [runtime for _, runtime in documents] == [{"packet": 0}, {"packet": 1}, {"packet": 2}]


def test_panel_record_round_trips_through_its_payload():
    record = SamplePanelRecord(
        source_id="Fixtures:demo",
        dataset_id="open-athena/demo",
        dataset_revision="0" * 40,
        converter_version="v1",
        task_specs_sha256="1" * 64,
        scanned_task_specs_sha256="2" * 64,
        retained_tasks=5,
        sample_seed=SAMPLE_SEED,
        sample_size=5,
        panel_path="s3://bucket/panel.parquet",
        panel_sha256="3" * 64,
        generated_at="2026-11-28T00:00:00+00:00",
    )
    assert SamplePanelRecord(**record.payload()) == record


def test_panel_digest_names_the_frozen_bytes(tmp_path):
    first = freeze_panel(iter(_rows(2)), output=StoragePath(str(tmp_path / "first")))
    second = freeze_panel(iter(_rows(2)), output=StoragePath(str(tmp_path / "second")))
    assert panel_digest(first.panel_path) == panel_digest(second.panel_path)


def test_freeze_writes_the_panel_view_under_the_output(tmp_path):
    record = freeze_panel(iter(_rows(1)), output=StoragePath(str(tmp_path / "run")))
    assert "sample-panel" in record.panel_path
    assert StoragePath(record.panel_path).exists()
