# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A fresh Atlas v2 database admits Drifted sources and counts them in a load."""

from uuid import uuid4

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import SnapshotInputs, SnapshotSourceInput, SourceStatus
from tests.post_training.atlas_v2.support import FakeClock


def test_fresh_registry_admits_drifted_status(atlas_db: LocalAtlasDb) -> None:
    with atlas_db.transaction() as tx:
        tx.set_source_status("src/drifted", SourceStatus.DRIFTED)

    row = atlas_db.get_registry_row("src/drifted")
    assert row is not None
    assert row.status is SourceStatus.DRIFTED


def test_load_snapshot_counts_drifted_sources_and_their_tasks(atlas_db: LocalAtlasDb, fake_clock: FakeClock) -> None:
    sources = (
        SnapshotSourceInput(
            source_id="src/available",
            status=SourceStatus.AVAILABLE.value,
            exclusion_reason=None,
            replacement_source_id=None,
            final_tasks_uri="gs://bucket/available/tasks.parquet",
            final_tasks_sha256="1" * 64,
            final_task_count=7,
            commit_receipt_id=None,
            pinned_receipts={},
            intended_use="train",
            grader_type="rule-based",
            shared_vs_separate_grader="shared",
            qc_result="GOOD",
            qc_issue_rate=0.1,
            qc_panel_uri="gs://bucket/available/qc.json",
            qc_panel_sha256="2" * 64,
        ),
        SnapshotSourceInput(
            source_id="src/drifted",
            status=SourceStatus.DRIFTED.value,
            exclusion_reason=None,
            replacement_source_id=None,
            final_tasks_uri="gs://bucket/drifted/tasks.parquet",
            final_tasks_sha256="3" * 64,
            final_task_count=5,
            commit_receipt_id=None,
            pinned_receipts={},
        ),
    )
    with atlas_db.transaction() as tx:
        counts = tx.create_immutable_load_snapshot(
            load_id="load-1",
            snapshot_inputs=SnapshotInputs(sources=sources, open_action_items=()),
            main_commit_sha="a" * 40,
            run_id=uuid4(),
        )

    assert counts["available_sources"] == 1
    assert counts["drifted_sources"] == 1
    assert counts["total_tasks"] == 12
