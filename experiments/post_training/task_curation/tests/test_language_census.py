# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The census reads only a source's retained tasks and publishes their facets."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
from click.testing import CliRunner
from finestore.rl.curation import LanguageRole, SourceDeclaration
from taskcompendium.pipeline.audit_schema import TASK_SCHEMA

from experiments.post_training.task_curation.language_census import (
    admitted_rows,
    attach_language_facets,
    census,
    census_repack,
    main,
    parquet_shards,
)


def declaration() -> SourceDeclaration:
    return SourceDeclaration(
        id="TaskTrove:repack",
        name="repack",
        display_name="Repack",
        origin="TaskTrove",
        family="swe-repo",
        tags=["agentic", "language:unknown", "license:mit"],
        notes="",
        dataset_id="example/repack",
        dataset_revision="0" * 40,
        url=None,
        type="Agentic",
        turns="Multi-turn",
        is_benchmark=False,
        kind="Dataset",
        status="Available",
        pipeline=None,
    )


def test_the_census_measures_only_the_rows_a_source_retained(tmp_path):
    root = tmp_path / "normalize"
    root.mkdir()
    pq.write_table(
        pa.table(
            {
                "task_id": ["one", "two", "three"],
                "task_json": [json.dumps({"tags": []})] * 3,
                "raw_json": [
                    json.dumps({"patch": "diff --git a/a.py b/a.py\n"}),
                    json.dumps({"patch": "diff --git a/main.go b/main.go\n"}),
                    json.dumps({"patch": "diff --git a/lib.rs b/lib.rs\n"}),
                ],
                "tags": [[], [], []],
                "labels": [[], [], []],
                "admission": ["admitted", "admitted", "rejected"],
            }
        ),
        root / "tasks-00000.parquet",
    )
    receipt = census(parquet_shards(str(root)), LanguageRole.TRAIN)
    counts = receipt.roles[LanguageRole.TRAIN.value]
    assert counts.language_counts == {"Go": 1, "Python": 1}
    assert (counts.task_count, counts.resolved_count, counts.unresolved_count) == (2, 2, 0)


def test_a_repack_resolves_against_the_upstream_release(tmp_path):
    upstream_root = tmp_path / "upstream"
    upstream_root.mkdir()
    pq.write_table(
        pa.table(
            {
                "task_id": ["django__django-1234"],
                "task_json": [json.dumps({"tags": []})],
                "raw_json": [json.dumps({"patch": "diff --git a/db/models.py b/db/models.py\n"})],
                "tags": [[]],
                "labels": [[]],
                "admission": ["admitted"],
            }
        ),
        upstream_root / "tasks-00000.parquet",
    )
    repack_root = tmp_path / "repack"
    repack_root.mkdir()
    pq.write_table(
        pa.table(
            {
                "task_id": ["pivot-7"],
                "task_json": [json.dumps({"tags": ["agentic"], "context": {"events": []}})],
                "raw_json": [json.dumps({"instance_id": "django__django-1234"})],
                "tags": [["agentic"]],
                "labels": [[]],
                "admission": ["admitted"],
            }
        ),
        repack_root / "tasks-00000.parquet",
    )
    receipt = census_repack(parquet_shards(str(repack_root)), parquet_shards(str(upstream_root)), LanguageRole.TRAIN)
    assert receipt.language_counts == {"Python": 1}
    assert receipt.evidence_counts == {"upstream task join": 1}


def test_the_census_publishes_on_the_source_declaration(tmp_path):
    root = tmp_path / "normalize"
    root.mkdir()
    pq.write_table(
        pa.table(
            {
                "task_id": ["one"],
                "task_json": [json.dumps({"tags": []})],
                "raw_json": [json.dumps({"patch": "diff --git a/a.ts b/a.ts\n"})],
                "tags": [[]],
                "labels": [[]],
                "admission": ["admitted"],
            }
        ),
        root / "tasks-00000.parquet",
    )
    receipt = census(parquet_shards(str(root)), LanguageRole.EVAL)
    published = attach_language_facets(declaration(), receipt)
    assert published.language_facets == receipt
    assert published.tags == ["agentic", "language:unknown", "license:mit"]


def test_the_census_cli_writes_a_receipt_for_one_role(tmp_path):
    root = tmp_path / "normalize"
    root.mkdir()
    pq.write_table(
        pa.table(
            {
                "task_id": ["one"],
                "task_json": [json.dumps({"tags": []})],
                "raw_json": [json.dumps({"patch": "diff --git a/a.lean b/a.lean\n"})],
                "tags": [[]],
                "labels": [[]],
                "admission": ["admitted"],
            }
        ),
        root / "tasks-00000.parquet",
    )
    output = tmp_path / "receipt.json"
    result = CliRunner().invoke(
        main, ["--normalized", str(root), "--role", "train", "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    receipt = json.loads(output.read_text())
    assert receipt["roles"]["train"]["language_counts"] == {"Lean": 1}
    assert receipt["detector_version"].startswith("atlas-language-census-")


def test_a_rejected_row_carries_no_facet(tmp_path):
    root = tmp_path / "normalize"
    root.mkdir()
    pq.write_table(
        pa.table(
            {
                "task_id": ["one"],
                "task_json": [json.dumps({"tags": []})],
                "raw_json": [json.dumps({"patch": "diff --git a/a.lean b/a.lean\n"})],
                "tags": [[]],
                "labels": [[]],
                "admission": ["rejected"],
            }
        ),
        root / "tasks-00000.parquet",
    )
    assert list(admitted_rows(parquet_shards(str(root)))) == []
