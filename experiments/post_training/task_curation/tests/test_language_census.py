# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The census reads only a source's retained tasks and publishes their facets."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
from click.testing import CliRunner
from finestore.rl.curation import LanguageRole

from experiments.post_training.task_curation.language_census import (
    admitted_rows,
    census,
    main,
    parquet_shards,
    published_language_receipts,
    upstream_index,
    write_language_receipt,
)


def exported(root, rows) -> str:
    """Write one frozen normalized shard with the columns the census reads."""
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "task_id": [row["task_id"] for row in rows],
                "task_json": [json.dumps(row.get("task", {"tags": []})) for row in rows],
                "raw_json": [json.dumps(row.get("raw", {})) for row in rows],
                "tags": [list(row.get("tags", ())) for row in rows],
                "labels": [[] for _ in rows],
                "admission": [row.get("admission", "admitted") for row in rows],
            }
        ),
        root / "tasks-00000.parquet",
    )
    return str(root)


def patch(path: str) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"


def test_the_census_measures_only_the_rows_a_source_retained(tmp_path):
    root = exported(
        tmp_path / "normalize",
        [
            {"task_id": "one", "raw": {"patch": patch("a.py")}},
            {"task_id": "two", "raw": {"patch": patch("main.go")}},
            {"task_id": "three", "raw": {"patch": patch("lib.rs")}, "admission": "rejected"},
        ],
    )
    receipt = census(parquet_shards(root), [LanguageRole.TRAIN], source_id="fixture:source")
    counts = receipt.roles[LanguageRole.TRAIN.value]
    assert counts.language_counts == {"Go": 1, "Python": 1}
    assert (counts.task_count, counts.resolved_count, counts.unresolved_count) == (2, 2, 0)
    assert receipt.source_id == "fixture:source"


def test_one_export_censuses_every_role_it_serves(tmp_path):
    """A source used for both training and evaluation publishes one receipt covering both roles."""
    root = exported(tmp_path / "normalize", [{"task_id": "one", "raw": {"patch": patch("a.ts")}}])
    receipt = census(parquet_shards(root), [LanguageRole.TRAIN, LanguageRole.EVAL], source_id="fixture:source")
    assert set(receipt.roles) == {"train", "eval"}
    assert receipt.language_counts == {"TypeScript": 2}


def test_a_repack_resolves_against_the_upstream_release(tmp_path):
    upstream = exported(
        tmp_path / "upstream", [{"task_id": "django__django-1234", "raw": {"patch": patch("db/models.py")}}]
    )
    repack = exported(tmp_path / "repack", [{"task_id": "pivot-7", "raw": {"instance_id": "django__django-1234"}}])
    receipt = census(
        parquet_shards(repack),
        [LanguageRole.TRAIN],
        source_id="fixture:repack",
        upstream=upstream_index(parquet_shards(upstream)),
    )
    assert receipt.language_counts == {"Python": 1}
    assert receipt.evidence_counts == {"upstream task join": 1}


def test_a_receipt_publishes_under_the_catalog_root_and_reads_back(tmp_path):
    root = exported(tmp_path / "normalize", [{"task_id": "one", "raw": {"patch": patch("a.lean")}}])
    receipt = census(parquet_shards(root), [LanguageRole.EVAL], source_id="Harbor:proofs")
    path = write_language_receipt(receipt, str(tmp_path / "catalog"))
    assert path.endswith("language_receipts/Harbor:proofs.json")
    assert published_language_receipts(str(tmp_path / "catalog")) == {"Harbor:proofs": receipt}


def test_the_census_cli_publishes_one_receipt_for_the_named_roles(tmp_path):
    root = exported(tmp_path / "normalize", [{"task_id": "one", "raw": {"patch": patch("a.lean")}}])
    result = CliRunner().invoke(
        main,
        [
            "--normalized",
            root,
            "--source-id",
            "fixture:proofs",
            "--role",
            "train",
            "--role",
            "eval",
            "--catalog-root",
            str(tmp_path / "catalog"),
        ],
    )
    assert result.exit_code == 0, result.output
    receipt = published_language_receipts(str(tmp_path / "catalog"))["fixture:proofs"]
    assert set(receipt.roles) == {"train", "eval"}


def test_a_rejected_row_carries_no_facet(tmp_path):
    root = exported(tmp_path / "normalize", [{"task_id": "one", "admission": "rejected"}])
    assert list(admitted_rows(parquet_shards(root))) == []
