# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ArtifactKind, FileReward, GraderMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.six_gym_sqlite import convert, sources


def _row(**overrides) -> RawRow:
    data = {
        "instance_id": "TRAIN_0",
        "issue_sql": ["SELECT * FROM rental_temp;"],
        "dialect": "SQLite",
        "version": 3,
        "db_id": "movie_3",
        "clean_up_sql": ["DROP TABLE IF EXISTS rental_temp"],
        "test_cases": ["def test_case(pred_sqls, sol_sqls, db_path, conn, conditions):\n    return 1\n"],
        "sol_sql": ["SELECT 1;"],
        "query": "Flag rentals within 90 days of the most recent unflagged rental.",
        "preprocess_sql": ["CREATE TEMPORARY TABLE rental_temp (id INTEGER);"],
        "category": "Query",
        **overrides,
    }
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_conversion_keeps_verifier_contract_private_and_stages_database():
    task = convert(_row(), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    assert task.output_paths == ("/workspace/solution.sql",)
    prompt = task.context.events[0].content
    assert "movie_3" in prompt
    assert "SELECT * FROM rental_temp;" in prompt
    assert "SELECT 1;" not in prompt
    assert "def test_case" not in prompt
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert set(verifier) == {"grade.py", "meta.json"}
    meta = json.loads(verifier["meta.json"])
    assert meta["sol_sql"] == ["SELECT 1;"]
    assert meta["db_id"] == "movie_3"
    assert "def test_case" in meta["test_cases"][0]
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    assert isinstance(task.grader.reward, FileReward)
    artifacts = task.grader.placement.artifacts
    assert [(artifact.source, artifact.target, artifact.kind) for artifact in artifacts] == [
        ("/workspace/solution.sql", "/workspace/solution.sql", ArtifactKind.FILE)
    ]


def test_unknown_database_and_dialect_are_rejected():
    database_rejected = convert(_row(db_id="not_a_database"), ConversionContext({}, None))
    assert isinstance(database_rejected, ImportRejection) and database_rejected.reason == "unsupported_database"
    dialect_rejected = convert(_row(dialect="PostgreSQL"), ConversionContext({}, None))
    assert isinstance(dialect_rejected, ImportRejection) and dialect_rejected.reason == "unsupported_dialect"


def test_declared_source_license_receipt_passes_ingest():
    source = sources()[0]
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    source.require_license()
