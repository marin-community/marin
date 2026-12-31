# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import sqlite3
from pathlib import Path

from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ArtifactKind, FileReward, GraderMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.six_gym_sqlite import (
    DROPPED_INSTANCES,
    convert,
    sources,
)
from experiments.post_training.task_curation.datasets.six_gym_sqlite_eval import (
    grade_side,
    rows_match,
    split_statements,
    statements_of,
)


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
    assert set(verifier) == {"grade.py", "six_gym_sqlite_eval.py", "meta.json"}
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


def test_qc155_dropped_instances_are_rejected_with_their_defect():
    for instance_id, defect in DROPPED_INSTANCES.items():
        rejection = convert(_row(instance_id=instance_id), ConversionContext({}, None))
        assert isinstance(rejection, ImportRejection), instance_id
        assert rejection.reason == defect.value, instance_id


def test_repair_instances_still_convert():
    for instance_id in ("TRAIN_335", "TRAIN_1017", "TRAIN_1118", "TRAIN_2532"):
        assert isinstance(convert(_row(instance_id=instance_id), ConversionContext({}, None)), TaskSpec), instance_id


def _template(tmp_path: Path) -> Path:
    template = tmp_path / "shop_template.sqlite"
    with sqlite3.connect(template) as connection:
        connection.executescript(
            "CREATE TABLE customer (id INTEGER PRIMARY KEY, email TEXT);\n"
            "INSERT INTO customer (id, email) VALUES (1, 'ann@example.com'), (2, 'bo@example.com');\n"
        )
    return template


def _unchanged(rows):
    return rows


def test_reference_repeating_schema_changes_grades_on_its_own_fresh_copy(tmp_path):
    template = _template(tmp_path)
    statements = ["CREATE INDEX customer_email_idx ON customer (email);", "SELECT count(*) FROM customer;"]
    predicted = grade_side(template, tmp_path / "prediction" / "shop.sqlite", (), statements)
    ground = grade_side(template, tmp_path / "reference" / "shop.sqlite", (), statements)
    assert predicted == [(2,)]
    assert ground == [(2,)]
    assert rows_match(predicted, ground, ordered=False, normalize=_unchanged)
    mismatch = grade_side(
        template,
        tmp_path / "mismatch" / "shop.sqlite",
        (),
        ["CREATE INDEX customer_email_idx ON customer (email);", "SELECT count(*) FROM customer WHERE id = 1;"],
    )
    assert mismatch == [(1,)]
    assert not rows_match(mismatch, ground, ordered=False, normalize=_unchanged)


def test_setup_sql_is_reapplied_to_each_side_without_touching_the_template(tmp_path):
    template = _template(tmp_path)
    setup = ("CREATE TABLE flag (customer_id INTEGER);", "INSERT INTO flag VALUES (1);")
    predicted = grade_side(template, tmp_path / "prediction" / "shop.sqlite", setup, ["SELECT count(*) FROM flag;"])
    ground = grade_side(template, tmp_path / "reference" / "shop.sqlite", setup, ["SELECT count(*) FROM flag;"])
    assert predicted == [(1,)]
    assert ground == [(1,)]
    with sqlite3.connect(template) as connection:
        assert connection.execute("SELECT count(*) FROM sqlite_master WHERE name = 'flag'").fetchone() == (0,)


def test_failing_setup_statement_stops_setup_without_failing_the_side(tmp_path):
    template = tmp_path / "shop_template.sqlite"
    with sqlite3.connect(template) as connection:
        connection.executescript(
            "CREATE TABLE customer (id INTEGER PRIMARY KEY, email TEXT NOT NULL);\n"
            "INSERT INTO customer (id, email) VALUES (1, 'ann@example.com');\n"
        )
    setup = (
        "CREATE TABLE IF NOT EXISTS customer (id INTEGER PRIMARY KEY, nickname TEXT);",
        "INSERT INTO customer (id, nickname) VALUES (2, 'bo');",
    )
    assert grade_side(template, tmp_path / "reference" / "shop.sqlite", setup, ["SELECT count(*) FROM customer;"]) == [
        (1,)
    ]


def test_a_script_string_and_a_statement_list_split_the_same_way(tmp_path):
    template = _template(tmp_path)
    script = "CREATE TABLE note (body TEXT);\nINSERT INTO note VALUES ('x');\nSELECT body FROM note;"
    assert statements_of(script) == [
        "CREATE TABLE note (body TEXT);",
        "INSERT INTO note VALUES ('x');",
        "SELECT body FROM note;",
    ]
    assert grade_side(template, tmp_path / "prediction" / "shop.sqlite", (), statements_of(script)) == [("x",)]


def test_trigger_bodies_and_quoted_semicolons_stay_one_statement(tmp_path):
    template = _template(tmp_path)
    trigger = "CREATE TRIGGER audit_insert AFTER INSERT ON customer " "BEGIN INSERT INTO audit VALUES (NEW.id); END;"
    assert split_statements(trigger) == [trigger]
    assert split_statements("SELECT 'a;b' AS label;") == ["SELECT 'a;b' AS label;"]
    assert split_statements("SELECT 1;\nSELECT 'x;y';") == ["SELECT 1;", "SELECT 'x;y';"]
    setup = ("CREATE TABLE audit (customer_id INTEGER);",)
    statements = [
        trigger,
        "INSERT INTO customer (id, email) VALUES (3, 'cy@example.com');",
        "SELECT count(*) FROM audit;",
    ]
    assert grade_side(template, tmp_path / "reference" / "shop.sqlite", setup, statements) == [(1,)]
    assert grade_side(template, tmp_path / "quoted" / "shop.sqlite", (), ["SELECT 'a;b' AS label;"]) == [("a;b",)]


def test_result_rows_come_from_the_last_result_producing_statement(tmp_path):
    template = _template(tmp_path)
    statements = [
        "CREATE TABLE note (body TEXT);",
        "INSERT INTO note VALUES ('x');",
        "SELECT body FROM note;",
        "CREATE INDEX note_body ON note (body);",
    ]
    assert grade_side(template, tmp_path / "prediction" / "shop.sqlite", (), statements) == [("x",)]
    schema_only = grade_side(template, tmp_path / "schema" / "shop.sqlite", (), ["CREATE TABLE note (body TEXT);"])
    assert schema_only is None


def test_an_answer_without_rows_never_matches_the_reference(tmp_path):
    template = _template(tmp_path)
    ground = grade_side(template, tmp_path / "reference" / "shop.sqlite", (), ["SELECT id FROM customer;"])
    assert ground == [(1,), (2,)]
    empty = grade_side(template, tmp_path / "empty" / "shop.sqlite", (), [""])
    assert empty is None
    assert not rows_match(empty, ground, ordered=False, normalize=_unchanged)
    assert not rows_match([], ground, ordered=False, normalize=_unchanged)


def test_declared_source_license_receipt_passes_ingest():
    source = sources()[0]
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    source.require_license()
