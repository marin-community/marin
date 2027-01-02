# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import zlib

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, LicenseClass, check_license
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import grader_config
from taskcompendium.models import ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import sqale2
from experiments.post_training.task_curation.sources import all_sources, runnable_sources
from experiments.post_training.task_curation.tests.conversion import fixture_context
from experiments.post_training.task_curation.tests.script_grader import run_grade_script

SCHEMA_ID = "schema_toy"
FULL_SCHEMA = (
    "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);\n"
    "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, total INTEGER);\n"
    "CREATE TABLE unused (id INTEGER PRIMARY KEY)"
)
SCHEMA_CONTENT = json.dumps(
    {
        "users": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
        "orders": [{"id": 1, "user_id": 1, "total": 10}, {"id": 2, "user_id": 2, "total": 5}],
        "unused": [{"id": 9}],
    }
)


def _write_schema(root, schema_id: str = SCHEMA_ID) -> None:
    directory = root / "data" / ".schemas"
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"full_schema": FULL_SCHEMA, "schema_content": SCHEMA_CONTENT}).encode()
    (directory / f"{schema_id}.json.zlib").write_bytes(zlib.compress(payload, 6))


def _row(**overrides) -> RawRow:
    data = {
        "question_id": "schema_toy_s1_q1_1234",
        "schema_id": SCHEMA_ID,
        "sql": "SELECT name FROM users ORDER BY name",
        "difficulty": "simple",
        "questions": {
            "verbose": "List the names of all users.",
            "casual": "show user names",
        },
        "relevant_tables": '["users"]',
        "number_of_relevant_tables": 1,
        "execution_result": '[["a"], ["b"]]',
    }
    data.update(overrides)
    return RawRow(
        "trl-lab_sqale2:1",
        Source(dataset="fixture", revision="pin", row="data/train:0", importer_revision="1"),
        data,
    )


def _context(root):
    pipeline = sqale2.sources()[0].config
    return fixture_context(pipeline, inputs={"schemas": StoragePath(str(root))})


def test_prepare_schemas_writes_one_compressed_payload_per_schema(tmp_path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    path = data_dir / "train-00000-of-00016.parquet"
    pq.write_table(
        pa.table(
            {
                "schema_id": [SCHEMA_ID, "schema_other"],
                "full_schema": [FULL_SCHEMA, "CREATE TABLE t (id INTEGER)"],
                "schema_content": [SCHEMA_CONTENT, '{"t": [{"id": 1}]}'],
            }
        ),
        path,
    )

    result = sqale2.prepare_schemas(str(path), None)

    assert result == {"schemas": 2}
    prepared = data_dir / ".schemas"
    assert sorted(item.name for item in prepared.iterdir()) == ["schema_other.json.zlib", f"{SCHEMA_ID}.json.zlib"]
    payload = json.loads(zlib.decompress((prepared / f"{SCHEMA_ID}.json.zlib").read_bytes()))
    assert payload == {"full_schema": FULL_SCHEMA, "schema_content": SCHEMA_CONTENT}


def test_conversion_ships_only_the_relevant_tables_and_gold_contract(tmp_path) -> None:
    root = tmp_path / "schemas"
    _write_schema(root)

    task = sqale2.convert(_row(), _context(root))

    assert isinstance(task, TaskSpec)
    prompt = task.context.events[0].content
    assert "List the names of all users." in prompt
    assert "CREATE TABLE users" in prompt
    assert "CREATE TABLE unused" not in prompt
    assert isinstance(task.grader, ScriptGrader)
    config = grader_config(task)
    assert config == {"gold_sql": "SELECT name FROM users ORDER BY name", "order_significant": True}
    assert task.labels == {"source_id": sqale2.SOURCE_ID, "schema_id": SCHEMA_ID, "difficulty": "simple"}
    assert task.tags == ("rlvr", "single-turn", "text-to-sql", "sql", "sqlite")
    resources = {resource.path for resource in task.resources.verifier}
    assert resources == {
        "grade.py",
        "config.json",
        "schema.zlib",
        "text_to_sql_scoring.py",
        "reference/source-evidence.json",
    }
    schema_resource = next(r for r in task.resources.verifier if r.path == "schema.zlib")
    shipped = json.loads(zlib.decompress(resource_bytes(schema_resource)))
    assert set(shipped["rows"]) == {"users"}
    assert "CREATE TABLE unused" in shipped["full_schema"]


def test_golden_control_submits_the_gold_sql(tmp_path) -> None:
    root = tmp_path / "schemas"
    _write_schema(root)
    task = sqale2.convert(_row(), _context(root))

    assert isinstance(task, TaskSpec)
    submission = sqale2.golden_source(task)
    assert submission is not None
    assert submission.event.content == "<solution>SELECT name FROM users ORDER BY name</solution>"


def test_grader_compares_query_results_with_order_and_rejects_bad_sql(tmp_path) -> None:
    root = tmp_path / "schemas"
    _write_schema(root)
    task = sqale2.convert(_row(), _context(root))
    assert isinstance(task, TaskSpec)

    assert run_grade_script(task, "<solution>SELECT name FROM users ORDER BY name</solution>", tmp_path / "ok") == 1.0
    assert run_grade_script(task, "```sql\nSELECT name FROM users ORDER BY name\n```", tmp_path / "fence") == 1.0
    golden = sqale2.golden_source(task)
    assert golden is not None
    assert run_grade_script(task, golden.event.content, tmp_path / "golden") == 1.0
    assert (
        run_grade_script(task, "<solution>SELECT name FROM users ORDER BY name DESC</solution>", tmp_path / "order")
        == 0.0
    )
    assert run_grade_script(task, "<solution>SELECT name FROM nowhere</solution>", tmp_path / "bad") == 0.0
    assert run_grade_script(task, "<solution>DROP TABLE users</solution>", tmp_path / "write") == 0.0
    assert run_grade_script(task, "no sql at all", tmp_path / "none") == 0.0


def test_grader_ignores_order_when_gold_has_no_top_level_order_by(tmp_path) -> None:
    root = tmp_path / "schemas"
    _write_schema(root)
    task = sqale2.convert(_row(sql="SELECT name FROM users"), _context(root))
    assert isinstance(task, TaskSpec)
    assert grader_config(task)["order_significant"] is False

    assert (
        run_grade_script(task, "<solution>SELECT name FROM users ORDER BY name DESC</solution>", tmp_path / "any") == 1.0
    )


def test_nested_order_by_does_not_mark_the_outer_query_ordered(tmp_path) -> None:
    root = tmp_path / "schemas"
    _write_schema(root)
    task = sqale2.convert(
        _row(sql="WITH c AS (SELECT name FROM users ORDER BY name) SELECT name FROM c"), _context(root)
    )

    assert isinstance(task, TaskSpec)
    assert grader_config(task)["order_significant"] is False


def test_missing_schema_question_or_table_is_a_source_defect(tmp_path) -> None:
    root = tmp_path / "schemas"
    _write_schema(root)

    missing = sqale2.convert(_row(schema_id="schema_missing"), _context(root))
    question = sqale2.convert(_row(questions={"verbose": "   "}), _context(root))
    table = sqale2.convert(_row(relevant_tables='["missing_table"]'), _context(root))

    assert isinstance(missing, ImportRejection) and missing.reason == "missing_schema"
    assert isinstance(question, ImportRejection) and question.reason == "missing_question"
    assert isinstance(table, ImportRejection) and table.reason == "missing_schema_table"


def test_license_receipt_records_both_mit_cards() -> None:
    receipt = sqale2.license_receipt()

    assert receipt.classification is LicenseClass.PERMISSIVE
    check = check_license(receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
    assert [item.license_ids for item in receipt.evidence] == [["mit"], ["mit"]]
    assert receipt.model_generated_outputs is True


def test_source_is_declared_runnable_with_the_schema_auxiliary_input() -> None:
    declared = all_sources()
    [source] = sqale2.sources()

    assert declared[source.info.id].config == source.config
    assert source.name in runnable_sources()
    dataset = source.dataset
    assert dataset is not None
    assert (dataset.name, dataset.revision) == (sqale2.REPO, sqale2.REVISION)
    assert source.config.source.files == (sqale2.TRAIN_FILE,)
    schemas = source.config.inputs[sqale2.SCHEMAS_INPUT]
    assert (schemas.repo, schemas.revision) == (sqale2.SCHEMAS_REPO, sqale2.SCHEMAS_REVISION)
    assert len(schemas.files) == 16
    assert schemas.prepare is sqale2.prepare_schemas
    assert source.config.controls is sqale2.CONTROLS
    source.require_license()
