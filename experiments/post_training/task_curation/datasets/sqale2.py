# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""trl-lab/SQaLe-2 text-to-SQL questions, graded by SQLite execution accuracy.

SQaLe pairs 169,277 train / 8,100 test natural-language questions with gold SQL over 9,259
synthetic SQLite databases (the test databases are schema-disjoint and not read here). Each row
joins on ``schema_id`` to ``trl-lab/SQaLe-2-text-to-SQL-Schemas`` (card ``license: mit``), which
holds the schema DDL and generated table rows; both cards are MIT.

The trainer-facing population is the train split, using the ``verbose`` original phrasing (seven
style rewrites stay in the row as provenance). Conversion stages the companion schema dataset as
an auxiliary input whose ``prepare`` step writes one compressed JSON file per schema under
``data/.schemas``; conversion then restricts the shipped rows to the question's ``relevant_tables``
(a median of 5 of the schema's 113 tables), which reproduces the stored gold results while keeping
each task's inline schema payload small. The grader builds the SQLite database in memory,
executes the candidate and gold queries, and compares their first 50 rows (order-sensitive only
when the gold query has a top-level ORDER BY). The golden control submits the row's gold SQL.
"""

import json
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import grader_config
from taskcompendium.models import StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ControlSubmission, ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import DEFAULT_OUTPUT
from zephyr.context import ZephyrContext

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.skyrl.scorers import text_to_sql_scoring
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).parent
SCORERS = HERE / "skyrl" / "scorers"
SCORE_FILES = shipped_files(SCORERS, "text_to_sql_scoring.py")
DATASET = "SQaLe-2-text-to-SQL-Queries"
REPO = "trl-lab/SQaLe-2-text-to-SQL-Queries"
REVISION = "c6759aea27269716715ddd9aa2c31427b003f236"
SCHEMAS_REPO = "trl-lab/SQaLe-2-text-to-SQL-Schemas"
SCHEMAS_REVISION = "cd774b9f7ff72670a9da2a79b69ba3c0a8876331"
SOURCE_ID = source_identifier(SourceOrigin.TRL_LAB, DATASET, None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "88fa7d42a14cbcce9193abaf393ae59a01f20af4d6eb29a74d1128ecaccce5dc"
README_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
SCHEMAS_README_SHA256 = "ebb9248d19f5451cf4357efdd58d57f73d392c62abff1932e0276ee6185194e8"
SCHEMAS_README_URL = f"https://huggingface.co/datasets/{SCHEMAS_REPO}/blob/{SCHEMAS_REVISION}/README.md"
RESOLVED_AT = "2027-01-01T15:30:00+00:00"
TRAIN_FILE = "data/train-00000-of-00001.parquet"
TEST_FILE = "data/test-00000-of-00001.parquet"
SCHEMAS_INPUT = "schemas"
TRAIN_SCHEMA_FILES = tuple(f"data/train-{index:05d}-of-00016.parquet" for index in range(16))
SCHEMA_PREPARED_SUBDIR = "data/.schemas"
SCHEMA_PAYLOAD = "schema.zlib"
GRADE_SCRIPT = HERE / "sqale2_grade.py"
GRADER_TIMEOUT = 300.0
RESOURCE_BUDGET_BYTES = 8_000_000
SQL_INSTRUCTION = (
    "\nTarget dialect is SQLite. Write exactly one SELECT statement (a leading WITH is allowed) that "
    "answers the question. Return only the query, inside <solution></solution>."
)
CREATE_TABLE = re.compile(r"(?is)^\s*create\s+table\s+(?:if\s+not\s+exists\s+)?[\"`\[]?([A-Za-z0-9_]+)")
DDL_SPLIT = re.compile(r";\s*")

NOTES = (
    "TRAIN 169,277 SQaLe text-to-SQL questions over 8,836 SQLite schemas; the schema-disjoint 8,100-row "
    "test split is not read. Card declares mit and the companion trl-lab/SQaLe-2-text-to-SQL-Schemas "
    "dataset joined on schema_id also declares mit. Each row uses the original verbose phrasing and "
    "ships only the DDL and rows of its relevant_tables; the grader executes the candidate SQL and the "
    "gold SQL on the same in-memory SQLite database and compares the first 50 result rows."
)

RUBRIC = """
Preserve the question, the SQLite schema DDL and the requested SQL answer form. Questions and gold SQL
are model-written and model-judged; sample for wrong answers.

Check that the gold query actually answers the question and that the schema supports it. Difficulty
alone is not a quality defect.
"""


def license_receipt() -> LicenseReceipt:
    """The pinned queries card's MIT license plus the MIT companion schemas dataset."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=README_URL,
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            ),
            LicenseEvidence(
                url=SCHEMAS_README_URL,
                kind="auxiliary_dataset_license",
                sha256=SCHEMAS_README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def prepare_schemas(path: str, _context: ZephyrContext) -> dict[str, int]:
    """Write one compressed schema payload per schema row, beside the downloaded shard."""
    source = StoragePath(path)
    directory = source.parent / ".schemas"
    directory.mkdirs()
    count = 0
    with source.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=8, columns=["schema_id", "full_schema", "schema_content"]):
            for row in batch.to_pylist():
                schema_id = str(row.get("schema_id") or "").strip()
                if not schema_id:
                    continue
                payload = json.dumps(
                    {
                        "full_schema": row.get("full_schema") or "",
                        "schema_content": row.get("schema_content") or "",
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode()
                (directory / f"{schema_id}.json.zlib").write_bytes(zlib.compress(payload, 1))
                count += 1
    return {"schemas": count}


@dataclass(frozen=True)
class SchemaDocument:
    full_schema: str
    content: dict[str, Any]


@lru_cache(maxsize=1024)
def _schema_bytes(path: str) -> bytes:
    return StoragePath(path).read_bytes()


@lru_cache(maxsize=8)
def _schema_document(path: str) -> SchemaDocument:
    payload = json.loads(zlib.decompress(_schema_bytes(path)))
    content = payload.get("schema_content") or "{}"
    parsed = json.loads(content) if isinstance(content, str) else content
    if not isinstance(parsed, dict):
        raise ValueError("schema_content must be a JSON object of tables")
    return SchemaDocument(full_schema=str(payload.get("full_schema") or ""), content=parsed)


def _ddl_tables(ddl: str) -> set[str]:
    names = set()
    for statement in DDL_SPLIT.split(ddl):
        match = CREATE_TABLE.match(statement.strip())
        if match:
            names.add(match.group(1))
    return names


def _ddl_for_tables(ddl: str, tables: set[str]) -> str:
    selected = []
    fallback = []
    for statement in DDL_SPLIT.split(ddl):
        stripped = statement.strip()
        if not stripped:
            continue
        fallback.append(stripped)
        match = CREATE_TABLE.match(stripped)
        if match and match.group(1) in tables:
            selected.append(stripped)
    chosen = selected or fallback
    return ";\n".join(chosen)


def _relevant_tables(value: Any) -> tuple[str, ...] | None:
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, list) or not parsed:
        return None
    tables = tuple(table for table in parsed if isinstance(table, str) and table.strip())
    return tables or None


def golden_source(task: TaskSpec) -> ControlSubmission | None:
    """The row's own gold SQL, which the execution grader scores 1."""
    gold_sql = grader_config(task).get("gold_sql")
    if not isinstance(gold_sql, str) or not gold_sql.strip():
        return None
    return answer_reply(task, f"<solution>{gold_sql}</solution>")


CONTROLS = Controls(golden=golden_source)


_PREPARED_ROOTS: set[str] = set()


def _ensure_prepared(context: ConversionContext) -> None:
    """Build per-schema payloads from the archived schema shards when the v2 raw dir has none."""
    root = context.inputs.get(SCHEMAS_INPUT)
    if not isinstance(root, Path):
        return
    key = str(root)
    if key in _PREPARED_ROOTS:
        return
    prepared = root / SCHEMA_PREPARED_SUBDIR
    if not (prepared.is_dir() and any(prepared.iterdir())):
        for shard in sorted((root / "data").glob("train-*-of-00016.parquet")):
            prepare_schemas(str(shard), None)
    _PREPARED_ROOTS.add(key)


def read_queries(path: Any, context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Prepare schemas beside the archived inputs and yield queries grouped by schema_id."""
    _ensure_prepared(context)
    rows: list[dict[str, Any]] = []
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=256):
            rows.extend(batch.to_pylist())
    rows.sort(key=lambda row: (str(row.get("schema_id") or ""), str(row.get("question_id") or "")))
    yield from rows


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Create one text-to-SQL task over its relevant tables and gold execution contract."""
    data = dict(row.data)
    schema_id = data.get("schema_id")
    gold_sql = data.get("sql")
    questions = data.get("questions")
    if not isinstance(schema_id, str) or not schema_id.strip():
        return source_defect("missing_schema_id", "schema_id must be a nonempty string")
    if not isinstance(gold_sql, str) or not gold_sql.strip():
        return source_defect("missing_gold_sql", "sql must be a nonempty string")
    question = questions.get("verbose") if isinstance(questions, dict) else None
    if not isinstance(question, str) or not question.strip():
        return source_defect("missing_question", "the verbose phrasing must be a nonempty string")
    tables = _relevant_tables(data.get("relevant_tables"))
    if tables is None:
        return source_defect("missing_relevant_tables", "relevant_tables must be a nonempty JSON list")
    schema_path = context.inputs[SCHEMAS_INPUT] / SCHEMA_PREPARED_SUBDIR / f"{schema_id}.json.zlib"
    try:
        document = _schema_document(str(schema_path))
    except FileNotFoundError:
        return source_defect("missing_schema", f"no prepared schema payload for {schema_id}")
    except ValueError as error:
        return source_defect("invalid_schema_content", f"schema {schema_id}: {error}")
    full_schema = document.full_schema
    content = document.content
    if not full_schema.strip():
        return source_defect("missing_schema_ddl", f"schema {schema_id} has no DDL")
    missing_tables = sorted(set(tables) - _ddl_tables(full_schema))
    if missing_tables:
        return source_defect("missing_schema_table", f"schema {schema_id} has no tables: {', '.join(missing_tables)}")
    rows = {table: content.get(table, []) for table in tables}
    schema_payload = zlib.compress(
        json.dumps({"full_schema": full_schema, "rows": rows}, separators=(",", ":"), ensure_ascii=False).encode(),
        1,
    )
    ddl = _ddl_for_tables(full_schema, set(tables))
    prompt = f"{question.strip()}\n\nDatabase schema (SQLite):\n```sql\n{ddl}\n```\n{SQL_INSTRUCTION}"
    package = script_package(
        (*grade_script(GRADE_SCRIPT), *SCORE_FILES, inline_resource(SCHEMA_PAYLOAD, schema_payload)),
        {
            "gold_sql": gold_sql.strip(),
            "order_significant": text_to_sql_scoring.has_top_level_order_by(gold_sql),
        },
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=prompt),),
        package=package,
        evidence={
            "question_id": str(data.get("question_id") or ""),
            "schema_id": schema_id,
            "difficulty": str(data.get("difficulty") or ""),
            "relevant_tables": list(tables),
        },
        answer_format=StatedFormat(),
    )
    return task.model_copy(
        update={
            "tags": ("rlvr", "single-turn", "text-to-sql", "sql", "sqlite"),
            "labels": {
                "source_id": SOURCE_ID,
                "schema_id": schema_id,
                "difficulty": str(data.get("difficulty") or ""),
            },
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.TRL_LAB,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path=VERSION,
                family="text-to-sql",
                tags=("rlvr", "single-turn", "text-to-sql", "sql", "license:mit"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="sqale2-text-to-sql",
                source=HfSource(REPO, REVISION, (TRAIN_FILE,), SourceFormat.GENERATED, read=read_queries),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
                inputs={
                    SCHEMAS_INPUT: HfSource(
                        SCHEMAS_REPO,
                        SCHEMAS_REVISION,
                        TRAIN_SCHEMA_FILES,
                        SourceFormat.PARQUET,
                        prepare=prepare_schemas,
                    )
                },
                grader=GRADER_PACKAGES,
                resource_budget_bytes=RESOURCE_BUDGET_BYTES,
            ),
        )
    ]
