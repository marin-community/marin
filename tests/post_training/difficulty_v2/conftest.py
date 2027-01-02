# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real SQLite/Atlas pins and TaskCompendium task fixtures."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from rolloutengine.test_support import machine_runtime, rollout_limits
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import make_url
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)
from verifyit.spec import McqSpec

from experiments.post_training.atlas_v2.db import METADATA as ATLAS_METADATA
from experiments.post_training.atlas_v2.db import TABLES
from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY, GraderType
from experiments.post_training.atlas_v2.models import TaskSpec as AtlasTask
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.difficulty_v2.db import DifficultyDb
from experiments.post_training.difficulty_v2.models import RuntimeSettings, SolverConfig, SourcePin


def pytest_addoption(parser):
    parser.addoption("--difficulty-postgres-dsn", default=None, help="Isolated local PostgreSQL for Difficulty tests")


@pytest.fixture
def db(tmp_path: Path, request) -> Iterator[DifficultyDb]:
    dsn = request.config.getoption("--difficulty-postgres-dsn")
    schema = "difficulty_test_" + uuid4().hex
    admin = create_engine(dsn) if dsn else None
    if admin is not None:
        with admin.begin() as conn:
            conn.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
        engine = create_engine(make_url(dsn).update_query_dict({"options": f"-csearch_path={schema}"}))
    else:
        engine = create_engine(f"sqlite:///{tmp_path / 'atlas.sqlite'}")
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
    ATLAS_METADATA.create_all(engine)
    database = DifficultyDb(engine, now=lambda: datetime(2026, 12, 6, 12, tzinfo=UTC))
    # Exercise the standalone deployment DDL as well as the production SQLAlchemy bindings.
    ddl = Path("experiments/post_training/difficulty_v2/schema.sql").read_text()
    with engine.begin() as conn:
        for statement in ddl.split(";"):
            if statement.strip():
                conn.exec_driver_sql(statement)
    database.ensure_schema()
    with engine.begin() as conn:
        conn.execute(
            insert(TABLES["loads"]).values(
                load_id="load-1",
                main_commit_sha="a" * 40,
                run_id="run",
                available_sources=1,
                pending_sources=0,
                excluded_sources=0,
                total_tasks=6,
                created_at="2026-12-06T12:00:00+00:00",
            )
        )
        conn.execute(
            insert(TABLES["current"]).values(
                singleton_id=1, load_id="load-1", flipped_by_run_id="run", updated_at="2026-12-06T12:00:00+00:00"
            )
        )
    yield database
    database.close()
    if admin is not None:
        with admin.begin() as conn:
            conn.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()


@pytest.fixture
def store(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(tmp_path / "objects")


@pytest.fixture
def solver() -> SolverConfig:
    return SolverConfig(
        "small",
        "fixture-model",
        64,
        0.0,
        2,
        "difficulty-v2-runtime-test",
        RuntimeSettings(
            limits=rollout_limits(attempt_timeout=30, model_turn_timeout=10),
            machine=machine_runtime(),
            command_timeout=5,
        ),
    )


@pytest.fixture
def tasks() -> list[TaskSpec]:
    return [
        TaskSpec(
            id=f"task::{index}",
            context=ConversationInput(events=(TextMessage(role="user", content=f"Question {index}: choose A or B"),)),
            environment_requirements=EnvironmentRequirements(),
            answer_type=AnswerType.TEXT,
            answer_format=PlainText(),
            grader=verifyit_package(McqSpec(expected="B", options=2)).grader,
            source=Source(dataset="fixture", revision="1", row=str(index), importer_revision="1"),
            labels={"subset_id": "rare" if index == 0 else "common"},
        )
        for index in range(6)
    ]


@pytest.fixture
def source(db: DifficultyDb, store: LocalObjectStore, tasks: list[TaskSpec]) -> SourcePin:
    rows = [
        AtlasTask(
            task.id,
            "Question",
            GraderType.RULE_BASED,
            grader_config={TASKCOMPENDIUM_SPEC_KEY: task.model_dump(mode="json")},
        ).to_row()
        for task in tasks
    ]
    uri, digest = store.write_parquet_immutable("s3://regional/tasks.parquet", rows)
    pin = SourcePin("fixture/source", uri, digest, len(rows))
    with db.engine.begin() as conn:
        conn.execute(
            insert(TABLES["load_sources"]).values(
                load_id="load-1",
                source_id=pin.source_id,
                status="Available",
                final_tasks_uri=uri,
                final_tasks_sha256=digest,
                final_task_count=len(rows),
                receipts_json="[]",
            )
        )
    return pin
