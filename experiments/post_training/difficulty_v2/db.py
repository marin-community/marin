# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SQLAlchemy transactions over the Atlas database; no object-storage scans."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from finestore.rl.difficulty import DifficultyGap
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    inspect,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import dialect as postgres_dialect
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.postgresql.dml import Insert as PostgresInsert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.dialects.sqlite.dml import Insert as SqliteInsert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.schema import CreateColumn, CreateIndex, CreateTable
from sqlalchemy.sql.dml import Update
from taskcompendium.task_key import format_task_key, parse_task_key

from experiments.post_training.atlas_v2.db import TABLES as ATLAS_TABLES
from experiments.post_training.atlas_v2.models import LockHeldError
from experiments.post_training.difficulty_v2.models import (
    CellLease,
    FrozenOrigin,
    Panel,
    SolverConfig,
    SourcePin,
    Trial,
    TrialStatus,
)

METADATA = MetaData()
IMPORTS = Table(
    "atlas_difficulty_seal_imports",
    METADATA,
    Column("snapshot_id", Text, primary_key=True),
    Column("manifest_uri", Text, nullable=False),
    Column("manifest_sha256", Text, nullable=False),
    Column("scored_count", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)
PANELS = Table(
    "atlas_difficulty_panels",
    METADATA,
    Column("panel_id", Text, primary_key=True),
    Column("source_id", Text, nullable=False),
    Column("tasks_sha256", Text, nullable=False),
    Column("sample_size", Integer, CheckConstraint("sample_size > 0"), nullable=False),
    Column("seed", Integer),
    Column("origin_snapshot_id", Text, ForeignKey(IMPORTS.c.snapshot_id)),
    Column("origin_json", JSON().with_variant(JSONB(), "postgresql")),
    Column("task_keys_json", JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("source_id", "tasks_sha256", "sample_size", "seed"),
)
GAP_NAMES_SQL = ",".join(repr(gap.name) for gap in DifficultyGap)
TRIALS = Table(
    "atlas_difficulty_trials",
    METADATA,
    Column("panel_id", Text, ForeignKey(PANELS.c.panel_id), primary_key=True),
    Column("task_key", Text, primary_key=True),
    Column("solver_id", Text, primary_key=True),
    Column("attempt_idx", Integer, CheckConstraint("attempt_idx >= 0"), primary_key=True),
    Column("solver_fingerprint", Text, nullable=False),
    Column("origin_attempt_id", Text),
    Column("status", Text, CheckConstraint("status IN ('scored','infra_error','invalid_task')"), nullable=False),
    Column("reward", Float),
    Column("gap_reason", Text, CheckConstraint(f"gap_reason IS NULL OR gap_reason IN ({GAP_NAMES_SQL})")),
    Column("trace_uri", Text, nullable=False),
    Column("trace_sha256", Text, nullable=False),
    Column("prompt_tokens", Integer, nullable=False),
    Column("completion_tokens", Integer, nullable=False),
    Column("latency_ms", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    CheckConstraint(
        "(status = 'scored' AND reward >= 0 AND reward <= 1 AND reward IS NOT NULL "
        "AND gap_reason IS NULL) OR (status <> 'scored' AND reward IS NULL AND gap_reason IS NOT NULL)"
    ),
)
Index("atlas_difficulty_trials_origin_attempt_uidx", TRIALS.c.origin_attempt_id, unique=True)

LOCKS = Table(
    "atlas_difficulty_cell_locks",
    METADATA,
    Column("panel_id", Text, ForeignKey(PANELS.c.panel_id), primary_key=True),
    Column("solver_id", Text, primary_key=True),
    Column("run_id", Text, nullable=False),
    Column("iris_job_id", Text),
    Column("lease_expires_at", DateTime(timezone=True), nullable=False),
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class _UpdateResult(Protocol):
    @property
    def rowcount(self) -> int: ...


class _LeaseConnection(Protocol):
    def execute(self, statement: Update, /) -> _UpdateResult: ...


class DifficultyDb:
    """Own a Difficulty connection pool using Atlas v2's Core transaction pattern."""

    def __init__(self, engine: Engine, *, now: Callable[[], datetime] = utc_now):
        self.engine = engine
        self.now = now

    @classmethod
    def open(cls, dsn: str) -> "DifficultyDb":
        if dsn.startswith("marina://"):
            from experiments.post_training.difficulty_v2.marina_db import MarinaDifficultyDb  # noqa: PLC0415

            return MarinaDifficultyDb.open(dsn)
        return cls(create_engine(dsn))

    def ensure_schema(self) -> None:
        """Install tables and add historical-provenance columns to an existing PostgreSQL prototype."""
        METADATA.create_all(self.engine)
        with self.engine.begin() as conn:
            inspector = inspect(conn)
            panel_columns = {column["name"]: column for column in inspector.get_columns(PANELS.name)}
            if not panel_columns["seed"]["nullable"]:
                if conn.dialect.name != "postgresql":
                    raise ValueError("Use a fresh SQLite staging database; existing PostgreSQL schemas upgrade in place")
                conn.exec_driver_sql("ALTER TABLE atlas_difficulty_panels ALTER COLUMN seed DROP NOT NULL")
            for table, names in ((PANELS, ("origin_snapshot_id", "origin_json")), (TRIALS, ("origin_attempt_id",))):
                existing = {column["name"] for column in inspector.get_columns(table.name)}
                for name in names:
                    if name not in existing:
                        definition = str(CreateColumn(table.c[name]).compile(dialect=conn.dialect))
                        conn.exec_driver_sql(f"ALTER TABLE {table.name} ADD COLUMN {definition}")
                        if name == "origin_snapshot_id":
                            conn.exec_driver_sql(
                                "ALTER TABLE atlas_difficulty_panels ADD CONSTRAINT "
                                "atlas_difficulty_panels_origin_snapshot_fkey FOREIGN KEY (origin_snapshot_id) "
                                "REFERENCES atlas_difficulty_seal_imports (snapshot_id)"
                            )
            for index in TRIALS.indexes:
                index.create(conn, checkfirst=True)

    def close(self) -> None:
        self.engine.dispose()

    @contextmanager
    def snapshot_connection(self) -> Iterator[Connection]:
        """Open a REPEATABLE READ transaction on PostgreSQL (or a BEGIN transaction on SQLite)."""
        with self.engine.connect() as conn:
            if conn.dialect.name == "postgresql":
                conn = conn.execution_options(isolation_level="REPEATABLE READ")
            if conn.dialect.name == "sqlite":
                conn.exec_driver_sql("BEGIN")
            else:
                conn.begin()
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def active_load(self, conn: Connection) -> str:
        current = ATLAS_TABLES["current"]
        return conn.execute(select(current.c.load_id).where(current.c.singleton_id == 1)).scalar_one()

    def sources(self, conn: Connection, load_id: str) -> list[SourcePin]:
        table = ATLAS_TABLES["load_sources"]
        rows = conn.execute(select(table).where(table.c.load_id == load_id, table.c.status == "Available")).mappings()
        pins = []
        for row in rows:
            if (
                not row["final_tasks_uri"]
                or not row["final_tasks_sha256"]
                or row["final_task_count"] is None
                or row["final_task_count"] < 1
            ):
                raise ValueError(f"Available source lacks a final task pin: {row['source_id']}")
            pins.append(
                SourcePin(row["source_id"], row["final_tasks_uri"], row["final_tasks_sha256"], row["final_task_count"])
            )
        return sorted(pins, key=lambda pin: pin.source_id)

    def panel(self, panel_id: str) -> Panel:
        with self.engine.connect() as conn:
            row = conn.execute(select(PANELS).where(PANELS.c.panel_id == panel_id)).mappings().one()
        return Panel(
            row["panel_id"],
            row["source_id"],
            row["tasks_sha256"],
            row["sample_size"],
            row["seed"],
            tuple(parse_task_key(key) for key in row["task_keys_json"]),
            FrozenOrigin(**row["origin_json"]) if row["origin_json"] is not None else None,
        )

    def insert_panel(self, panel: Panel) -> Panel:
        with self.engine.begin() as conn:
            statement = (
                self.conflict_insert(conn, PANELS).values(**panel_values(panel, self.now())).on_conflict_do_nothing()
            )
            conn.execute(statement)
        existing = self.panel(panel.panel_id)
        if existing != panel:
            raise ValueError("Content-addressed panel conflict")
        return existing

    @staticmethod
    def conflict_insert(conn: Connection, table: Table) -> PostgresInsert | SqliteInsert:
        if conn.dialect.name == "postgresql":
            return pg_insert(table)
        if conn.dialect.name == "sqlite":
            return sqlite_insert(table)
        raise ValueError(f"Unsupported database: {conn.dialect.name}")

    @contextmanager
    def cell_lease(
        self, panel_id: str, config: SolverConfig, run_id: str, iris_job_id: str | None, ttl: int
    ) -> Iterator[CellLease]:
        """Atomically claim a cell; expiry and owner fencing apply to every receipt."""
        if self.panel(panel_id).origin is not None:
            raise ValueError("Frozen archive panels are immutable and cannot run new trials")
        if ttl < 1:
            raise ValueError("Lease TTL must be positive")
        now = self.now()
        expires = now + timedelta(seconds=ttl)
        with self.engine.begin() as conn:
            statement = self.conflict_insert(conn, LOCKS).values(
                panel_id=panel_id,
                solver_id=config.solver_id,
                run_id=run_id,
                iris_job_id=iris_job_id,
                lease_expires_at=expires,
            )
            result = conn.execute(
                statement.on_conflict_do_update(
                    index_elements=[LOCKS.c.panel_id, LOCKS.c.solver_id],
                    set_={"run_id": run_id, "iris_job_id": iris_job_id, "lease_expires_at": expires},
                    where=LOCKS.c.lease_expires_at <= now,
                )
            )
            if result.rowcount != 1:
                raise LockHeldError(f"Cell is leased: {panel_id}/{config.solver_id}")
        try:
            with self.engine.connect() as conn:
                fingerprints = (
                    conn.execute(
                        select(TRIALS.c.solver_fingerprint)
                        .where(TRIALS.c.panel_id == panel_id, TRIALS.c.solver_id == config.solver_id)
                        .distinct()
                    )
                    .scalars()
                    .all()
                )
            if any(value != config.fingerprint for value in fingerprints):
                raise ValueError("Solver configuration changed; use a new solver_id")
            yield CellLease(panel_id, config.solver_id, run_id, expires, config.fingerprint, config.attempts)
        finally:
            with self.engine.begin() as conn:
                conn.execute(
                    delete(LOCKS).where(
                        LOCKS.c.panel_id == panel_id, LOCKS.c.solver_id == config.solver_id, LOCKS.c.run_id == run_id
                    )
                )

    def missing(self, panel: Panel, config: SolverConfig) -> list[tuple[str, int]]:
        with self.engine.connect() as conn:
            complete = set(
                conn.execute(
                    select(TRIALS.c.task_key, TRIALS.c.attempt_idx).where(
                        TRIALS.c.panel_id == panel.panel_id,
                        TRIALS.c.solver_id == config.solver_id,
                        TRIALS.c.status != TrialStatus.INFRA_ERROR.value,
                    )
                ).tuples()
            )
        return [
            (format_task_key(key.source_id, key.task_id), attempt)
            for key in panel.task_keys
            for attempt in range(config.attempts)
            if (format_task_key(key.source_id, key.task_id), attempt) not in complete
        ]

    def _validate_trial_for_lease(self, lease: CellLease, trial: Trial) -> None:
        trial.validate()
        if (lease.panel_id, lease.solver_id) != (trial.panel_id, trial.solver_id):
            raise ValueError("Receipt is outside the leased cell")
        if trial.solver_fingerprint != lease.solver_fingerprint or trial.attempt_idx >= lease.attempts:
            raise ValueError("Receipt differs from the leased solver configuration")
        panel = self.panel(trial.panel_id)
        if trial.task_key not in panel.task_keys:
            raise ValueError("Trial is outside the panel")

    def _renew_lease(self, conn: _LeaseConnection, lease: CellLease, ttl: int) -> None:
        now = self.now()
        renewed = conn.execute(
            update(LOCKS)
            .where(
                LOCKS.c.panel_id == lease.panel_id,
                LOCKS.c.solver_id == lease.solver_id,
                LOCKS.c.run_id == lease.run_id,
                LOCKS.c.lease_expires_at > now,
            )
            .values(lease_expires_at=now + timedelta(seconds=ttl))
        )
        if renewed.rowcount != 1:
            raise LockHeldError("Cell lease expired or changed owners")

    def write_trial(self, lease: CellLease, trial: Trial, ttl: int) -> None:
        """Commit a validated receipt only while this worker owns a live cell lease."""
        self._validate_trial_for_lease(lease, trial)
        with self.engine.begin() as conn:
            self._renew_lease(conn, lease, ttl)
            values = trial_values(trial, self.now())
            statement = self.conflict_insert(conn, TRIALS).values(**values)
            conn.execute(
                statement.on_conflict_do_update(
                    index_elements=[TRIALS.c.panel_id, TRIALS.c.task_key, TRIALS.c.solver_id, TRIALS.c.attempt_idx],
                    set_=values,
                    where=TRIALS.c.status == TrialStatus.INFRA_ERROR.value,
                )
            )


def panel_values(panel: Panel, created_at: datetime) -> dict[str, Any]:
    return {
        "panel_id": panel.panel_id,
        "source_id": panel.source_id,
        "tasks_sha256": panel.tasks_sha256,
        "sample_size": panel.sample_size,
        "seed": panel.seed,
        "task_keys_json": [format_task_key(key.source_id, key.task_id) for key in panel.task_keys],
        "origin_snapshot_id": panel.origin.snapshot_id if panel.origin else None,
        "origin_json": asdict(panel.origin) if panel.origin else None,
        "created_at": created_at,
    }


def trial_values(trial: Trial, created_at: datetime) -> dict[str, Any]:
    trial.validate()
    return {
        "panel_id": trial.panel_id,
        "origin_attempt_id": trial.origin_attempt_id,
        "task_key": format_task_key(trial.task_key.source_id, trial.task_key.task_id),
        "solver_id": trial.solver_id,
        "solver_fingerprint": trial.solver_fingerprint,
        "attempt_idx": trial.attempt_idx,
        "status": trial.status.value,
        "reward": trial.reward,
        "gap_reason": trial.gap_reason.name if trial.gap_reason else None,
        "trace_uri": trial.trace_uri,
        "trace_sha256": trial.trace_sha256,
        "prompt_tokens": trial.prompt_tokens,
        "completion_tokens": trial.completion_tokens,
        "latency_ms": trial.latency_ms,
        "created_at": created_at,
    }


# Shared with the live Atlas sealed Difficulty reader.
SEALS = Table(
    "atlas_difficulty_seals",
    METADATA,
    Column("snapshot_id", Text, primary_key=True),
    Column("manifest_uri", Text, nullable=False),
    Column("manifest_sha256", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)
SEAL_LOADS = Table(
    "atlas_difficulty_seal_loads",
    METADATA,
    Column("load_id", Text, primary_key=True),
    Column("snapshot_id", Text, ForeignKey(SEALS.c.snapshot_id), nullable=False),
)
SEAL_CELLS = Table(
    "atlas_difficulty_seal_cells",
    METADATA,
    Column("snapshot_id", Text, ForeignKey(SEALS.c.snapshot_id), primary_key=True),
    Column("source_id", Text, primary_key=True),
    Column("solver", Text, primary_key=True),
    Column("cell", JSON().with_variant(JSONB(), "postgresql"), nullable=False),
)


def postgres_schema() -> str:
    """Render deployment DDL from the same metadata used by the writer."""
    header = "-- Generated by python -m experiments.post_training.difficulty_v2.db. Do not edit.\n"
    statements = [
        str(CreateTable(table, if_not_exists=True).compile(dialect=postgres_dialect())).strip()
        for table in METADATA.sorted_tables
    ]
    statements.extend(
        str(CreateIndex(index).compile(dialect=postgres_dialect()))
        for table in METADATA.sorted_tables
        for index in sorted(table.indexes, key=lambda index: index.name or "")
    )
    return "\n".join(line.rstrip() for line in (header + ";\n\n".join(statements) + ";\n").splitlines()) + "\n"


if __name__ == "__main__":
    print(postgres_schema(), end="")
