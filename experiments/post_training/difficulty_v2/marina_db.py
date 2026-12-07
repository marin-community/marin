# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Marina HTTP SQL adapter for DifficultyDb using single-statement idempotent PostgreSQL queries."""

import json
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlparse

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import dialect as postgres_dialect
from sqlalchemy.exc import NoResultFound
from sqlalchemy.sql import Executable

from experiments.post_training.atlas_v2.models import LockHeldError
from experiments.post_training.difficulty_v2.db import (
    LOCKS,
    TRIALS,
    DifficultyDb,
    postgres_schema,
    utc_now,
)
from experiments.post_training.difficulty_v2.models import CellLease, SolverConfig

MarinaQuery = Callable[[str, dict[str, Any]], dict[str, Any]]
_PG_NAMED_DIALECT = postgres_dialect(paramstyle="named")
_PG_PARAM_CAST_RE = re.compile(r":([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)")
_BULK_INSERT_CHUNK = 200


def _normalize_pg_casts(sql: str) -> str:
    """Rewrite :param::TYPE to CAST(:param AS TYPE) so SQLAlchemy text() on Marina parses :param."""
    return _PG_PARAM_CAST_RE.sub(r"CAST(:\1 AS \2)", sql)


def _serialize_param(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


class _MarinaMappings:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._rows)

    def all(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def one(self) -> dict[str, Any]:
        if len(self._rows) != 1:
            raise NoResultFound(f"Expected exactly 1 row, got {len(self._rows)}")
        return self._rows[0]


class _MarinaScalars:
    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values)

    def all(self) -> list[Any]:
        return list(self._values)


class _MarinaResult:
    def __init__(self, response: dict[str, Any]) -> None:
        self._columns: list[str] = list(response.get("columns", []))
        self._rows: list[dict[str, Any]] = list(response.get("rows", []))
        self.rowcount: int = int(response.get("row_count", len(self._rows)))

    def mappings(self) -> _MarinaMappings:
        return _MarinaMappings(self._rows)

    def _first_column_values(self) -> list[Any]:
        if not self._rows:
            return []
        col = self._columns[0] if self._columns else next(iter(self._rows[0]))
        return [row[col] for row in self._rows]

    def scalars(self) -> _MarinaScalars:
        return _MarinaScalars(self._first_column_values())

    def scalar_one(self) -> Any:
        values = self._first_column_values()
        if len(values) != 1:
            raise NoResultFound(f"Expected exactly 1 row, got {len(values)}")
        return values[0]

    def scalar_one_or_none(self) -> Any:
        values = self._first_column_values()
        if not values:
            return None
        if len(values) != 1:
            raise NoResultFound(f"Expected at most 1 row, got {len(values)}")
        return values[0]

    def tuples(self) -> list[tuple[Any, ...]]:
        if not self._rows:
            return []
        cols = self._columns or list(self._rows[0])
        return [tuple(row[col] for col in cols) for row in self._rows]


class _MarinaConnection:
    """Minimal SQLAlchemy-compatible Connection over Marina's single-statement HTTP /query API."""

    dialect = _PG_NAMED_DIALECT

    def __init__(self, query: MarinaQuery) -> None:
        self._query = query

    def execution_options(self, **_kwargs: Any) -> "_MarinaConnection":
        return self

    def begin(self) -> None:
        return None

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def exec_driver_sql(self, sql: str, parameters: Mapping[str, Any] | None = None) -> _MarinaResult:
        params = {k: _serialize_param(v) for k, v in (parameters or {}).items()}
        return _MarinaResult(self._query(sql, params))

    def execute(
        self,
        statement: Executable,
        parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ) -> _MarinaResult:
        if isinstance(parameters, Sequence) and not isinstance(parameters, (str, bytes)):
            total_rows = 0
            for start in range(0, len(parameters), _BULK_INSERT_CHUNK):
                chunk = list(parameters[start : start + _BULK_INSERT_CHUNK])
                if not chunk:
                    continue
                compiled = statement.values(chunk).compile(dialect=_PG_NAMED_DIALECT)  # type: ignore[attr-defined]
                params = {k: _serialize_param(v) for k, v in compiled.params.items()}
                res = self._query(_normalize_pg_casts(str(compiled)), params)
                total_rows += int(res.get("row_count", 0))
            return _MarinaResult({"columns": [], "rows": [], "row_count": total_rows})
        compiled = statement.compile(dialect=_PG_NAMED_DIALECT)
        merged = dict(compiled.params)
        if isinstance(parameters, Mapping):
            merged.update(parameters)
        params = {k: _serialize_param(v) for k, v in merged.items()}
        return _MarinaResult(self._query(_normalize_pg_casts(str(compiled)), params))


class _MarinaEngine:
    """Minimal Engine shim exposing connect(), begin(), and dispose() for MarinaDifficultyDb."""

    def __init__(self, query: MarinaQuery) -> None:
        self._query = query

    @contextmanager
    def connect(self) -> Iterator[_MarinaConnection]:
        yield _MarinaConnection(self._query)

    @contextmanager
    def begin(self) -> Iterator[_MarinaConnection]:
        yield _MarinaConnection(self._query)

    def dispose(self) -> None:
        return None


def parse_marina_dsn(dsn: str) -> tuple[str, str | None]:
    """Parse ``marina://<applet_id>[?url=<service_url>]`` into ``(applet_id, service_url)``."""
    parsed = urlparse(dsn)
    if parsed.scheme != "marina":
        raise ValueError(f"Expected marina:// DSN, got: {dsn}")
    applet_id = parsed.netloc or parsed.path.lstrip("/")
    if not applet_id:
        raise ValueError(f"Marina DSN is missing an applet UUID: {dsn}")
    query_params = parse_qs(parsed.query)
    service_url = query_params.get("url", [None])[0] or os.environ.get("MARINA_URL")
    return applet_id, service_url


class MarinaDifficultyDb(DifficultyDb):
    """DifficultyDb backed by Marina's single-statement HTTP ``/a/<applet_id>/query`` API.

    Avoids multi-statement transactions and ``RETURNING`` clauses so Iris workers can write
    directly to live Atlas Postgres using Marina's existing authentication.
    """

    def __init__(self, query: MarinaQuery, *, now: Callable[[], datetime] = utc_now) -> None:
        self._query = query
        self.engine: Any = _MarinaEngine(query)
        self.now = now

    @classmethod
    def open(cls, dsn: str) -> "MarinaDifficultyDb":
        # Optional dependency: marina-client is installed in live environments, not minimal test images.
        from marina.client import DEFAULT_MARINA_URL, applet_query  # noqa: PLC0415

        applet_id, service_url = parse_marina_dsn(dsn)
        return cls(applet_query(service_url or DEFAULT_MARINA_URL, applet_id))

    def ensure_schema(self) -> None:
        """Apply idempotent single-statement DDL over Marina HTTP without multi-statement blocks."""
        for raw in postgres_schema().split(";\n"):
            lines = [line for line in raw.splitlines() if not line.strip().startswith("--")]
            statement = "\n".join(lines).strip().rstrip(";")
            if not statement:
                continue
            if statement.startswith("CREATE UNIQUE INDEX ") and "IF NOT EXISTS" not in statement:
                statement = statement.replace("CREATE UNIQUE INDEX ", "CREATE UNIQUE INDEX IF NOT EXISTS ", 1)
            elif statement.startswith("CREATE INDEX ") and "IF NOT EXISTS" not in statement:
                statement = statement.replace("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ", 1)
            self._query(statement, {})

    @contextmanager
    def cell_lease(
        self, panel_id: str, config: SolverConfig, run_id: str, iris_job_id: str | None, ttl: int
    ) -> Iterator[CellLease]:
        """Claim a cell atomically via single-statement ON CONFLICT DO UPDATE without RETURNING."""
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
        lease = CellLease(panel_id, config.solver_id, run_id, expires, config.fingerprint, config.attempts)
        try:
            yield lease
        finally:
            with self.engine.begin() as conn:
                conn.execute(
                    delete(LOCKS).where(
                        LOCKS.c.panel_id == panel_id, LOCKS.c.solver_id == config.solver_id, LOCKS.c.run_id == run_id
                    )
                )
