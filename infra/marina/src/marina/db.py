# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One Postgres for every app, one schema per app.

The kernel knows one database. Each app gets its own engine on it whose every connection
has ``search_path`` set to the app's schema (then ``public``, where extensions such as
pgvector live), so an app's tables, migration ledger, and queries are unqualified and
land in its own schema. Connections use a direct PostgreSQL URL (with optional verified
TLS CA bundle) rather than a cloud proxy.
"""

import os
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

import sqlalchemy
from rigging.postgres_tls import prepare_pg8000_connection
from rigging.secrets import get_secret
from sqlalchemy import event, text
from sqlalchemy.engine import Connection, Engine

POOL_SIZE = 2
MAX_OVERFLOW = 2
QUERY_ENGINE_CACHE_SIZE = 4
QUERY_POOL_SIZE = 1
QUERY_MAX_OVERFLOW = 1
GRANT_LOCK_TIMEOUT = "5s"
DATABASE_URL_ENV = "MARINA_DATABASE_URL"
DATABASE_SSLROOTCERT_ENV = "MARINA_DATABASE_SSLROOTCERT"
DATABASE_SSLCERT_ENV = "MARINA_DATABASE_SSLCERT"
DATABASE_SSLKEY_ENV = "MARINA_DATABASE_SSLKEY"
PGSSLROOTCERT_ENV = "PGSSLROOTCERT"
PGSSLCERT_ENV = "PGSSLCERT"
PGSSLKEY_ENV = "PGSSLKEY"
RUNNER_LOCK_PREFIX = "marina-runner:"
MIGRATION_LOCK_NAME = "marina-migrations"


class LockAcquisition(StrEnum):
    BLOCKING = "pg_advisory_lock"
    NONBLOCKING = "pg_try_advisory_lock"


@dataclass(frozen=True)
class UrlDatabase:
    """A Postgres reached by SQLAlchemy URL with optional TLS CA and client credentials."""

    url: str
    sslrootcert: str | None = None
    sslcert: str | None = None
    sslkey: str | None = None


DatabaseSpec = UrlDatabase


def pg8000_url_and_connect_args(
    url: str,
    *,
    sslrootcert: str | None = None,
    sslcert: str | None = None,
    sslkey: str | None = None,
) -> tuple[sqlalchemy.URL, dict[str, object]]:
    """Normalize a PostgreSQL URL for ``pg8000`` and build its TLS/mTLS ``connect_args``."""
    prepared = prepare_pg8000_connection(url, sslrootcert=sslrootcert, sslcert=sslcert, sslkey=sslkey)
    return sqlalchemy.make_url(prepared.url), prepared.connect_args


def database_from_env(
    environ: Mapping[str, str] | None = None,
    *,
    url_env: str = DATABASE_URL_ENV,
    sslrootcert_env: str = DATABASE_SSLROOTCERT_ENV,
    sslcert_env: str = DATABASE_SSLCERT_ENV,
    sslkey_env: str = DATABASE_SSLKEY_ENV,
) -> UrlDatabase | None:
    """Resolve a PostgreSQL URL (from secrets/env) and optional TLS/mTLS file paths, or None when unset."""
    if environ is None:
        url = (get_secret(url_env) or "").strip() or None
        env: Mapping[str, str] = os.environ
    else:
        url = (environ.get(url_env) or "").strip() or None
        env = environ
    if not url:
        return None
    sslrootcert = (env.get(sslrootcert_env) or env.get(PGSSLROOTCERT_ENV) or "").strip() or None
    sslcert = (env.get(sslcert_env) or env.get(PGSSLCERT_ENV) or "").strip() or None
    sslkey = (env.get(sslkey_env) or env.get(PGSSLKEY_ENV) or "").strip() or None
    return UrlDatabase(url=url, sslrootcert=sslrootcert, sslcert=sslcert, sslkey=sslkey)


def _bare_engine(spec: DatabaseSpec, *, pool_size: int = POOL_SIZE, max_overflow: int = MAX_OVERFLOW) -> Engine:
    prepared = prepare_pg8000_connection(
        spec.url,
        sslrootcert=spec.sslrootcert,
        sslcert=spec.sslcert,
        sslkey=spec.sslkey,
    )
    engine = sqlalchemy.create_engine(
        prepared.url,
        connect_args=prepared.connect_args,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,
    )
    tls_cache = prepared.tls_cache
    if tls_cache is not None:

        @event.listens_for(engine, "do_connect")
        def _refresh_ssl_context(_dialect, _conn_rec, _cargs, cparams) -> None:
            cparams["ssl_context"] = tls_cache.get_context()

    return engine


def schema_name(app: str) -> str:
    """The Postgres schema for an app: hyphens become underscores."""
    return app.replace("-", "_")


def grant_read_on_connection(connection: Connection, schema: str, role: str) -> None:
    """Let ``role`` read existing and future relations in ``schema`` within a caller transaction.

    ``GRANT`` takes each table's exclusive lock, which would otherwise queue behind a long
    write and hold every reader behind it, so the grant gives up rather than wait.
    """
    connection.execute(text(f"SET LOCAL lock_timeout = '{GRANT_LOCK_TIMEOUT}'"))
    connection.execute(text(f'GRANT USAGE ON SCHEMA "{schema}" TO "{role}"'))
    connection.execute(text(f'GRANT SELECT ON ALL TABLES IN SCHEMA "{schema}" TO "{role}"'))
    connection.execute(text(f'GRANT SELECT ON ALL SEQUENCES IN SCHEMA "{schema}" TO "{role}"'))
    connection.execute(text(f'ALTER DEFAULT PRIVILEGES IN SCHEMA "{schema}" GRANT SELECT ON TABLES TO "{role}"'))
    connection.execute(text(f'ALTER DEFAULT PRIVILEGES IN SCHEMA "{schema}" GRANT SELECT ON SEQUENCES TO "{role}"'))


def revoke_read_on_connection(connection: Connection, schema: str, role: str) -> None:
    """Revoke existing and future read privileges for ``role`` in ``schema`` within a caller transaction."""
    connection.execute(text(f"SET LOCAL lock_timeout = '{GRANT_LOCK_TIMEOUT}'"))
    connection.execute(text(f'ALTER DEFAULT PRIVILEGES IN SCHEMA "{schema}" REVOKE SELECT ON TABLES FROM "{role}"'))
    connection.execute(text(f'ALTER DEFAULT PRIVILEGES IN SCHEMA "{schema}" REVOKE SELECT ON SEQUENCES FROM "{role}"'))
    connection.execute(text(f'REVOKE SELECT ON ALL TABLES IN SCHEMA "{schema}" FROM "{role}"'))
    connection.execute(text(f'REVOKE SELECT ON ALL SEQUENCES IN SCHEMA "{schema}" FROM "{role}"'))
    connection.execute(text(f'REVOKE USAGE ON SCHEMA "{schema}" FROM "{role}"'))


def engine_for(spec: DatabaseSpec, app: str, *, create_schema: bool = True) -> Engine:
    """An engine with its own pool whose connections search the app's schema first.

    When ``create_schema`` is True (the default), the schema is created if it does not exist,
    so standalone test services own no setup step. Pass ``create_schema=False`` when callers
    defer schema creation to migration or connect to a read-only replica without DDL access.
    """
    schema = schema_name(app)
    engine = _bare_engine(spec)

    @event.listens_for(engine, "connect")
    def _set_search_path(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        # Valid before the schema exists: Postgres resolves search_path at lookup time.
        cursor.execute(f'SET search_path TO "{schema}", public')
        cursor.close()
        # pg8000 opens a transaction implicitly; without a commit the pool's reset-on-return
        # rollback undoes the SET and the connection falls back to public.
        dbapi_connection.commit()

    if create_schema:
        with engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
    return engine


def engine_for_role(
    spec: DatabaseSpec,
    schema: str,
    role: str,
    *,
    pool_size: int = POOL_SIZE,
    max_overflow: int = MAX_OVERFLOW,
) -> Engine:
    """An engine whose connections assume a pre-provisioned role and schema."""
    engine = _bare_engine(spec, pool_size=pool_size, max_overflow=max_overflow)

    @event.listens_for(engine, "connect")
    def _set_role_and_search_path(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute(f'SET ROLE "{role}"')
        cursor.execute(f'SET search_path TO "{schema}", public')
        cursor.close()
        dbapi_connection.commit()

    return engine


@dataclass
class _QueryEngine:
    engine: Engine
    users: int = 0
    retained: bool = True


def _query_engine(spec: DatabaseSpec, schema: str, role: str) -> Engine:
    engine = engine_for_role(spec, schema, role, pool_size=QUERY_POOL_SIZE, max_overflow=QUERY_MAX_OVERFLOW)

    @event.listens_for(engine, "reset")
    def reset_session(dbapi_connection, _record, reset_state) -> None:
        if reset_state.terminate_only:
            return
        # SQL requests previously got fresh sessions. Drop temporary objects, GUCs,
        # listeners and advisory locks before sharing a connection with another request.
        dbapi_connection.rollback()
        autocommit = dbapi_connection.autocommit
        dbapi_connection.autocommit = True
        try:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("DISCARD ALL")
                cursor.execute(f'SET ROLE "{role}"')
                cursor.execute(f'SET search_path TO "{schema}", public')
            finally:
                cursor.close()
        finally:
            dbapi_connection.autocommit = autocommit

    return engine


class QueryEngineCache:
    """Bound idle SQL-request pools and retire active pools after their last user.

    Each role/schema pair has its own pool. Evicted pools can finish in-flight
    requests before disposal closes their connections.
    """

    def __init__(self, database: DatabaseSpec, capacity: int = QUERY_ENGINE_CACHE_SIZE):
        self._database = database
        self._capacity = capacity
        self._engines: OrderedDict[tuple[str, str], _QueryEngine] = OrderedDict()
        self._lock = threading.Lock()
        self._closed = False

    @contextmanager
    def engine(self, schema: str, role: str) -> Iterator[Engine]:
        """Lease the fixed-role pool until the caller has returned its connections."""
        evicted = None
        with self._lock:
            if self._closed:
                raise RuntimeError("query engine cache is closed")
            key = (schema, role)
            entry = self._engines.pop(key, None)
            if entry is None:
                entry = _QueryEngine(_query_engine(self._database, schema, role))
            self._engines[key] = entry
            entry.users += 1
            if len(self._engines) > self._capacity:
                _, retired = self._engines.popitem(last=False)
                retired.retained = False
                if retired.users == 0:
                    evicted = retired.engine
        try:
            if evicted is not None:
                evicted.dispose()
            yield entry.engine
        finally:
            with self._lock:
                entry.users -= 1
                dispose = not entry.retained and entry.users == 0
            if dispose:
                entry.engine.dispose()

    def close(self) -> None:
        """Close idle pools now and active pools when their leases finish."""
        with self._lock:
            self._closed = True
            idle = []
            for entry in self._engines.values():
                entry.retained = False
                if entry.users == 0:
                    idle.append(entry.engine)
            self._engines.clear()
        for engine in idle:
            engine.dispose()


@contextmanager
def _advisory_lock(spec: DatabaseSpec, name: str, acquisition: LockAcquisition) -> Iterator[bool]:
    engine = _bare_engine(spec)
    try:
        with engine.connect() as conn:
            if conn.dialect.name != "postgresql":
                yield True
                return
            result = conn.execute(
                text(f"SELECT {acquisition.value}(hashtext(:name))"),
                {"name": name},
            ).scalar()
            acquired = acquisition is LockAcquisition.BLOCKING or bool(result)
            conn.commit()
            try:
                yield acquired
            finally:
                if acquired:
                    conn.execute(
                        text("SELECT pg_advisory_unlock(hashtext(:name))"),
                        {"name": name},
                    )
                    conn.commit()
    finally:
        engine.dispose()


@contextmanager
def runner_lock(spec: DatabaseSpec, runner: str) -> Iterator[bool]:
    """Try to lease a scheduled runner, returning false when another execution owns it."""
    with _advisory_lock(spec, f"{RUNNER_LOCK_PREFIX}{runner}", LockAcquisition.NONBLOCKING) as acquired:
        yield acquired


@contextmanager
def migration_lock(spec: DatabaseSpec) -> Iterator[None]:
    """Serialize schema migrations across every runner and deployment."""
    with _advisory_lock(spec, MIGRATION_LOCK_NAME, LockAcquisition.BLOCKING) as acquired:
        assert acquired
        yield
