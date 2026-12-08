# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import datetime as dt
import ssl
import uuid
from pathlib import Path

import pg8000.dbapi
import pytest
import sqlalchemy
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from marina.database_setup import DEFAULT_SERVICE_ROLE, applet_provisioning_statements
from marina.db import (
    CloudSqlDatabase,
    QueryEngineCache,
    UrlDatabase,
    database_from_env,
    pg8000_url_and_connect_args,
)
from marina.testing import isolated_database
from sqlalchemy import text


@pytest.mark.parametrize("retirement", ["evict", "close"])
def test_query_cache_retirement_keeps_active_connector_until_connections_return(
    database_url: str, monkeypatch: pytest.MonkeyPatch, retirement: str
) -> None:
    url = sqlalchemy.make_url(database_url)
    assert url.username is not None and url.database is not None
    username = url.username
    database = url.database
    connectors = []

    class LocalConnector:
        """Replace the Cloud SQL transport with the disposable local Postgres."""

        def __init__(self, **_options: object):
            self.closed = False
            connectors.append(self)

        def connect(self, *_args: object, **_options: object):
            if self.closed:
                raise RuntimeError("connector closed while requests still need connections")
            return pg8000.dbapi.connect(
                user=username,
                password=url.password,
                host=url.host,
                port=url.port,
                database=database,
            )

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("marina.db.Connector", LocalConnector)
    cache = QueryEngineCache(CloudSqlDatabase("local", database, username), capacity=1)
    try:
        with cache.engine("public", username) as first:
            with first.connect() as connection:
                original_pid = connection.execute(text("SELECT pg_backend_pid()")).scalar_one()
                if retirement == "evict":
                    with cache.engine("pg_catalog", username) as other:
                        with other.connect() as other_connection:
                            assert other_connection.execute(text("SELECT current_schema()")).scalar_one() == "pg_catalog"
                else:
                    cache.close()
                assert not connectors[0].closed
                # An active request can need a second connection after eviction.
                # Closing the connector with the first connection checked out breaks this.
                with first.connect() as sibling:
                    assert sibling.execute(text("SELECT pg_backend_pid()")).scalar_one() != original_pid
                assert connection.execute(text("SELECT current_schema()")).scalar_one() == "public"
        assert connectors[0].closed
        if retirement == "evict":
            with cache.engine("public", username) as replacement:
                with replacement.connect() as connection:
                    assert connection.execute(text("SELECT pg_backend_pid()")).scalar_one() != original_pid
    finally:
        cache.close()
    assert all(connector.closed for connector in connectors)


def _write_self_signed_ca(path: Path) -> Path:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "marin-test-ca")])
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return path


def test_pg8000_tls_strips_libpq_query_params_and_builds_verified_ssl_context(tmp_path: Path) -> None:
    ca_file = _write_self_signed_ca(tmp_path / "ca.crt")
    raw_url = f"postgresql://marina:secret@pg.internal:5432/marina?sslmode=verify-full&sslrootcert={ca_file}"
    spec = database_from_env({"MARINA_DATABASE_URL": raw_url})
    assert spec == UrlDatabase(url=raw_url, sslrootcert=None)

    cleaned, connect_args = pg8000_url_and_connect_args(spec.url, sslrootcert=spec.sslrootcert)
    assert cleaned.drivername == "postgresql+pg8000"
    assert "sslmode" not in cleaned.query
    assert "sslrootcert" not in cleaned.query
    ctx = connect_args["ssl_context"]
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.check_hostname is True
    assert ctx.verify_mode is ssl.CERT_REQUIRED

    # Verify MARINA_DATABASE_SSLROOTCERT / PGSSLROOTCERT also build a verifying context.
    env_spec = database_from_env(
        {
            "MARINA_DATABASE_URL": "postgresql+pg8000://marina:secret@pg.internal:5432/marina",
            "MARINA_DATABASE_SSLROOTCERT": str(ca_file),
        }
    )
    assert isinstance(env_spec, UrlDatabase)
    assert env_spec.sslrootcert == str(ca_file)
    _, env_connect_args = pg8000_url_and_connect_args(env_spec.url, sslrootcert=env_spec.sslrootcert)
    env_ctx = env_connect_args["ssl_context"]
    assert isinstance(env_ctx, ssl.SSLContext)
    assert env_ctx.check_hostname is True
    assert env_ctx.verify_mode is ssl.CERT_REQUIRED

    disabled_url, disabled_args = pg8000_url_and_connect_args(
        "postgresql://marina:secret@pg.internal:5432/marina?sslmode=disable"
    )
    assert "sslmode" not in disabled_url.query
    assert disabled_args == {"ssl_context": False}


def test_default_non_iam_service_role_provisions_applet_schema(database_url: str) -> None:
    with isolated_database(database_url) as url:
        engine = sqlalchemy.create_engine(url)
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        f"""DO $$ BEGIN
                            CREATE ROLE "{DEFAULT_SERVICE_ROLE}" NOLOGIN;
                        EXCEPTION WHEN duplicate_object THEN NULL;
                        END $$"""
                    )
                )
                for statement in applet_provisioning_statements():
                    conn.execute(text(statement))
                applet_id = uuid.uuid4()
                role = conn.execute(
                    text("SELECT marina.provision_applet(CAST(:id AS UUID))"),
                    {"id": str(applet_id)},
                ).scalar_one()
                assert role == f"applet_{applet_id.hex}"
        finally:
            engine.dispose()
