# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import datetime as dt
import os
import ssl
import uuid
from pathlib import Path

import pg8000
import pytest
import sqlalchemy
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from marina.applets import (
    AppletMode,
    AppletStore,
    IndexFallback,
    applet_role,
    package_applet,
    read_applet_package,
)
from marina.database_setup import (
    DEFAULT_SERVICE_ROLE,
    PUBLIC_APPLET_READER_ROLE,
    applet_provisioning_statements,
    ensure_applet_provisioning,
)
from marina.db import (
    QueryEngineCache,
    UrlDatabase,
    _bare_engine,
    database_from_env,
    engine_for,
    pg8000_url_and_connect_args,
)
from marina.server import MarinaConfig, MarinaSurface, create_app, sqlstate
from marina.testing import isolated_database
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError


@pytest.mark.parametrize("retirement", ["evict", "close"])
def test_query_cache_retirement_keeps_active_pool_until_connections_return(database_url: str, retirement: str) -> None:
    url = sqlalchemy.make_url(database_url)
    assert url.username is not None
    username = url.username
    cache = QueryEngineCache(UrlDatabase(database_url), capacity=1)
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
                # An active request can need a second connection after eviction.
                with first.connect() as sibling:
                    assert sibling.execute(text("SELECT pg_backend_pid()")).scalar_one() != original_pid
                assert connection.execute(text("SELECT current_schema()")).scalar_one() == "public"
        if retirement == "evict":
            with cache.engine("public", username) as replacement:
                with replacement.connect() as connection:
                    assert connection.execute(text("SELECT pg_backend_pid()")).scalar_one() != original_pid
    finally:
        cache.close()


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

    for cert_env in ("MARINA_DATABASE_SSLROOTCERT", "PGSSLROOTCERT"):
        env_spec = database_from_env(
            {
                "MARINA_DATABASE_URL": "postgresql+pg8000://marina:secret@pg.internal:5432/marina",
                cert_env: str(ca_file),
            }
        )
        assert env_spec == UrlDatabase(
            url="postgresql+pg8000://marina:secret@pg.internal:5432/marina",
            sslrootcert=str(ca_file),
        )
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

    with pytest.raises(ValueError, match="sslmode=disable"):
        pg8000_url_and_connect_args(
            "postgresql://marina:secret@pg.internal:5432/marina?sslmode=disable",
            sslrootcert=str(ca_file),
        )


def _issue_signed_cert(
    *,
    ca_key: ec.EllipticCurvePrivateKey,
    ca_cert: x509.Certificate,
    common_name: str,
    serial: int,
    eku: x509.ObjectIdentifier,
    dns_san: str | None = None,
) -> tuple[bytes, bytes]:
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)]))
        .issuer_name(ca_cert.subject)
        .public_key(leaf_key.public_key())
        .serial_number(serial)
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([eku]), critical=False)
    )
    if dns_san is not None:
        builder = builder.add_extension(x509.SubjectAlternativeName([x509.DNSName(dns_san)]), critical=False)
    cert = builder.sign(ca_key, hashes.SHA256())
    return (
        cert.public_bytes(serialization.Encoding.PEM),
        leaf_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )


def _mtls_handshake_peer_serial(server_ctx: ssl.SSLContext, client_ctx: ssl.SSLContext, server_hostname: str) -> int:
    client_in, client_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    server_in, server_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    client_ssl = client_ctx.wrap_bio(client_in, client_out, server_side=False, server_hostname=server_hostname)
    server_ssl = server_ctx.wrap_bio(server_in, server_out, server_side=True)
    client_done = server_done = False
    for _ in range(16):
        if not client_done:
            try:
                client_ssl.do_handshake()
                client_done = True
            except ssl.SSLWantReadError:
                pass
        if data := client_out.read():
            server_in.write(data)
        if not server_done:
            try:
                server_ssl.do_handshake()
                server_done = True
            except ssl.SSLWantReadError:
                pass
        if data := server_out.read():
            client_in.write(data)
        if client_done and server_done:
            break
    assert client_done and server_done
    der = server_ssl.getpeercert(binary_form=True)
    assert der is not None
    return x509.load_der_x509_certificate(der).serial_number


def test_pg8000_mtls_reloads_rotated_client_cert_on_new_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca_key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.UTC)
    ca_subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "marin-mtls-ca")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_subject)
        .issuer_name(ca_subject)
        .public_key(ca_key.public_key())
        .serial_number(1)
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    ca_file = tmp_path / "ca.crt"
    ca_file.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))

    server_cert_pem, server_key_pem = _issue_signed_cert(
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="pg.internal",
        serial=10,
        eku=ExtendedKeyUsageOID.SERVER_AUTH,
        dns_san="pg.internal",
    )
    server_cert_file = tmp_path / "server.crt"
    server_key_file = tmp_path / "server.key"
    server_cert_file.write_bytes(server_cert_pem)
    server_key_file.write_bytes(server_key_pem)

    server_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=str(ca_file))
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.load_cert_chain(certfile=str(server_cert_file), keyfile=str(server_key_file))

    client_cert_file = tmp_path / "tls.crt"
    client_key_file = tmp_path / "tls.key"
    cert1_pem, key1_pem = _issue_signed_cert(
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="marina",
        serial=101,
        eku=ExtendedKeyUsageOID.CLIENT_AUTH,
    )
    client_cert_file.write_bytes(cert1_pem)
    client_key_file.write_bytes(key1_pem)

    # Query params sslcert/sslkey are stripped cleanly and mismatched/disabled inputs fail fast.
    query_url = (
        f"postgresql://marina@pg.internal:5432/marina"
        f"?sslmode=verify-full&sslrootcert={ca_file}&sslcert={client_cert_file}&sslkey={client_key_file}"
    )
    cleaned_url, query_args = pg8000_url_and_connect_args(query_url)
    assert not ({"sslmode", "sslrootcert", "sslcert", "sslkey"} & set(cleaned_url.query))
    assert isinstance(query_args["ssl_context"], ssl.SSLContext)

    with pytest.raises(ValueError, match="sslcert and sslkey"):
        pg8000_url_and_connect_args("postgresql://marina@pg.internal:5432/marina", sslcert=str(client_cert_file))
    with pytest.raises(ValueError, match="sslcert and sslkey"):
        pg8000_url_and_connect_args("postgresql://marina@pg.internal:5432/marina", sslkey=str(client_key_file))
    with pytest.raises(ValueError, match="sslmode=disable"):
        pg8000_url_and_connect_args(
            "postgresql://marina@pg.internal:5432/marina?sslmode=disable",
            sslcert=str(client_cert_file),
            sslkey=str(client_key_file),
        )

    for cert_env, key_env in (("MARINA_DATABASE_SSLCERT", "MARINA_DATABASE_SSLKEY"), ("PGSSLCERT", "PGSSLKEY")):
        env_spec = database_from_env(
            {
                "MARINA_DATABASE_URL": "postgresql://marina@pg.internal:5432/marina",
                "MARINA_DATABASE_SSLROOTCERT": str(ca_file),
                cert_env: str(client_cert_file),
                key_env: str(client_key_file),
            }
        )
        assert env_spec == UrlDatabase(
            url="postgresql://marina@pg.internal:5432/marina",
            sslrootcert=str(ca_file),
            sslcert=str(client_cert_file),
            sslkey=str(client_key_file),
        )

    observed_contexts: list[ssl.SSLContext] = []

    class _StopConnect(Exception):
        pass

    def capture_connect(*_args: object, **kwargs: object) -> None:
        ctx = kwargs["ssl_context"]
        assert isinstance(ctx, ssl.SSLContext)
        observed_contexts.append(ctx)
        raise _StopConnect()

    monkeypatch.setattr(pg8000, "connect", capture_connect)
    spec = UrlDatabase(
        url="postgresql://marina@pg.internal:5432/marina",
        sslrootcert=str(ca_file),
        sslcert=str(client_cert_file),
        sslkey=str(client_key_file),
    )
    engine = _bare_engine(spec)
    try:
        for _ in range(2):
            with pytest.raises(_StopConnect):
                engine.connect()
        assert len(observed_contexts) == 2
        assert observed_contexts[0] is observed_contexts[1]
        assert _mtls_handshake_peer_serial(server_ctx, observed_contexts[0], "pg.internal") == 101

        # Rotate client cert and key on disk and advance mtime_ns deterministically.
        old_cert_mtime = os.stat(client_cert_file).st_mtime_ns
        old_key_mtime = os.stat(client_key_file).st_mtime_ns
        cert2_pem, key2_pem = _issue_signed_cert(
            ca_key=ca_key,
            ca_cert=ca_cert,
            common_name="marina",
            serial=202,
            eku=ExtendedKeyUsageOID.CLIENT_AUTH,
        )
        client_cert_file.write_bytes(cert2_pem)
        client_key_file.write_bytes(key2_pem)
        os.utime(client_cert_file, ns=(old_cert_mtime + 1_000_000, old_cert_mtime + 1_000_000))
        os.utime(client_key_file, ns=(old_key_mtime + 1_000_000, old_key_mtime + 1_000_000))

        with pytest.raises(_StopConnect):
            engine.connect()
        assert len(observed_contexts) == 3
        assert observed_contexts[2] is not observed_contexts[0]
        assert _mtls_handshake_peer_serial(server_ctx, observed_contexts[2], "pg.internal") == 202
    finally:
        engine.dispose()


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


def test_public_applet_surface_skips_create_schema_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    # engine_for(..., create_schema=False) must never open a DB connection at startup
    # (which would execute CREATE SCHEMA and fail on a read-only replica / marina_public_ro).
    def fail_connect(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("read-only engine_for must not connect or run CREATE SCHEMA at startup")

    monkeypatch.setattr(pg8000, "connect", fail_connect)
    spec = UrlDatabase("postgresql://marina_public_ro@marin-postgres-ro.postgres.svc.cluster.local:5432/marina")
    ro_engine = engine_for(spec, "marina", create_schema=False)
    try:
        assert ro_engine is not None
    finally:
        ro_engine.dispose()

    # create_app() on PUBLIC_APPLETS surface constructs AppletStore(read_only=True) without connecting.
    app = create_app(
        MarinaConfig(
            data_root="s3://marin-us-east-02a/marin/marina-data",
            database=spec,
            surface=MarinaSurface.PUBLIC_APPLETS,
            public_applet_origin="https://public.applets.marina.oa.dev",
            applet_domains=frozenset({"atlas.oa.dev"}),
        )
    )
    assert app is not None


def test_public_applet_reader_grants_allow_reads_and_deny_writes(tmp_path: Path, database_url: str) -> None:
    role = PUBLIC_APPLET_READER_ROLE
    password = f"marina-ro-{uuid.uuid4().hex}"
    created_role = False
    published_role: str | None = None
    admin = sqlalchemy.create_engine(database_url)
    try:
        with admin.begin() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_roles WHERE rolname = :role"),
                {"role": role},
            ).scalar()
            if exists is None:
                conn.execute(text(f"CREATE ROLE \"{role}\" LOGIN PASSWORD '{password}'"))
                created_role = True
            else:
                conn.execute(text(f"ALTER ROLE \"{role}\" LOGIN PASSWORD '{password}'"))

        with isolated_database(database_url) as url:
            db_name = sqlalchemy.make_url(url).database
            assert db_name is not None
            with admin.begin() as conn:
                conn.execute(text(f'GRANT CONNECT ON DATABASE "{db_name}" TO "{role}"'))

            store = AppletStore(UrlDatabase(url))
            try:
                ensure_applet_provisioning(store.engine)
                store.migrate()

                applet_dir = tmp_path / "public-demo"
                (applet_dir / "dist").mkdir(parents=True)
                (applet_dir / "applet.toml").write_text('title = "Public Demo"\ndescription = "Static public demo"\n')
                (applet_dir / "dist" / "index.html").write_text("<!doctype html><h1>hello</h1>")

                published = store.publish(
                    read_applet_package(package_applet(applet_dir)),
                    "owner",
                    mode=AppletMode.PUBLIC,
                )
                published_role = applet_role(published.applet_id)
                store.bind_host("demo.atlas.oa.dev", published.applet_id)
            finally:
                store.close()

            ro_url = sqlalchemy.make_url(url).set(username=role, password=password).render_as_string(hide_password=False)
            ro_store = AppletStore(UrlDatabase(ro_url), read_only=True)
            try:
                # Verify SELECT on every applet registry table by explicit name rather than
                # deriving expectations from PUBLIC_APPLET_READ_TABLES.
                with ro_store.engine.connect() as conn:
                    for table in ("applets", "applet_versions", "blobs", "applet_files", "applet_hosts"):
                        assert conn.execute(text(f'SELECT COUNT(*) FROM "marina"."{table}"')).scalar_one() >= 1

                # Exercise the public-applet serving read paths under marina_public_ro.
                assert ro_store.host_applet("demo.atlas.oa.dev") == published.applet_id
                assert ro_store.access_mode(published.applet_id) is AppletMode.PUBLIC
                assert ro_store.current_version(published.applet_id) == 1
                stored = ro_store.file(
                    published.applet_id,
                    1,
                    "",
                    accept_gzip=False,
                    index_fallback=IndexFallback.ANY_PATH,
                )
                assert stored.body == b"<!doctype html><h1>hello</h1>"

                # Verify DML and DDL writes are rejected with insufficient_privilege (42501).
                denied_writes = (
                    (
                        'INSERT INTO "marina"."applets" (id, title, description, owner) '
                        "VALUES (:id, 'denied', 'denied', 'denied')",
                        {"id": uuid.uuid4()},
                    ),
                    (
                        'UPDATE "marina"."applets" SET title = \'denied\' WHERE id = :id',
                        {"id": published.applet_id},
                    ),
                    (
                        'DELETE FROM "marina"."applet_hosts" WHERE hostname = :hostname',
                        {"hostname": "demo.atlas.oa.dev"},
                    ),
                    ('CREATE TABLE "marina"."unauthorized_write" (id INTEGER)', {}),
                    ('CREATE SCHEMA "unauthorized_schema"', {}),
                )
                for statement, params in denied_writes:
                    with pytest.raises(DBAPIError) as exc_info:
                        with ro_store.engine.begin() as conn:
                            conn.execute(text(statement), params)
                    assert sqlstate(exc_info.value) == "42501"
                    assert "permission denied" in str(exc_info.value).lower()
            finally:
                ro_store.close()
    finally:
        with admin.begin() as conn:
            if published_role is not None:
                conn.execute(text(f'DROP ROLE IF EXISTS "{published_role}"'))
            if created_role:
                conn.execute(text(f'DROP ROLE IF EXISTS "{role}"'))
        admin.dispose()
