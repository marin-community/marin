# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import datetime as dt
import os
import ssl
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from rigging.postgres_tls import (
    TlsContextCache,
    pg8000_url_and_connect_args,
    prepare_pg8000_connection,
)


def _generate_ca(tmp_path: Path) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate, Path]:
    ca_key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.UTC)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "rigging-test-ca")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(ca_key.public_key())
        .serial_number(1)
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    ca_file = tmp_path / "ca.crt"
    ca_file.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    return ca_key, ca_cert, ca_file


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


@pytest.mark.parametrize("downgrade_mode", ["prefer", "allow", "PREFER", "Allow"])
def test_rejects_downgrade_sslmodes(downgrade_mode: str) -> None:
    url = f"postgresql://marina:secret@pg.internal:5432/marina?sslmode={downgrade_mode}"
    with pytest.raises(ValueError, match="plaintext TLS fallback"):
        prepare_pg8000_connection(url)


def test_rejects_unknown_sslmode_and_invalid_combinations(tmp_path: Path) -> None:
    _, _, ca_file = _generate_ca(tmp_path)

    with pytest.raises(ValueError, match="unsupported sslmode"):
        prepare_pg8000_connection("postgresql://marina@pg.internal:5432/marina?sslmode=bogus")

    with pytest.raises(ValueError, match="sslcert and sslkey"):
        prepare_pg8000_connection("postgresql://marina@pg.internal:5432/marina", sslcert=str(ca_file))

    with pytest.raises(ValueError, match="sslcert and sslkey"):
        prepare_pg8000_connection("postgresql://marina@pg.internal:5432/marina", sslkey=str(ca_file))

    with pytest.raises(ValueError, match="sslmode=disable"):
        prepare_pg8000_connection(
            "postgresql://marina@pg.internal:5432/marina?sslmode=disable",
            sslrootcert=str(ca_file),
        )


def test_non_pg8000_and_non_postgres_urls_pass_through_unchanged() -> None:
    for url in (
        "sqlite+pysqlite:///tmp/test.db",
        "postgresql+psycopg://marina@pg.internal:5432/marina?sslmode=prefer",
    ):
        prepared = prepare_pg8000_connection(url)
        assert prepared.url == url
        assert prepared.connect_args == {}
        assert prepared.tls_cache is None


def test_normalizes_driver_strips_tls_params_and_preserves_other_query_params(tmp_path: Path) -> None:
    _, _, ca_file = _generate_ca(tmp_path)
    raw_url = (
        f"postgres://marina:p%40ss@pg.internal:5432/marina"
        f"?application_name=marina&sslmode=verify-full&sslrootcert={ca_file}"
    )
    cleaned_url, connect_args = pg8000_url_and_connect_args(raw_url)
    parts = urlsplit(cleaned_url)
    assert parts.scheme == "postgresql+pg8000"
    assert parts.netloc == "marina:p%40ss@pg.internal:5432"
    assert dict(parse_qsl(parts.query)) == {"application_name": "marina"}
    ctx = connect_args["ssl_context"]
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.check_hostname is True
    assert ctx.verify_mode is ssl.CERT_REQUIRED


def test_sslmode_variants_without_cert_files() -> None:
    disabled_url, disabled_args = pg8000_url_and_connect_args(
        "postgresql://marina@pg.internal:5432/marina?sslmode=disable"
    )
    assert urlsplit(disabled_url).query == ""
    assert disabled_args == {"ssl_context": False}

    _, req_args = pg8000_url_and_connect_args("postgresql://marina@pg.internal:5432/marina?sslmode=require")
    req_ctx = req_args["ssl_context"]
    assert isinstance(req_ctx, ssl.SSLContext)
    assert req_ctx.check_hostname is False
    assert req_ctx.verify_mode is ssl.CERT_NONE

    _, vca_args = pg8000_url_and_connect_args("postgresql://marina@pg.internal:5432/marina?sslmode=verify-ca")
    vca_ctx = vca_args["ssl_context"]
    assert isinstance(vca_ctx, ssl.SSLContext)
    assert vca_ctx.check_hostname is False
    assert vca_ctx.verify_mode is ssl.CERT_REQUIRED

    _, vfull_args = pg8000_url_and_connect_args("postgresql://marina@pg.internal:5432/marina?sslmode=verify-full")
    vfull_ctx = vfull_args["ssl_context"]
    assert isinstance(vfull_ctx, ssl.SSLContext)
    assert vfull_ctx.check_hostname is True
    assert vfull_ctx.verify_mode is ssl.CERT_REQUIRED

    plain = prepare_pg8000_connection("postgresql://marina@pg.internal:5432/marina")
    assert plain.url == "postgresql+pg8000://marina@pg.internal:5432/marina"
    assert plain.connect_args == {}
    assert plain.tls_cache is None


def test_tls_context_cache_reloads_rotated_client_cert_on_mtime_change(tmp_path: Path) -> None:
    ca_key, ca_cert, ca_file = _generate_ca(tmp_path)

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

    prepared = prepare_pg8000_connection(
        "postgresql://marina@pg.internal:5432/marina",
        sslrootcert=str(ca_file),
        sslcert=str(client_cert_file),
        sslkey=str(client_key_file),
    )
    assert isinstance(prepared.tls_cache, TlsContextCache)
    first_ctx = prepared.tls_cache.get_context()
    assert prepared.tls_cache.get_context() is first_ctx
    assert _mtls_handshake_peer_serial(server_ctx, first_ctx, "pg.internal") == 101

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

    rotated_ctx = prepared.tls_cache.get_context()
    assert rotated_ctx is not first_ctx
    assert _mtls_handshake_peer_serial(server_ctx, rotated_ctx, "pg.internal") == 202
