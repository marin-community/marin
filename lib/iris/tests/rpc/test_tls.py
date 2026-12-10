# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for intra-cluster controller TLS config, CA trust, and manifests."""

import datetime
import http.server
import ipaddress
import ssl
import threading
import urllib.error
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from finelog.client.log_client import LogClient
from iris.cluster.backends.k8s.bundle_fetch import _download_verified
from iris.cluster.config import (
    ControllerVmConfig,
    CoreweaveControllerConfig,
    CoreweaveControllerTlsConfig,
    CoreweavePlatformConfig,
    IrisClusterConfig,
    KubernetesProviderConfig,
    PlatformConfig,
    load_config,
    validate_config,
)
from iris.rpc.tls import IRIS_TLS_CA_FILE_ENV, controller_http_client


def _generate_ca_and_server_cert(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Generate an ephemeral ECDSA CA + loopback server cert for real TLS handshakes."""
    now = datetime.datetime.now(datetime.UTC)

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Iris Test Internal CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )

    srv_key = ec.generate_private_key(ec.SECP256R1())
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    ca_path = tmp_path / "ca.crt"
    cert_path = tmp_path / "tls.crt"
    key_path = tmp_path / "tls.key"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_path.write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_path, cert_path, key_path


class _OkHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b"tls-ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        del format, args


def test_controller_http_client_and_bundle_fetch_verify_against_custom_ca(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clients with IRIS_TLS_CA_FILE trust the custom internal CA and reject untrusted servers."""
    ca_path, cert_path, key_path = _generate_ca_and_server_cert(tmp_path)

    server = http.server.HTTPServer(("127.0.0.1", 0), _OkHandler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"https://127.0.0.1:{port}/health"
    try:
        # Without IRIS_TLS_CA_FILE, controller_http_client returns None and bundle_fetch rejects the custom CA.
        monkeypatch.delenv(IRIS_TLS_CA_FILE_ENV, raising=False)
        assert controller_http_client(url) is None
        with pytest.raises(urllib.error.URLError):
            _download_verified(url, expected_sha=None, label="untrusted-ca")

        # With IRIS_TLS_CA_FILE set, public HTTPS origins keep the default public root store,
        # while in-cluster (.svc.cluster.local) and IRIS_CONTROLLER_ADDRESS origins use the custom CA.
        monkeypatch.setenv(IRIS_TLS_CA_FILE_ENV, str(ca_path))
        monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", f"https://127.0.0.1:{port}")
        assert controller_http_client(f"http://127.0.0.1:{port}") is None
        assert controller_http_client("https://iris.oa.dev") is None
        assert controller_http_client("https://iris-controller-svc.iris.svc.cluster.local:10000") is not None

        client = controller_http_client(url)
        assert client is not None
        resp = client.get(url)
        assert resp.status == 200
        assert resp.content == b"tls-ok"

        assert _download_verified(url, expected_sha=None, label="trusted-ca") == b"tls-ok"

        # Proxied Finelog LogClient propagates controller_http_client to both LogService and StatsService stubs.
        log_client = LogClient.connect(
            "/system/log-server",
            resolver=lambda _name: f"https://127.0.0.1:{port}",
            http_client_factory=controller_http_client,
        )
        try:
            assert log_client._get_log_service_client()._http_client is client
            assert log_client._get_stats_client()._http_client is client
        finally:
            log_client.close()
    finally:
        server.shutdown()
        server.server_close()


def test_coreweave_tls_config_validation_and_east02a_loads() -> None:
    """Enabling controller.coreweave.tls requires an https:// controller_address and distinct loopback port."""
    base = IrisClusterConfig(
        name="cw-test",
        platform=PlatformConfig(coreweave=CoreweavePlatformConfig(region="US-EAST-02A")),
        kubernetes_provider=KubernetesProviderConfig(
            namespace="iris",
            controller_address="http://iris-controller-svc.iris.svc.cluster.local:10000",
        ),
        controller=ControllerVmConfig(
            coreweave=CoreweaveControllerConfig(
                port=10000,
                service_name="iris-controller-svc",
                scale_group="cpu",
                tls=CoreweaveControllerTlsConfig(),
            )
        ),
    )
    with pytest.raises(ValueError, match="must use https://"):
        validate_config(base)

    colliding = base.model_copy(deep=True)
    assert colliding.kubernetes_provider is not None
    assert colliding.controller.coreweave is not None
    assert colliding.controller.coreweave.tls is not None
    colliding.kubernetes_provider.controller_address = "https://iris-controller-svc.iris.svc.cluster.local:10000"
    colliding.controller.coreweave.tls.loopback_http_port = 10000
    with pytest.raises(ValueError, match="loopback_http_port"):
        validate_config(colliding)

    east02a = load_config(Path(__file__).parents[2] / "config" / "cw-us-east-02a.yaml")
    assert east02a.controller.coreweave is not None
    assert east02a.controller.coreweave.tls is not None
    assert east02a.kubernetes_provider is not None
    assert east02a.kubernetes_provider.controller_address.startswith("https://")
