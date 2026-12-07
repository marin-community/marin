# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import socket
import ssl
from datetime import UTC, datetime, timedelta
from threading import Thread

import pytest

from experiments.post_training.task_curation.atlas_recovery.credentials import generate_credentials, tls_context


@pytest.mark.parametrize("trusted", [True, False], ids=["pinned-leaf", "different-leaf"])
def test_private_database_transport_authenticates_the_one_run_leaf_before_sending_credentials(tmp_path, trusted):
    now = datetime.now(UTC)
    first = generate_credentials(now=now, deadline=now + timedelta(minutes=45))
    other = generate_credentials(now=now, deadline=now + timedelta(minutes=45))
    certificate, private = tmp_path / "server.crt", tmp_path / "server.key"
    certificate.write_text(first.certificate)
    private.write_text(first.private_key)
    private.chmod(0o600)
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(certificate, private)
    outcomes = []
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(3)

        def serve():
            connection, _ = listener.accept()
            with connection:
                try:
                    encrypted = server_context.wrap_socket(connection, server_side=True)
                except ssl.SSLError:
                    outcomes.append("rejected-before-application-data")
                    return
                with encrypted:
                    outcomes.append(encrypted.recv(1))
                    encrypted.sendall(b"ok")

        thread = Thread(target=serve, daemon=True)
        thread.start()
        context = tls_context(first.certificate if trusted else other.certificate)
        try:
            if trusted:
                with socket.create_connection(listener.getsockname(), timeout=3) as connection:
                    with context.wrap_socket(connection, server_hostname="127.0.0.1") as encrypted:
                        encrypted.sendall(b"x")
                        assert encrypted.recv(2) == b"ok"
            else:
                with socket.create_connection(listener.getsockname(), timeout=3) as connection:
                    with pytest.raises(ssl.SSLCertVerificationError):
                        context.wrap_socket(connection, server_hostname="127.0.0.1")
        finally:
            thread.join(timeout=5)
    assert outcomes == ([b"x"] if trusted else ["rejected-before-application-data"])
