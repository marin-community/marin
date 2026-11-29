# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-run scratch credentials; only secret references belong in persisted plans."""

import secrets
import ssl
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from sqlalchemy import URL, Engine, create_engine

from experiments.post_training.task_curation.atlas_recovery.manifest import GateManifest

BOOTSTRAP_PASSWORD = "ATLAS_GATE_BOOTSTRAP_PASSWORD"
COMMAND_PASSWORD = "ATLAS_GATE_COMMAND_PASSWORD"
READER_PASSWORD = "ATLAS_GATE_READER_PASSWORD"
TLS_CERTIFICATE = "ATLAS_GATE_TLS_CERTIFICATE"
TLS_PRIVATE_KEY = "ATLAS_GATE_TLS_PRIVATE_KEY"
COMMAND_ROLE = "atlas_gate_command"
READER_ROLE = "atlas_gate_reader"
OWNER_ROLE = "atlas_gate_owner"


@dataclass(frozen=True)
class Credentials:
    bootstrap_password: str = field(repr=False)
    command_password: str = field(repr=False)
    reader_password: str = field(repr=False)
    certificate: str = field(repr=False)
    private_key: str = field(repr=False)

    def postgres_secrets(self) -> dict[str, str]:
        return {
            BOOTSTRAP_PASSWORD: self.bootstrap_password,
            COMMAND_PASSWORD: self.command_password,
            READER_PASSWORD: self.reader_password,
            TLS_CERTIFICATE: self.certificate,
            TLS_PRIVATE_KEY: self.private_key,
        }

    def control_secrets(self) -> dict[str, str]:
        return {
            COMMAND_PASSWORD: self.command_password,
            READER_PASSWORD: self.reader_password,
            TLS_CERTIFICATE: self.certificate,
        }

    def worker_secrets(self) -> dict[str, str]:
        return {COMMAND_PASSWORD: self.command_password, TLS_CERTIFICATE: self.certificate}


def generate_credentials(*, now: datetime, deadline: datetime) -> Credentials:
    """Create a dedicated TLS server leaf and independent passwords in memory."""
    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "atlas-recovery-r1")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(deadline + timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("atlas-recovery-r1")]), critical=False)
        .sign(private, hashes.SHA256())
    )
    return Credentials(
        bootstrap_password=secrets.token_urlsafe(48),
        command_password=secrets.token_urlsafe(48),
        reader_password=secrets.token_urlsafe(48),
        certificate=certificate.public_bytes(serialization.Encoding.PEM).decode(),
        private_key=private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
    )


def tls_context(certificate: str) -> ssl.SSLContext:
    """Trust the one-run server leaf independently of the task's ephemeral IP.

    The only trusted certificate is delivered as an explicit secret. The system
    CA pool is not loaded; an unrelated server leaf cannot authenticate.
    """
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cadata=certificate)
    return context


def database_engine(
    manifest: GateManifest,
    *,
    host: str,
    port: int,
    role: str,
    password: str,
    certificate: str,
) -> Engine:
    """Connect with the isolated scratch role and dedicated TLS trust anchor."""
    if role not in (COMMAND_ROLE, READER_ROLE):
        raise ValueError("network database access is restricted to the two scratch roles")
    url = URL.create(
        "postgresql+pg8000",
        username=role,
        password=password,
        host=host,
        port=port,
        database=manifest.database_name,
    )
    return create_engine(
        url, connect_args={"ssl_context": tls_context(certificate), "timeout": 10}, hide_parameters=True
    )
