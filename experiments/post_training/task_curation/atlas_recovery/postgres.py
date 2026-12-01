# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded PostgreSQL-16 root with isolated roles and private task discovery."""

import os
import pwd
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

from finestore.atlas.schema import apply_migrations
from iris.client.client import iris_ctx
from iris.cluster.client import get_job_info
from iris.cluster.platforms.types import find_free_port
from rigging.secrets import require_secret
from rigging.timing import Duration, ExponentialBackoff
from sqlalchemy import URL, Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.atlas_recovery.control import acquire_permit, install_controls
from experiments.post_training.task_curation.atlas_recovery.credentials import (
    BOOTSTRAP_PASSWORD,
    COMMAND_PASSWORD,
    READER_PASSWORD,
    TLS_CERTIFICATE,
    TLS_PRIVATE_KEY,
)
from experiments.post_training.task_curation.atlas_recovery.deadline import absolute_deadline
from experiments.post_training.task_curation.atlas_recovery.manifest import REGION, GateManifest, JobKind, jobs
from experiments.post_training.task_curation.atlas_recovery.runtime_evidence import (
    read_build_evidence,
    seed_runtime_evidence,
)
from experiments.post_training.task_curation.atlas_recovery.sealed_objects import read_versioned
from experiments.post_training.task_curation.atlas_recovery.snapshot import dump_database
from experiments.post_training.task_curation.atlas_recovery.subjects import seed_gate

POSTGRES_BIN = Path("/usr/lib/postgresql/16/bin")
ROLE_BOOTSTRAP = """
CREATE ROLE atlas_gate_owner NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE;
DO $$ BEGIN
    EXECUTE format('CREATE ROLE atlas_gate_command LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD %L',
        current_setting('atlas_gate.command_password'));
    EXECUTE format('CREATE ROLE atlas_gate_reader LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD %L',
        current_setting('atlas_gate.reader_password'));
END $$;
GRANT CREATE ON DATABASE atlas_recovery_r1 TO atlas_gate_owner;
SET LOCAL ROLE atlas_gate_owner;
"""
ROLE_GRANTS = """
RESET ROLE;
REVOKE CREATE ON DATABASE atlas_recovery_r1 FROM atlas_gate_owner;
REVOKE ALL ON DATABASE atlas_recovery_r1 FROM PUBLIC;
GRANT CONNECT ON DATABASE atlas_recovery_r1 TO atlas_gate_command,atlas_gate_reader;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA atlas_ledger,atlas_recovery TO atlas_gate_command,atlas_gate_reader;
GRANT SELECT,INSERT,UPDATE ON ALL TABLES IN SCHEMA atlas_ledger,atlas_recovery TO atlas_gate_command;
GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA atlas_ledger,atlas_recovery TO atlas_gate_command;
GRANT SELECT ON ALL TABLES IN SCHEMA atlas_ledger,atlas_recovery TO atlas_gate_reader;
ALTER ROLE atlas_gate_command SET statement_timeout='15s';
ALTER ROLE atlas_gate_command SET lock_timeout='5s';
ALTER ROLE atlas_gate_reader SET default_transaction_read_only=on;
ALTER ROLE atlas_gate_reader SET statement_timeout='15s';
"""


def bootstrap_roles(engine: Engine, manifest: GateManifest, *, command_password: str, reader_password: str) -> None:
    """Install the full schema before granting any workflow or verifier access."""
    if engine.url.database != manifest.database_name:
        raise ValueError("credential bootstrap is restricted to the dedicated scratch database")
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "SELECT set_config('atlas_gate.command_password',:command,true),"
                    "set_config('atlas_gate.reader_password',:reader,true)"
                ),
                {"command": command_password, "reader": reader_password},
            )
            connection.exec_driver_sql(ROLE_BOOTSTRAP)
            apply_migrations(connection)
            install_controls(connection, manifest)
            connection.exec_driver_sql(ROLE_GRANTS)
    except DBAPIError:
        # PostgreSQL may include dynamic role SQL in an error's context. Never
        # propagate that context to an exception printer or the job log.
        raise RuntimeError("scratch credential/schema bootstrap failed; sensitive SQL context withheld") from None


def _private_file(path: Path, content: str, uid: int, gid: int) -> None:
    path.write_text(content)
    path.chmod(0o600)
    os.chown(path, uid, gid)


def _local_engine(socket: Path, port: int, database: str) -> Engine:
    return create_engine(
        URL.create("postgresql+pg8000", username="postgres", database=database),
        connect_args={"unix_sock": str(socket / f".s.PGSQL.{port}"), "timeout": 5},
        hide_parameters=True,
    )


@dataclass(frozen=True)
class PostgresFiles:
    data: Path
    socket: Path
    certificate: str


@dataclass(frozen=True)
class PostgresServer:
    files: PostgresFiles
    port: int
    process: subprocess.Popen[bytes]
    admin: Engine
    database: Engine


def initialize_cluster(root: Path, output: BinaryIO) -> PostgresFiles:
    account = pwd.getpwnam("postgres")
    os.chown(root, account.pw_uid, account.pw_gid)
    data, socket = root / "data", root / "socket"
    socket.mkdir(mode=0o700)
    os.chown(socket, account.pw_uid, account.pw_gid)
    password_file = root / "bootstrap-password"
    _private_file(password_file, require_secret(BOOTSTRAP_PASSWORD), account.pw_uid, account.pw_gid)
    subprocess.run(
        [
            "gosu",
            "postgres",
            str(POSTGRES_BIN / "initdb"),
            "-D",
            str(data),
            "-U",
            "postgres",
            "--pwfile",
            str(password_file),
            "--auth-local=trust",
            "--auth-host=reject",
        ],
        check=True,
        stdout=output,
        stderr=subprocess.STDOUT,
        timeout=60,
    )
    password_file.unlink()
    certificate = require_secret(TLS_CERTIFICATE)
    _private_file(data / "server.crt", certificate, account.pw_uid, account.pw_gid)
    _private_file(data / "server.key", require_secret(TLS_PRIVATE_KEY), account.pw_uid, account.pw_gid)
    with (data / "postgresql.conf").open("a") as config:
        config.write(
            "\nlisten_addresses='0.0.0.0'\nssl=on\npassword_encryption='scram-sha-256'\n"
            "max_connections=32\nshared_buffers='64MB'\nlog_statement='none'\n"
        )
    (data / "pg_hba.conf").write_text(
        "local all postgres trust\n"
        "hostssl atlas_recovery_r1 atlas_gate_command 0.0.0.0/0 scram-sha-256\n"
        "hostssl atlas_recovery_r1 atlas_gate_reader 0.0.0.0/0 scram-sha-256\n"
        "host all all 0.0.0.0/0 reject\n"
        "host all all ::/0 reject\n"
    )
    return PostgresFiles(data, socket, certificate)


def wait_ready(server: PostgresServer) -> None:
    def ready() -> bool:
        if server.process.poll() is not None:
            raise RuntimeError("scratch PostgreSQL exited before readiness")
        try:
            with server.admin.connect() as connection:
                return connection.exec_driver_sql("SELECT 1").scalar_one() == 1
        except DBAPIError:
            return False

    ExponentialBackoff().wait_until_or_raise(
        ready, timeout=Duration.from_seconds(60), error_message="scratch PostgreSQL did not become ready"
    )
    with server.admin.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        connection.exec_driver_sql("CREATE DATABASE atlas_recovery_r1")


@contextmanager
def postgres_server(root: Path, manifest: GateManifest, port: int, *, startup_log: Path) -> Iterator[PostgresServer]:
    port = postgres_port(port)
    with (root / "postgres.log").open("wb") as output:
        try:
            files = initialize_cluster(root, output)
        finally:
            output.flush()
            preserve_startup_log(root, startup_log)
        process = subprocess.Popen(
            [
                "gosu",
                "postgres",
                str(POSTGRES_BIN / "postgres"),
                "-D",
                str(files.data),
                "-k",
                str(files.socket),
                "-p",
                str(port),
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        admin = _local_engine(files.socket, port, "postgres")
        engine = _local_engine(files.socket, port, manifest.database_name)
        try:
            server = PostgresServer(files, port, process, admin, engine)
            try:
                wait_ready(server)
            finally:
                # Capture only startup, before credential-bearing role SQL can run.
                output.flush()
                preserve_startup_log(root, startup_log)
            yield server
        finally:
            admin.dispose()
            engine.dispose()
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def postgres_port(allocated: int) -> int:
    """Resolve Iris's K8s port-zero contract for a server that requires a real port."""
    if allocated == 0:
        return find_free_port()
    if not 1 <= allocated <= 65535:
        raise ValueError("the allocated PostgreSQL port is outside the valid range")
    return allocated


def preserve_startup_log(root: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "postgres.log", destination)
    destination.chmod(0o600)


def seed_database(engine: Engine, manifest: GateManifest) -> None:
    workspace = read_versioned(
        manifest.workspace.uri, maximum_bytes=25 * 1024**2, expected_version=manifest.workspace.object_version
    )
    lockfile_text = Path("uv.lock").read_text()
    runtime = read_build_evidence(manifest)
    if sha256(lockfile_text.encode()).hexdigest() != runtime.context.uv_lock_sha256:
        raise ValueError("runtime and submitted workspace lock bytes differ")
    with engine.begin() as connection:
        seed_gate(connection, manifest, workspace=workspace, lockfile_text=lockfile_text)
        seed_runtime_evidence(connection, manifest, runtime)


def export_database(server: PostgresServer, manifest: GateManifest) -> None:
    remaining = (manifest.deadline - datetime.now(UTC)).total_seconds() - 10
    if remaining <= 0:
        raise TimeoutError("scratch export has no remaining deadline budget")
    dump_database(
        server.database,
        manifest,
        Path(os.environ["IRIS_OUTPUT_DIR"]),
        command=(
            str(POSTGRES_BIN / "pg_dump"),
            "--host",
            str(server.files.socket),
            "--port",
            str(server.port),
            "--username",
            "postgres",
            manifest.database_name,
        ),
        environment={"LANG": "C"},
        timeout=min(40, remaining),
    )


def run_postgres(manifest: GateManifest) -> None:
    """Serve only the registered private scratch endpoint until cancellation or deadline."""
    info, context = get_job_info(), iris_ctx()
    postgres_job = next(job for job in jobs() if job.kind == JobKind.POSTGRES)
    if info is None or str(info.job_id) != postgres_job.name or info.worker_region != REGION or context.client is None:
        raise ValueError("scratch PostgreSQL requires the registered in-region root and native task identity")
    with absolute_deadline(manifest.deadline), TemporaryDirectory(prefix="atlas-recovery-pg-") as temporary:
        with postgres_server(
            Path(temporary),
            manifest,
            context.get_port("postgres"),
            startup_log=Path(os.environ["IRIS_OUTPUT_DIR"]) / "postgres-startup.log",
        ) as server:
            initialized = False
            try:
                bootstrap_roles(
                    server.database,
                    manifest,
                    command_password=require_secret(COMMAND_PASSWORD),
                    reader_password=require_secret(READER_PASSWORD),
                )
                initialized = True
                seed_database(server.database, manifest)
                acquire_permit(server.database, manifest, postgres_job.name)
                with context.registry.registered(
                    "postgres",
                    f"{info.advertise_host}:{server.port}",
                    metadata={
                        "manifest_id": str(manifest.id),
                        "tls_sha256": sha256(server.files.certificate.encode()).hexdigest(),
                    },
                ):
                    try:
                        server.process.wait(timeout=max(1, (manifest.deadline - datetime.now(UTC)).total_seconds() - 60))
                    except subprocess.TimeoutExpired:
                        pass  # The final minute is reserved for a consistent dump.
                if server.process.returncode not in (None, 0):
                    raise RuntimeError("scratch PostgreSQL stopped unexpectedly")
            finally:
                if initialized and server.process.poll() is None:
                    export_database(server, manifest)
