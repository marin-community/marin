# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual PostgreSQL runtime with Iris's K8s port contract."""

import json
import subprocess
from pathlib import Path

import pytest
from iris.cluster.runtime.env import build_common_iris_env
from iris.rpc import job_pb2
from rigging.timing import Duration

LOCAL_IMAGE = "atlas-recovery-r3-validation:frozen"
SCRIPT = r"""
import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from sqlalchemy.exc import DBAPIError
from experiments.post_training.task_curation.atlas_recovery.credentials import (
    COMMAND_ROLE, database_engine, generate_credentials,
)
from experiments.post_training.task_curation.atlas_recovery.control import check_manifest
from experiments.post_training.task_curation.atlas_recovery.manifest import GateManifest
from experiments.post_training.task_curation.atlas_recovery.postgres import bootstrap_roles, postgres_server

mode, allocated = sys.argv[1], int(sys.argv[2])
manifest = GateManifest.model_validate_json(Path('/fixture/manifest.json').read_bytes())
credentials = generate_credentials(now=datetime.now(UTC), deadline=manifest.deadline)
os.environ.update(credentials.postgres_secrets())
log = Path('/evidence/postgres-startup.log')
with socket.socket() as listener, TemporaryDirectory(prefix='atlas-runtime-test-') as temporary:
    root = Path(temporary)
    if mode == 'collision':
        listener.bind(('0.0.0.0', 0))
        listener.listen()
        allocated = listener.getsockname()[1]
    if mode == 'init_failure':
        (root / 'data').mkdir()
        (root / 'data' / 'not-an-empty-database').write_text('fixture')
    try:
        with postgres_server(root, manifest, allocated, startup_log=log) as server:
            if mode in ('collision', 'init_failure'):
                raise AssertionError('expected real startup failure did not occur')
            with server.database.connect() as connection:
                configured = int(connection.exec_driver_sql("SHOW port").scalar_one())
            assert configured == server.port and configured > 0
            if allocated:
                assert server.port == allocated
            if mode == 'control_connection':
                bootstrap_roles(server.database, manifest,
                    command_password=credentials.command_password, reader_password=credentials.reader_password)
                engine = database_engine(manifest, host='127.0.0.1', port=server.port,
                    role=COMMAND_ROLE, password=credentials.command_password, certificate=credentials.certificate)
                try:
                    with engine.connect() as connection:
                        check_manifest(connection, manifest)
                        assert connection.exec_driver_sql('SELECT current_user').scalar_one() == COMMAND_ROLE
                        assert connection.exec_driver_sql('SELECT inet_server_port()').scalar_one() == server.port
                        assert connection.exec_driver_sql(
                            'SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()').scalar_one() is True
                finally:
                    engine.dispose()
                wrong = database_engine(manifest, host='127.0.0.1', port=server.port,
                    role=COMMAND_ROLE, password='wrong-local-fixture', certificate=credentials.certificate)
                try:
                    with wrong.connect():
                        raise AssertionError('control authentication accepted the wrong password')
                except DBAPIError as error:
                    assert error.orig.args[0]['C'] == '28P01'
                finally:
                    wrong.dispose()
            with (root / 'postgres.log').open('a') as stream:
                stream.write('AFTER_READY_NOT_IN_DIAGNOSTIC\n')
            result = {'mode': mode, 'ready': True, 'allocated': allocated, 'actual': configured}
    except subprocess.CalledProcessError:
        if mode != 'init_failure':
            raise
        result = {'mode': mode, 'ready': False}
    except RuntimeError as error:
        if mode != 'collision' or str(error) != 'scratch PostgreSQL exited before readiness':
            raise
        result = {'mode': mode, 'ready': False}
    content = log.read_text()
    assert content and 'AFTER_READY_NOT_IN_DIAGNOSTIC' not in content
    if any(value in content for value in credentials.postgres_secrets().values()):
        raise AssertionError('credential value leaked into startup diagnostic')
    if mode == 'collision':
        assert 'could not bind' in content
    if mode == 'init_failure':
        assert 'initdb: error:' in content
    result['diagnostic_bytes'] = len(content)
print(json.dumps(result))
"""


@pytest.mark.docker
@pytest.mark.manual
@pytest.mark.parametrize("mode", ["k8s_unassigned", "assigned", "control_connection", "collision", "init_failure"])
def test_postgres_runtime_resolves_ports_and_preserves_only_startup_logs(gate_manifest, tmp_path, mode):
    native = build_common_iris_env(
        task_id="/fixture/postgres/0",
        attempt_id=0,
        attempt_uid="fixture",
        num_tasks=1,
        bundle_id="fixture",
        controller_address=None,
        task_token=None,
        environment=job_pb2.EnvironmentConfig(),
        constraints=[],
        ports=["postgres"],
        resources=None,
        termination_grace=Duration.from_seconds(30),
    )
    port = int(native["IRIS_PORT_POSTGRES"]) if mode in ("k8s_unassigned", "control_connection") else 55432
    (tmp_path / "manifest.json").write_text(gate_manifest.model_dump_json())
    (tmp_path / "startup.py").write_text(SCRIPT)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    repository = Path(__file__).resolve().parents[4]
    command = "exec(compile(open('/fixture/startup.py').read(), '/fixture/startup.py', 'exec'))"
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "--network",
            "none",
            "--cpus",
            "2",
            "--memory",
            "4g",
            "--entrypoint",
            "/opt/atlas/.venv/bin/python",
            "-v",
            f"{repository}:/app:ro",
            "-v",
            f"{tmp_path}:/fixture:ro",
            "-v",
            f"{evidence}:/evidence",
            "--workdir",
            "/app",
            LOCAL_IMAGE,
            "-c",
            command,
            mode,
            str(port),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    (tmp_path / "stdout.txt").write_text(result.stdout)
    (tmp_path / "stderr.txt").write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["ready"] == (mode in ("k8s_unassigned", "assigned", "control_connection"))
    assert observed["diagnostic_bytes"] == (evidence / "postgres-startup.log").stat().st_size
