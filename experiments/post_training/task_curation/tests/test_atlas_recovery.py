# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from threading import Barrier

import pytest
from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.execution_store import ExecutionConflict
from finestore.atlas.submission import submit_once
from finestore.testing.atlas_execution import LocalPayloadVerifier
from finestore.testing.atlas_scheduler import FileScheduler
from iris.client.client import IrisContext
from iris.client.context_state import reset_context, set_context
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from rigging.filesystem.conditional_object import VersionedBytes
from sqlalchemy import create_engine
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.atlas_payloads import AtlasPayloadVerifier
from experiments.post_training.task_curation.atlas_recovery.bootstrap import bootstrap_request
from experiments.post_training.task_curation.atlas_recovery.control import (
    acquire_permit,
    check_manifest,
    install_controls,
    record_cpu_observation,
    record_terminal,
)
from experiments.post_training.task_curation.atlas_recovery.credentials import (
    COMMAND_ROLE,
    READER_ROLE,
    generate_credentials,
)
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    Case,
    JobKind,
    jobs,
)
from experiments.post_training.task_curation.atlas_recovery.postgres import bootstrap_roles
from experiments.post_training.task_curation.atlas_recovery.snapshot import dump_database
from experiments.post_training.task_curation.atlas_recovery.stage import completion_request, register_stage
from experiments.post_training.task_curation.atlas_recovery.subjects import (
    ACTOR,
    GateIntake,
    identity,
    seed_gate,
    start_request,
)


@pytest.mark.docker
def test_a_fresh_service_reconstructs_the_same_synthetic_request_and_original_receipt(
    recovery_engine,
    gate_manifest,
    tmp_path,
):
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, gate_manifest)
        seed_gate(
            connection,
            gate_manifest,
            workspace=VersionedBytes(b"code fixture", "fixture"),
            lockfile_text="synthetic test lock; no provider launch is performed",
        )
    request = start_request(
        gate_manifest,
        Case.INTENT_COMMITTED,
        manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest",
    )

    def fresh_service():
        return ExecutionService(
            engine,
            ProviderReconciliation(engine, FileScheduler(tmp_path / "provider-substitute"), ACTOR),
            LocalPayloadVerifier(tmp_path),
            GateIntake(engine, gate_manifest),
            ACTOR,
        )

    started = fresh_service().start_work(request)
    replayed = fresh_service().start_work(
        start_request(
            gate_manifest,
            Case.INTENT_COMMITTED,
            manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest",
        )
    )
    assert replayed == started
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.source_version").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 0


@pytest.mark.docker
def test_bootstrap_separates_command_reader_and_schema_owner_without_secret_error_context(
    recovery_empty_engine,
    gate_manifest,
):
    admin = recovery_empty_engine
    credentials = generate_credentials(now=gate_manifest.started_at, deadline=gate_manifest.deadline)
    bootstrap_roles(
        admin,
        gate_manifest,
        command_password=credentials.command_password,
        reader_password=credentials.reader_password,
    )
    command = create_engine(
        admin.url.set(username=COMMAND_ROLE, password=credentials.command_password),
        hide_parameters=True,
    )
    reader = create_engine(
        admin.url.set(username=READER_ROLE, password=credentials.reader_password),
        hide_parameters=True,
    )
    try:
        with reader.connect() as connection:
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.run").scalar_one() == 1
        acquire_permit(command, gate_manifest, jobs()[0].name)
        with pytest.raises(DBAPIError), reader.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO atlas_recovery.permit (job_name) SELECT name FROM atlas_recovery.job"
            )
        with pytest.raises(DBAPIError), command.begin() as connection:
            connection.exec_driver_sql("CREATE TABLE public.not_owned (id INTEGER)")
        with pytest.raises(DBAPIError), command.begin() as connection:
            connection.exec_driver_sql("SET ROLE atlas_gate_owner")
        with pytest.raises(RuntimeError) as refused:
            bootstrap_roles(
                admin,
                gate_manifest,
                command_password=credentials.command_password,
                reader_password=credentials.reader_password,
            )
        assert credentials.command_password not in str(refused.value)
        assert credentials.reader_password not in str(refused.value)
        assert refused.value.__suppress_context__
    finally:
        command.dispose()
        reader.dispose()


@pytest.mark.docker
def test_unknown_attempt_keeps_concurrency_and_cpu_reservations_until_terminal(recovery_engine, gate_manifest):
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, gate_manifest)
    infrastructure = tuple(job for job in jobs() if job.kind in (JobKind.POSTGRES, JobKind.CONTROL))
    workers = tuple(job for job in jobs() if job.kind == JobKind.WORKLOAD)
    for job in (*infrastructure, *workers[:2]):
        acquire_permit(engine, gate_manifest, job.name)
    with pytest.raises(DBAPIError) as refused:
        acquire_permit(engine, gate_manifest, workers[2].name)
    assert refused.value.orig.args[0]["C"] == "23514"
    with engine.connect() as connection:
        reserved = connection.exec_driver_sql(
            "SELECT sum(cpu_millicores*maximum_runtime_seconds) FROM atlas_recovery.job"
        ).scalar_one()
        assert reserved == 12_600_000  # 3.5 allocated CPU-hours, including all retries.
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.permit").scalar_one() == 4
    record_terminal(engine, workers[0].name, "FAILED")
    acquire_permit(engine, gate_manifest, workers[2].name)
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.permit").scalar_one() == 5
        assert (
            connection.exec_driver_sql(
                "SELECT sum(cpu_millicores*maximum_runtime_seconds) FROM atlas_recovery.job"
            ).scalar_one()
            == reserved
        )
    with pytest.raises(DBAPIError), engine.begin() as connection:
        connection.exec_driver_sql("DELETE FROM atlas_recovery.job")


@pytest.mark.docker
def test_concurrent_connections_cannot_claim_the_last_worker_slot_twice(recovery_engine, gate_manifest):
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, gate_manifest)
    workers = tuple(job for job in jobs() if job.kind == JobKind.WORKLOAD)
    for job in (*jobs()[:2], workers[0]):
        acquire_permit(engine, gate_manifest, job.name)
    ready = Barrier(2)

    def acquire(job):
        ready.wait(timeout=5)
        try:
            acquire_permit(engine, gate_manifest, job.name)
        except DBAPIError as error:
            assert error.orig.args[0]["C"] == "23514"
            return "refused"
        return "granted"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(acquire, workers[1:3]))
    assert sorted(outcomes) == ["granted", "refused"]
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.permit").scalar_one() == 4


@pytest.mark.docker
def test_a_fresh_caller_cannot_extend_an_expired_gate_or_invent_finished_usage(recovery_engine, gate_manifest):
    engine = recovery_engine
    expired = gate_manifest.model_copy(
        update={
            "started_at": gate_manifest.started_at - timedelta(hours=1),
            "deadline": gate_manifest.deadline - timedelta(hours=1),
        }
    )
    with engine.begin() as connection:
        install_controls(connection, expired)
    with pytest.raises(ValueError, match="expired"):
        acquire_permit(engine, expired, jobs()[0].name)
    with engine.connect() as connection:
        with pytest.raises(ValueError, match=r"differs|expired"):
            check_manifest(connection, gate_manifest)
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.permit").scalar_one() == 0
    record_cpu_observation(
        engine,
        job_name=jobs()[0].name,
        task_name=jobs()[0].name + "/0",
        attempt_uid="observed-attempt",
        cpu_millicores=2000,
        started_at=expired.started_at,
        finished_at=None,
        observed_at=expired.started_at + timedelta(seconds=2),
    )
    with engine.connect() as connection:
        row = connection.exec_driver_sql("SELECT * FROM atlas_recovery.cpu_observation").one()
        assert row.finished_at is None
        assert (row.observed_at - row.started_at).total_seconds() * row.cpu_millicores == 4000


def test_bootstrap_keeps_private_cluster_requests_empty_without_disabling_runtime_identity(gate_manifest):
    request = bootstrap_request(
        gate_manifest,
        jobs()[1],
        manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest",
        workspace_bytes=b"code fixture",
        secrets={"ATLAS_GATE_PASSWORD": "transient fixture"},
        now=gate_manifest.started_at,
    )
    assert request.name == jobs()[1].name
    assert request.egress_policy == job_pb2.EGRESS_POLICY_CLUSTER
    assert request.egress_policy != job_pb2.EGRESS_POLICY_INTERNET
    assert not request.environment.env_vars and not request.constraints
    assert not request.environment.setup_scripts and not request.entrypoint.setup_commands
    assert request.environment.secrets["ATLAS_GATE_PASSWORD"] == "transient fixture"
    token = set_context(IrisContext(job_id=JobName.from_wire(jobs()[1].name)))
    try:
        with pytest.raises(ValueError, match="existing Iris job"):
            bootstrap_request(
                gate_manifest,
                jobs()[0],
                manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest",
                workspace_bytes=b"code fixture",
                secrets={},
                now=gate_manifest.started_at,
            )
    finally:
        reset_context(token)


@pytest.mark.docker
def test_registration_replay_and_competing_completions_preserve_one_original_result(
    recovery_engine,
    gate_manifest,
    tmp_path,
):
    # The provider and object transport are local substitutes; schema, payload
    # validation, receipts, locks and competing command transactions are real.
    manifest = gate_manifest.model_copy(update={"payload_root": str(tmp_path / "payloads")})
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, manifest)
        seed_gate(
            connection,
            manifest,
            workspace=VersionedBytes(b"code fixture", "fixture"),
            lockfile_text="synthetic offline test lock",
        )
    scheduler = FileScheduler(tmp_path / "scheduler")

    def fresh():
        return ExecutionService(
            engine,
            ProviderReconciliation(engine, scheduler, ACTOR),
            AtlasPayloadVerifier(engine, manifest.payload_root, manifest.region),
            GateIntake(engine, manifest),
            ACTOR,
        )

    case = Case.DUPLICATE_COMPLETION
    manifest_uri = "s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest"
    request = start_request(manifest, case, manifest_uri=manifest_uri)
    fresh().start_work(request)
    assert submit_once(engine, scheduler, scheduler, request.dispatch.intent_id, actor=ACTOR)
    first = register_stage(fresh(), manifest, case, manifest_uri=manifest_uri)
    replay = register_stage(fresh(), manifest, case, manifest_uri=manifest_uri)
    assert first == replay
    finish = completion_request(fresh(), manifest, case, replay)
    competing = finish.model_copy(
        update={
            "context": finish.context.model_copy(update={"request_id": identity(manifest, f"competing/{case.value}")}),
            "completion_intent_id": identity(manifest, f"competing-completion/{case.value}"),
        }
    )
    barrier = Barrier(2)

    def complete(command):
        barrier.wait(timeout=5)
        try:
            return fresh().finish_stage(command)
        except ExecutionConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as callers:
        results = list(callers.map(complete, (finish, competing)))
    assert sum(result is not None for result in results) == 1
    winner = finish if results[0] is not None else competing
    assert fresh().finish_stage(winner) == next(result for result in results if result is not None)
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.receipt_evidence").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 1


@pytest.mark.docker
def test_scratch_dump_restores_the_same_snapshot_even_if_a_later_fact_commits(
    recovery_engine,
    gate_manifest,
    tmp_path,
):
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, gate_manifest)
    # Find only this disposable fixture's container, never a maintained server.
    container = subprocess.check_output(
        ["docker", "ps", "--filter", f"publish={engine.url.port}", "--format", "{{.ID}}"],
        text=True,
    ).splitlines()
    assert len(container) == 1
    wrapper = tmp_path / "concurrent_dump.py"
    wrapper.write_text(
        "import os, sys\nfrom sqlalchemy import create_engine\n"
        "engine=create_engine(os.environ['SCRATCH_TEST_URL'])\n"
        "with engine.begin() as connection:\n"
        ' connection.exec_driver_sql("INSERT INTO atlas_recovery.assertion '
        "(run_id,assertion_key,outcome,reason_code) SELECT id,'later','unpassed','later_commit' "
        'FROM atlas_recovery.run")\n'
        "engine.dispose()\nos.execvp('docker', ['docker', *sys.argv[1:]])\n"
    )
    environment = {
        **os.environ,
        "PGPASSWORD": engine.url.password,
        "SCRATCH_TEST_URL": engine.url.render_as_string(hide_password=False),
    }
    receipt = dump_database(
        engine,
        gate_manifest,
        tmp_path / "exports",
        command=(
            sys.executable,
            str(wrapper),
            "exec",
            "-e",
            "PGPASSWORD",
            container[0],
            "pg_dump",
            "--username",
            "postgres",
            gate_manifest.database_name,
        ),
        environment=environment,
        timeout=20,
    )
    assert next(row.rows for row in receipt.tables if row.table_name == "assertion") == 0
    assert receipt.dump_sha256 == sha256((tmp_path / "exports" / receipt.dump_name).read_bytes()).hexdigest()
    admin = create_engine(engine.url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    restored = create_engine(engine.url.set(database="atlas_recovery_restore_r1"))
    try:
        with admin.connect() as connection:
            connection.exec_driver_sql("CREATE DATABASE atlas_recovery_restore_r1")
        with (tmp_path / "exports" / receipt.dump_name).open("rb") as dump:
            subprocess.run(
                [
                    "docker",
                    "exec",
                    "-i",
                    "-e",
                    "PGPASSWORD",
                    container[0],
                    "pg_restore",
                    "--username",
                    "postgres",
                    "--dbname",
                    "atlas_recovery_restore_r1",
                    "--no-owner",
                    "--no-acl",
                    "--exit-on-error",
                ],
                env=environment,
                stdin=dump,
                capture_output=True,
                check=True,
                timeout=20,
            )
        with restored.connect() as connection:
            for row in receipt.tables:
                quote = connection.dialect.identifier_preparer.quote
                assert (
                    connection.exec_driver_sql(
                        f"SELECT count(*) FROM {quote(row.schema_name)}.{quote(row.table_name)}"
                    ).scalar_one()
                    == row.rows
                )
        with engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.assertion").scalar_one() == 1
    finally:
        restored.dispose()
        with admin.connect() as connection:
            connection.exec_driver_sql("DROP DATABASE IF EXISTS atlas_recovery_restore_r1 WITH (FORCE)")
        admin.dispose()
