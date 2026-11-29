# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded foreground real-Iris recovery controller; no serving authority is changed."""

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.client import IrisClient
from iris.cluster.types import JobName
from iris.resources.state import TERMINAL_JOB_STATES, JobState
from rigging.telemetry.serialization import json_bytes
from sqlalchemy import Engine, text

from experiments.post_training.task_curation.atlas_recovery.bindings import iris_client, scratch_engine, service
from experiments.post_training.task_curation.atlas_recovery.control import (
    acquire_permit,
    record_cpu_observation,
    record_terminal,
)
from experiments.post_training.task_curation.atlas_recovery.credentials import COMMAND_ROLE, READER_ROLE
from experiments.post_training.task_curation.atlas_recovery.deadline import absolute_deadline
from experiments.post_training.task_curation.atlas_recovery.dispatch import CAPACITY_EXIT, FAULT_EXIT, DispatchMode
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, GateManifest, JobKind, intent_id, jobs
from experiments.post_training.task_curation.atlas_recovery.metering import read_metering
from experiments.post_training.task_curation.atlas_recovery.verification import (
    CheckOutcome,
    GateCheck,
    count_check,
    record_checks,
    required_check_keys,
    verify_case,
    verify_fresh_attachment,
    verify_refused_job,
)

MODULE = "experiments.post_training.task_curation.atlas_recovery"


def _remaining(manifest: GateManifest) -> float:
    return max(0.001, (manifest.deadline - datetime.now(UTC)).total_seconds() - 180)


def _caller(manifest: GateManifest, uri: str, digest: str, case: Case, mode: DispatchMode, expected: int) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            MODULE,
            "dispatch",
            "--manifest",
            uri,
            "--sha256",
            digest,
            "--case",
            case.value,
            "--mode",
            mode.value,
        ],
        timeout=_remaining(manifest),
    )
    if result.returncode != expected:
        raise RuntimeError(
            f"dispatch fault caller {case.value}/{mode.value} exited {result.returncode}, expected {expected}"
        )


def _count(engine: Engine, sql: str, case: Case) -> int:
    with engine.connect() as connection:
        return connection.execute(text(sql), {"intent": str(intent_id(case))}).scalar_one()


def _observe(engine: Engine, client: IrisClient, case: Case) -> None:
    job = next(job for job in jobs() if job.case == case)
    status = client.job_status(JobName.from_wire(job.name))
    if str(status.job_id) != job.name or status.state not in TERMINAL_JOB_STATES:
        raise ValueError("only an exact terminal native job releases a concurrency permit")
    record_terminal(engine, job.name, status.state.name)
    metering = read_metering(client, job_name=job.name, cpu_millicores=job.cpu_millicores)
    for attempt in metering.attempts:
        record_cpu_observation(engine, **attempt.model_dump())


def sample_infrastructure_metering(engine: Engine, client: IrisClient) -> None:
    """Persist live root attempt lifetimes; unfinished allocations stay unknown."""
    for job in jobs():
        if job.kind not in (JobKind.POSTGRES, JobKind.CONTROL):
            continue
        metering = read_metering(client, job_name=job.name, cpu_millicores=job.cpu_millicores)
        for attempt in metering.attempts:
            record_cpu_observation(engine, **attempt.model_dump())


def _run_case(
    writer: Engine,
    reader: Engine,
    client: IrisClient,
    manifest: GateManifest,
    uri: str,
    digest: str,
    case: Case,
) -> None:
    with reader.connect() as connection:
        observed_phases = set(connection.exec_driver_sql("SELECT assertion_key FROM atlas_recovery.assertion").scalars())
    if case == Case.INTENT_COMMITTED and "intent-committed/before_marker" not in observed_phases:
        _caller(manifest, uri, digest, case, DispatchMode.START_AND_DIE, FAULT_EXIT)
        observed = _count(reader, "SELECT count(*) FROM atlas_ledger.dispatch_attempt WHERE intent_id=:intent", case)
        record_checks(writer, manifest, (count_check("intent-committed/before_marker", observed, 0, case),))
    if case == Case.ACCEPTED_UNRECORDED:
        markers = _count(reader, "SELECT count(*) FROM atlas_ledger.dispatch_attempt WHERE intent_id=:intent", case)
        if markers == 0:
            _caller(manifest, uri, digest, case, DispatchMode.ACCEPT_AND_DIE, FAULT_EXIT)
            observed = _count(
                reader,
                "SELECT count(*) FROM atlas_ledger.dispatch_observation WHERE intent_id=:intent "
                "AND outcome IN ('accepted','reconciled','terminal')",
                case,
            )
            record_checks(
                writer, manifest, (count_check("accepted-unrecorded/before_reconciliation", observed, 0, case),)
            )
    if case == Case.BUDGET_REFUSAL:
        _caller(manifest, uri, digest, case, DispatchMode.BUDGET_REFUSAL, CAPACITY_EXIT)
        record_checks(writer, manifest, (*verify_case(reader, manifest, case), verify_refused_job(client)))
        return
    _caller(manifest, uri, digest, case, DispatchMode.SUBMIT, 0)
    job = next(job for job in jobs() if job.case == case)
    if case == Case.ACCEPTED_UNRECORDED:
        record_checks(writer, manifest, (verify_fresh_attachment(reader, manifest),))
        # The accepted worker waits before issuing any execution command, so the
        # first fresh caller can prove recovery rather than winning a race.
        with writer.begin() as connection:
            connection.execute(
                text("INSERT INTO atlas_recovery.workload_release (job_name) VALUES (:name) " "ON CONFLICT DO NOTHING"),
                {"name": job.name},
            )
    status = client.job(JobName.from_wire(job.name)).wait(timeout=_remaining(manifest), raise_on_failure=False)
    expected = JobState.FAILED if case == Case.APPLICATION_FAILURE else JobState.SUCCEEDED
    if status.state != expected:
        raise RuntimeError(f"real provider case {case.value} ended in unexpected state {status.state.name}")
    service(writer, manifest).reconcile()
    _observe(writer, client, case)
    record_checks(writer, manifest, verify_case(reader, manifest, case))


def _cleanup_workloads(writer: Engine, client: IrisClient, manifest: GateManifest) -> None:
    with writer.connect() as connection:
        names = (
            connection.exec_driver_sql(
                "SELECT j.name FROM atlas_recovery.job j JOIN atlas_recovery.permit p ON p.job_name=j.name "
                "LEFT JOIN atlas_recovery.terminal t ON t.job_name=j.name WHERE j.kind='workload' AND t.job_name IS NULL"
            )
            .scalars()
            .all()
        )
    for name in names:
        try:
            status = client.job_status(JobName.from_wire(name))
        except ConnectError as error:
            if error.code != Code.NOT_FOUND:
                raise
            record_checks(
                writer,
                manifest,
                (
                    GateCheck(
                        key=f"cleanup-unresolved/{name}",
                        outcome=CheckOutcome.UNPASSED,
                        reason_code="provider_absence_is_not_a_zero_cost_receipt",
                        observed_count=None,
                        expected_count=None,
                        intent_id=None,
                    ),
                ),
            )
            continue
        if str(status.job_id) != name:
            raise ValueError("cleanup identity mismatch")
        if status.state not in TERMINAL_JOB_STATES:
            client.cancel_job(JobName.from_wire(name))
            client.job(JobName.from_wire(name)).wait(
                timeout=min(60, max(0.001, (manifest.deadline - datetime.now(UTC)).total_seconds() - 75)),
                raise_on_failure=False,
            )
        _observe(writer, client, next(job.case for job in jobs() if job.name == name))


def _report(reader: Engine, manifest: GateManifest) -> None:
    with reader.connect() as connection:
        checks = [
            dict(row)
            for row in connection.exec_driver_sql(
                "SELECT assertion_key,outcome,reason_code,observed_count,expected_count,intent_id::text "
                "FROM atlas_recovery.assertion ORDER BY assertion_key"
            ).mappings()
        ]
        metering = [
            dict(row)
            for row in connection.exec_driver_sql(
                "SELECT DISTINCT ON (job_name,task_name,attempt_uid) job_name,task_name,attempt_uid,cpu_millicores,"
                "started_at::text,finished_at::text,observed_at::text FROM atlas_recovery.cpu_observation "
                "ORDER BY job_name,task_name,attempt_uid,observed_at DESC"
            ).mappings()
        ]
    outcomes = {row["assertion_key"]: row["outcome"] for row in checks}
    scenarios_passed = all(outcomes.get(key) == "passed" for key in required_check_keys())
    gate_keys = ("marker-to-rpc", "whole-control-root-restart")
    unpassed = sorted(
        {row["assertion_key"] for row in checks if row["outcome"] == "unpassed"}
        | {key for key in gate_keys if outcomes.get(key) != "passed"}
    )
    destination = Path(os.environ["IRIS_OUTPUT_DIR"]) / "recovery-gate.json"
    destination.write_bytes(
        json_bytes(
            {
                "manifest_id": str(manifest.id),
                "code": manifest.code.model_dump(),
                "boundary": "real_iris_scratch_postgres",
                "checks": checks,
                "scenario_outcome": "passed" if scenarios_passed else "incomplete_or_failed",
                "overall_passed": (
                    scenarios_passed and not unpassed and not any(row["outcome"] == "failed" for row in checks)
                ),
                "unpassed_gates": unpassed,
                "allocated_cpu_attempts": metering,
                "cpu_unit": "allocated_cpu_milliseconds",
                "provider_prices": None,
            }
        )
    )


def run_control(manifest: GateManifest, *, uri: str, digest: str) -> None:
    """Run only registered fixtures; preserve unknown metering and unpassed gates."""
    writer = scratch_engine(manifest, role=COMMAND_ROLE)
    reader = scratch_engine(manifest, role=READER_ROLE)
    try:
        acquire_permit(writer, manifest, next(job.name for job in jobs() if job.kind == JobKind.CONTROL))
        record_checks(
            writer,
            manifest,
            tuple(
                GateCheck(
                    key=key,
                    outcome=CheckOutcome.UNPASSED,
                    reason_code=reason,
                    observed_count=None,
                    expected_count=None,
                    intent_id=None,
                )
                for key, reason in (
                    ("marker-to-rpc", "iris_durable_submit_idempotency_not_available"),
                    ("whole-control-root-restart", "only_fresh_caller_process_recovery_is_exercised"),
                )
            ),
        )
        with iris_client(manifest.cluster) as client:
            try:
                with absolute_deadline(manifest.deadline - timedelta(seconds=180)):
                    service(writer, manifest).reconcile()
                    for case in Case:
                        _run_case(writer, reader, client, manifest, uri, digest, case)
                    with reader.connect() as connection:
                        checks = tuple(
                            count_check(
                                f"no-production-facts/{table}",
                                connection.exec_driver_sql(f"SELECT count(*) FROM atlas_ledger.{table}").scalar_one(),
                                0,
                            )
                            for table in ("source_version", "source_selection", "release_publication")
                        )
                    record_checks(writer, manifest, checks)
            except Exception as error:
                with writer.begin() as connection:
                    connection.execute(
                        text(
                            "INSERT INTO atlas_recovery.assertion "
                            "(run_id,assertion_key,outcome,reason_code) VALUES (:run,:key,'failed',:reason) "
                            "ON CONFLICT DO NOTHING"
                        ),
                        {
                            "run": str(manifest.id),
                            "key": f"control-error/{type(error).__name__}",
                            "reason": "runtime_exception",
                        },
                    )
                raise
            finally:
                try:
                    with absolute_deadline(manifest.deadline - timedelta(seconds=75)):
                        _cleanup_workloads(writer, client, manifest)
                        sample_infrastructure_metering(writer, client)
                finally:
                    _report(reader, manifest)
    finally:
        reader.dispose()
        writer.dispose()
