# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Durable experiment-only CPU reservations, permits and observed allocation time."""

from datetime import datetime
from hashlib import sha256
from pathlib import Path

from rigging.telemetry.serialization import json_bytes
from sqlalchemy import Connection, Engine, text

from experiments.post_training.task_curation.atlas_recovery.history_store import seed_history
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    CPU_BUDGET_MILLISECONDS,
    MAX_CONCURRENT_WORKLOADS,
    MAX_CPU_MILLICORES,
    MAX_MEMORY_BYTES,
    MAX_WORKLOADS,
    GateManifest,
    jobs,
)


def manifest_sha256(manifest: GateManifest) -> str:
    return sha256(json_bytes(manifest.model_dump(mode="json"))).hexdigest()


def install_controls(connection: Connection, manifest: GateManifest) -> None:
    """Install once after the full Atlas schema, inside the scratch bootstrap transaction."""
    if connection.engine.url.database != manifest.database_name:
        raise ValueError("recovery controls cannot be installed in an unrelated database")
    connection.exec_driver_sql(Path(__file__).with_name("control.sql").read_text())
    connection.exec_driver_sql(Path(__file__).with_name("history.sql").read_text())
    connection.execute(
        text(
            "INSERT INTO atlas_recovery.run "
            "(id,manifest_sha256,code_revision,code_tree_sha256,runtime_image,workspace_uri,workspace_version,"
            "workspace_sha256,workspace_bytes,runtime_build_uri,runtime_build_version,runtime_build_sha256,"
            "payload_root,started_at,deadline,cpu_budget_milliseconds,"
            "max_cpu_millicores,max_memory_bytes,max_workloads,max_concurrent_workloads,preparation_cpu_milliseconds,"
            "completed_build_cpu_milliseconds,runtime_cpu_milliseconds,failed_recovery_cpu_milliseconds,"
            "metered_failure_cpu_milliseconds,fresh_image_cpu_milliseconds,"
            "image_root_job_name,image_build_job_name,image_push_job_name,"
            "prior_build_job_name,prior_build_attempt_uid,prior_build_submitted_at,prior_build_terminal_at,"
            "prior_build_observed_at,prior_build_cpu_millicores,prior_build_terminal_reason,prior_build_metering_state) "
            "VALUES (:id,:digest,:code,:tree,:image,:workspace,:version,:sha,:bytes,"
            ":build_uri,:build_version,:build_sha,"
            ":payload,:start,:deadline,"
            ":cpu_budget,:cpu_max,:memory_max,:workloads_max,:concurrent_max,:preparation,:completed,:runtime_cpu,:failed_cpu,:metered_failure_cpu,:fresh_image_cpu,:image_root,:image_build,:image_push,"
            ":prior_job,:prior_uid,:prior_submitted,:prior_terminal,:prior_observed,:prior_cpu,:prior_reason,:prior_metering)"
        ),
        {
            "id": str(manifest.id),
            "digest": manifest_sha256(manifest),
            "code": manifest.code.revision,
            "tree": manifest.code.tree_sha256,
            "image": manifest.runtime_image,
            "workspace": manifest.workspace.uri,
            "version": manifest.workspace.object_version,
            "sha": manifest.workspace.sha256,
            "bytes": manifest.workspace.bytes,
            "build_uri": manifest.runtime_build.uri,
            "build_version": manifest.runtime_build.object_version,
            "build_sha": manifest.runtime_build.sha256,
            "payload": manifest.payload_root,
            "start": manifest.started_at,
            "deadline": manifest.deadline,
            "cpu_budget": CPU_BUDGET_MILLISECONDS,
            "cpu_max": MAX_CPU_MILLICORES,
            "memory_max": MAX_MEMORY_BYTES,
            "workloads_max": MAX_WORKLOADS,
            "concurrent_max": MAX_CONCURRENT_WORKLOADS,
            "preparation": (
                manifest.prior_build.cpu_milliseconds_bound
                + manifest.completed_build.allocated_cpu_milliseconds
                + manifest.history.cpu_milliseconds
                + manifest.current_runtime.allocated_cpu_milliseconds
            ),
            "completed": manifest.completed_build.allocated_cpu_milliseconds,
            "runtime_cpu": sum(m.allocated_cpu_milliseconds for m in manifest.history.runtime),
            "failed_cpu": sum(w.cpu_milliseconds_bound for w in manifest.history.failed_roots),
            "metered_failure_cpu": manifest.history.metered_failure_cpu_milliseconds,
            "fresh_image_cpu": manifest.current_runtime.allocated_cpu_milliseconds,
            "image_root": manifest.current_runtime.root.job_name,
            "image_build": manifest.current_runtime.build.job_name,
            "image_push": manifest.current_runtime.push.job_name,
            "prior_job": manifest.prior_build.job_name,
            "prior_uid": manifest.prior_build.attempt_uid,
            "prior_submitted": manifest.prior_build.submitted_at,
            "prior_terminal": manifest.prior_build.terminal_at,
            "prior_observed": manifest.prior_build.observed_at,
            "prior_cpu": manifest.prior_build.cpu_millicores,
            "prior_reason": manifest.prior_build.terminal_reason,
            "prior_metering": manifest.prior_build.metering_state,
        },
    )
    for kind, metering in (("root", manifest.completed_build.root), ("build", manifest.completed_build.build)):
        for attempt in metering.attempts:
            connection.execute(
                text(
                    "INSERT INTO atlas_recovery.prior_build_attempt "
                    "(run_id,kind,job_name,task_name,attempt_uid,cpu_millicores,started_at,finished_at,observed_at) "
                    "VALUES (:run,:kind,:job,:task,:uid,:cpu,:start,:finish,:observed)"
                ),
                {
                    "run": str(manifest.id),
                    "kind": kind,
                    "job": attempt.job_name,
                    "task": attempt.task_name,
                    "uid": attempt.attempt_uid,
                    "cpu": attempt.cpu_millicores,
                    "start": attempt.started_at,
                    "finish": attempt.finished_at,
                    "observed": attempt.observed_at,
                },
            )
    seed_history(connection, manifest)
    for job in jobs():
        connection.execute(
            text(
                "INSERT INTO atlas_recovery.job "
                "(name,run_id,kind,case_name,cpu_millicores,memory_bytes,disk_bytes,timeout_seconds,"
                "failure_retries,maximum_runtime_seconds) "
                "VALUES (:name,:run,:kind,:case,:cpu,:memory,:disk,:timeout,:retries,:maximum)"
            ),
            {
                "name": job.name,
                "run": str(manifest.id),
                "kind": job.kind.value,
                "case": job.case.value if job.case is not None else None,
                "cpu": job.cpu_millicores,
                "memory": job.memory_bytes,
                "disk": job.disk_bytes,
                "timeout": job.timeout,
                "retries": job.failure_retries,
                "maximum": job.maximum_runtime,
            },
        )


def check_manifest(connection: Connection, manifest: GateManifest) -> None:
    row = connection.execute(
        text("SELECT manifest_sha256,clock_timestamp()<deadline AS live FROM atlas_recovery.run WHERE id=:id"),
        {"id": str(manifest.id)},
    ).one()
    if row.manifest_sha256 != manifest_sha256(manifest) or not row.live:
        raise ValueError("the frozen gate manifest differs or its absolute deadline expired")


def acquire_permit(engine: Engine, manifest: GateManifest, name: str) -> None:
    """Reserve concurrency before a remote attempt; uncertain attempts keep their permit."""
    with engine.begin() as connection:
        connection.execute(text("SELECT id FROM atlas_recovery.run WHERE id=:id FOR UPDATE"), {"id": str(manifest.id)})
        check_manifest(connection, manifest)
        known = connection.execute(
            text("SELECT 1 FROM atlas_recovery.permit WHERE job_name=:name"), {"name": name}
        ).first()
        if known is None:
            connection.execute(text("INSERT INTO atlas_recovery.permit (job_name) VALUES (:name)"), {"name": name})


def record_terminal(engine: Engine, name: str, state: str) -> None:
    """Record an independently read terminal provider state; no inferred zero usage."""
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO atlas_recovery.terminal (job_name,state) VALUES (:name,:state) ON CONFLICT DO NOTHING"),
            {"name": name, "state": state},
        )


def record_cpu_observation(
    engine: Engine,
    *,
    job_name: str,
    task_name: str,
    attempt_uid: str,
    cpu_millicores: int,
    started_at: datetime,
    finished_at: datetime | None,
    observed_at: datetime,
) -> None:
    """Record Iris attempt lifetimes for allocated CPU-hours, preserving unfinished usage."""
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_recovery.cpu_observation "
                "(job_name,task_name,attempt_uid,cpu_millicores,started_at,finished_at,observed_at) "
                "VALUES (:job,:task,:attempt,:cpu,:start,:finish,:observed) ON CONFLICT DO NOTHING"
            ),
            {
                "job": job_name,
                "task": task_name,
                "attempt": attempt_uid,
                "cpu": cpu_millicores,
                "start": started_at,
                "finish": finished_at,
                "observed": observed_at,
            },
        )
