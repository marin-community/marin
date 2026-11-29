# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Persist complete native history separately from the unchanged producer receipt."""

from sqlalchemy import Connection, text

from experiments.post_training.task_curation.atlas_recovery.manifest import GateManifest


def seed_history(connection: Connection, manifest: GateManifest) -> None:
    for category, meters in (
        ("runtime", manifest.history.runtime),
        (
            "current_runtime",
            (manifest.current_runtime.root, manifest.current_runtime.build, manifest.current_runtime.push),
        ),
        ("metered_failure", manifest.history.metered_failures),
        ("failed_recovery", tuple(w.metering for w in manifest.history.failed_roots)),
    ):
        for meter in meters:
            for attempt in meter.attempts:
                connection.execute(
                    text(
                        "INSERT INTO atlas_recovery.history_attempt "
                        "(run_id,category,job_name,task_name,attempt_uid,cpu_millicores,"
                        "started_at,finished_at,observed_at) "
                        "VALUES (:run,:category,:job_name,:task_name,:attempt_uid,:cpu_millicores,"
                        ":started_at,:finished_at,:observed_at)"
                    ),
                    {"run": str(manifest.id), "category": category, **attempt.model_dump()},
                )
    for window in manifest.history.failed_roots:
        connection.execute(
            text(
                "INSERT INTO atlas_recovery.failed_root_window "
                "(run_id,job_name,submitted_at,terminal_at,observed_at) VALUES (:run,:job,:start,:end,:observed)"
            ),
            {
                "run": str(manifest.id),
                "job": window.metering.job_name,
                "start": window.submitted_at,
                "end": window.terminal_at,
                "observed": window.observed_at,
            },
        )
