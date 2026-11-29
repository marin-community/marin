# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import io
import tarfile
from datetime import timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.atlas_recovery import control
from experiments.post_training.task_curation.atlas_recovery.context_equivalence import normalized_context
from experiments.post_training.task_curation.atlas_recovery.control import install_controls
from experiments.post_training.task_curation.atlas_recovery.history import RecoveryHistory
from experiments.post_training.task_curation.atlas_recovery.manifest import gate_cpu_milliseconds, jobs


def context_archive(revision, package=b"immutable source", extra_recipe=b""):
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w:gz") as archive:
        for name, data in (
            (
                "Dockerfile",
                b"FROM pinned@sha256:fixture\nLABEL atlas.code_revision=" + revision.encode() + b"\n" + extra_recipe,
            ),
            ("lib/runtime.py", package),
        ):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return result.getvalue()


def test_runtime_reuse_normalizes_only_revision_label():
    producer = normalized_context(context_archive("producer"), "producer")
    consumer = normalized_context(context_archive("consumer"), "consumer")
    assert producer == consumer
    assert normalized_context(context_archive("consumer", package=b"changed"), "consumer") != producer
    assert normalized_context(context_archive("consumer", extra_recipe=b"RUN changed\n"), "consumer") != producer
    with pytest.raises(ValueError, match="declared revision"):
        normalized_context(context_archive("producer"), "consumer")


def test_failed_history_keeps_all_attempts_and_uses_conservative_window(gate_manifest):
    history = gate_manifest.history
    assert len(history.failed_roots[1].metering.attempts) == 2
    observed = sum(w.metering.allocated_cpu_milliseconds for w in history.failed_roots)
    bounds = sum(w.cpu_milliseconds_bound for w in history.failed_roots)
    assert observed < bounds
    assert gate_cpu_milliseconds(gate_manifest.prior_build, gate_manifest.completed_build, history) == (
        gate_manifest.prior_build.cpu_milliseconds_bound
        + gate_manifest.completed_build.allocated_cpu_milliseconds
        + history.cpu_milliseconds
        + sum(j.reserved_cpu_milliseconds for j in jobs())
    )
    missing = history.failed_roots[1].model_copy(
        update={
            "metering": (
                history.failed_roots[1].metering.model_copy(
                    update={"attempts": history.failed_roots[1].metering.attempts[1:]}
                )
            )
        }
    )
    with pytest.raises(ValidationError, match="exact native"):
        RecoveryHistory(
            runtime=history.runtime,
            failed_roots=(history.failed_roots[0], missing),
            metered_failures=history.metered_failures,
        )
    with pytest.raises(ValidationError, match="window"):
        type(history.failed_roots[1])(
            **{
                **history.failed_roots[1].model_dump(),
                "terminal_at": history.failed_roots[1].submitted_at - timedelta(seconds=1),
            }
        )


@pytest.mark.docker
@pytest.mark.parametrize("defect", ["missing_attempt", "undercharge", "missing_window", "missing_metered_failure"])
def test_native_history_is_complete_and_cannot_undercharge(recovery_engine, gate_manifest, monkeypatch, defect):
    seed = control.seed_history

    def broken(connection, manifest):
        if defect in ("missing_attempt", "missing_metered_failure"):
            connection.exec_driver_sql("ALTER TABLE atlas_recovery.history_attempt DISABLE TRIGGER immutable_fact")
        if defect == "missing_window":
            connection.exec_driver_sql("ALTER TABLE atlas_recovery.failed_root_window DISABLE TRIGGER immutable_fact")
        seed(connection, manifest)
        if defect == "missing_attempt":
            connection.exec_driver_sql("DELETE FROM atlas_recovery.history_attempt WHERE category='runtime'")
        elif defect == "missing_metered_failure":
            connection.exec_driver_sql("DELETE FROM atlas_recovery.history_attempt WHERE category='metered_failure'")
        elif defect == "missing_window":
            connection.exec_driver_sql("DELETE FROM atlas_recovery.failed_root_window")

    monkeypatch.setattr(control, "seed_history", broken)
    if defect == "undercharge":
        windows = list(gate_manifest.history.failed_roots)
        windows[0] = windows[0].model_copy(update={"submitted_at": windows[0].terminal_at})
        gate_manifest = gate_manifest.model_copy(
            update={"history": gate_manifest.history.model_copy(update={"failed_roots": tuple(windows)})}
        )
    with pytest.raises(DBAPIError) as caught:
        with recovery_engine.begin() as connection:
            install_controls(connection, gate_manifest)
    assert caught.value.orig.args[0]["C"] == "23514"


@pytest.mark.docker
def test_metered_failure_attempts_cannot_exceed_the_charged_history(recovery_engine, gate_manifest, monkeypatch):
    seed = control.seed_history
    actual = gate_manifest
    first = gate_manifest.history.metered_failures[0]
    attempt = first.attempts[0].model_copy(update={"finished_at": first.attempts[0].started_at})
    reduced = first.model_copy(update={"attempts": (attempt,)})
    history = gate_manifest.history.model_copy(
        update={"metered_failures": (reduced, gate_manifest.history.metered_failures[1])}
    )
    undercharged = gate_manifest.model_copy(update={"history": history})

    def observed_attempts(connection, manifest):
        seed(connection, actual)

    monkeypatch.setattr(control, "seed_history", observed_attempts)
    with pytest.raises(DBAPIError) as caught:
        with recovery_engine.begin() as connection:
            install_controls(connection, undercharged)
    assert caught.value.orig.args[0]["C"] == "23514"
