# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from datetime import timedelta
from hashlib import sha256
from uuid import uuid4

import pytest
from rigging.filesystem.conditional_object import VersionedBytes
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.atlas_recovery.control import install_controls
from experiments.post_training.task_curation.atlas_recovery.dispatch import CAPACITY_EXIT, FAULT_EXIT, DispatchMode
from experiments.post_training.task_curation.atlas_recovery.manifest import BUILD_ROOT, Case, intent_id
from experiments.post_training.task_curation.atlas_recovery.metering import AllocatedAttempt, JobMetering, MeteringState
from experiments.post_training.task_curation.atlas_recovery.runtime_contract import RuntimePublished
from experiments.post_training.task_curation.atlas_recovery.runtime_evidence import (
    seed_runtime_evidence,
    verify_build_evidence,
)
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import RuntimeContext
from experiments.post_training.task_curation.atlas_recovery.subjects import seed_gate

pytestmark = pytest.mark.docker


@pytest.mark.parametrize("failure", ["missing_attempts", "undercharged"])
def test_historical_build_charge_cannot_omit_or_understate_native_attempts(recovery_engine, gate_manifest, failure):
    with recovery_engine.begin() as connection:
        install_controls(connection, gate_manifest)
    with pytest.raises(DBAPIError) as caught:
        with recovery_engine.begin() as connection:
            columns = (
                connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns WHERE table_schema='atlas_recovery' "
                        "AND table_name='run' AND is_generated='NEVER' ORDER BY ordinal_position"
                    )
                )
                .scalars()
                .all()
            )
            values = []
            for column in columns:
                if column == "id":
                    values.append("CAST(:new_id AS uuid)")
                elif failure == "undercharged" and column in (
                    "preparation_cpu_milliseconds",
                    "completed_build_cpu_milliseconds",
                ):
                    values.append(column + "-1")
                else:
                    values.append(column)
            parameters = {"new_id": str(uuid4()), "old_id": str(gate_manifest.id)}
            connection.execute(
                text(
                    "INSERT INTO atlas_recovery.run ("
                    + ",".join(columns)
                    + ") SELECT "
                    + ",".join(values)
                    + " FROM atlas_recovery.run WHERE id=CAST(:old_id AS uuid)"
                ),
                parameters,
            )
            if failure == "undercharged":
                connection.execute(
                    text(
                        "INSERT INTO atlas_recovery.prior_build_attempt "
                        "(run_id,kind,job_name,task_name,attempt_uid,cpu_millicores,started_at,finished_at,observed_at) "
                        "SELECT CAST(:new_id AS uuid),kind,job_name,task_name,attempt_uid,cpu_millicores,"
                        "started_at,finished_at,observed_at FROM atlas_recovery.prior_build_attempt "
                        "WHERE run_id=CAST(:old_id AS uuid)"
                    ),
                    parameters,
                )
    assert caught.value.orig.args[0]["C"] == "23514"


@pytest.mark.parametrize(
    "case,first",
    [
        (Case.INTENT_COMMITTED, DispatchMode.START_AND_DIE),
        (Case.ACCEPTED_UNRECORDED, DispatchMode.ACCEPT_AND_DIE),
    ],
)
def test_killed_caller_recovers_without_a_second_external_submission(
    recovery_engine, gate_manifest, tmp_path, case, first
):
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, gate_manifest)
        seed_gate(
            connection,
            gate_manifest,
            workspace=VersionedBytes(b"code fixture", "fixture"),
            lockfile_text="explicit offline fixture lock",
        )
    path = tmp_path / "manifest.json"
    path.write_text(gate_manifest.model_dump_json())
    base = [
        sys.executable,
        "-m",
        "experiments.post_training.task_curation.tests.atlas_recovery_caller",
        "--manifest",
        str(path),
        "--scheduler",
        str(tmp_path / "provider-substitute"),
        "--case",
        case.value,
    ]
    environment = {**os.environ, "SCRATCH_TEST_URL": engine.url.render_as_string(hide_password=False)}
    result = subprocess.run([*base, "--mode", first.value], env=environment, capture_output=True, timeout=20)
    assert result.returncode == FAULT_EXIT, result.stderr.decode()
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == (
            0 if first == DispatchMode.START_AND_DIE else 1
        )
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.dispatch_observation "
                "WHERE outcome IN ('accepted','reconciled','terminal')"
            ).scalar_one()
            == 0
        )
    for _ in range(2):
        replay = subprocess.run(
            [*base, "--mode", DispatchMode.SUBMIT.value], env=environment, capture_output=True, timeout=20
        )
        assert replay.returncode == 0, replay.stderr.decode()
    assert len(list((tmp_path / "provider-substitute").glob("*.json"))) == 1
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 1
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.dispatch_observation " "WHERE outcome='reconciled'"
            ).scalar_one()
            == 1
        )


def test_fresh_budget_caller_refuses_before_marker_and_retains_the_unknown_reservation(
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
            lockfile_text="explicit offline fixture lock",
        )
    path = tmp_path / "manifest.json"
    path.write_text(gate_manifest.model_dump_json())
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.post_training.task_curation.tests.atlas_recovery_caller",
            "--manifest",
            str(path),
            "--scheduler",
            str(tmp_path / "provider-substitute"),
            "--case",
            Case.BUDGET_REFUSAL.value,
            "--mode",
            DispatchMode.BUDGET_REFUSAL.value,
        ],
        env={**os.environ, "SCRATCH_TEST_URL": engine.url.render_as_string(hide_password=False)},
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == CAPACITY_EXIT, result.stderr.decode()
    assert not (tmp_path / "provider-substitute" / f"{intent_id(Case.BUDGET_REFUSAL)}.json").exists()
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
        assert connection.execute(text("SELECT sum(cost_microunits) FROM atlas_ledger.run_usage")).scalar_one() == 110


@pytest.mark.parametrize("overrun_job", [None, "taskforge-image-build-fixture", "taskforge-image-push-fixture"])
def test_runtime_provenance_enforces_child_cpu_reservations_and_preserves_unknown_root_usage(
    recovery_engine,
    gate_manifest,
    overrun_job,
):
    # Synthetic provider observations exercise storage semantics only. They are
    # never reported as an actual image build or real Iris gate evidence.
    consumer = gate_manifest.code.model_copy(update={"revision": "e" * 40})
    gate_manifest = gate_manifest.model_copy(
        update={
            "code": consumer,
            "runtime_equivalence": gate_manifest.runtime_equivalence.model_copy(
                update={
                    "consumer_context": gate_manifest.runtime_equivalence.consumer_context.model_copy(
                        update={"code_revision": consumer.revision}
                    )
                }
            ),
        }
    )
    build_root = BUILD_ROOT
    start = gate_manifest.current_runtime.root.attempts[0].started_at

    def metering(name, cpu, finished):
        elapsed = 1081 if overrun_job is not None and name == build_root + "/" + overrun_job else 1
        return JobMetering(
            job_name=name,
            state=MeteringState.COMPLETE if finished else MeteringState.PARTIAL,
            attempts=(
                AllocatedAttempt(
                    job_name=name,
                    task_name=name + "/0",
                    attempt_uid="fixture-" + str(cpu),
                    cpu_millicores=cpu,
                    started_at=start,
                    finished_at=start + timedelta(seconds=elapsed) if finished else None,
                    observed_at=start + timedelta(seconds=elapsed + 0.5 if finished else 0.5),
                ),
            ),
        )

    receipt = RuntimePublished(
        contract_version=4,
        code=gate_manifest.image_producer,
        context=RuntimeContext(
            code_revision=gate_manifest.image_producer.revision,
            uv_lock_sha256="a" * 64,
            build_digest="taskforge-image-build-fixture",
            archive_sha256="b" * 64,
            archive_bytes=100,
            file_count=1,
        ),
        image=gate_manifest.runtime_image,
        build_job_id=build_root + "/taskforge-image-build-fixture",
        push_job_id=build_root + "/taskforge-image-push-fixture",
        seconds_to_built=1,
        seconds_total=2,
        build_metering=metering(build_root + "/taskforge-image-build-fixture", 2000, True),
        push_metering=metering(build_root + "/taskforge-image-push-fixture", 2000, True),
        root_metering=metering(build_root, 1000, False),
        prior_build=gate_manifest.prior_build,
        completed_build=gate_manifest.completed_build,
        history=gate_manifest.history,
    )
    data = receipt.model_dump_json().encode()
    manifest = gate_manifest.model_copy(
        update={"runtime_build": gate_manifest.runtime_build.model_copy(update={"sha256": sha256(data).hexdigest()})}
    )
    if overrun_job is not None:
        with pytest.raises(ValueError):
            verify_build_evidence(manifest, VersionedBytes(data, "fixture"))
        return
    verified = verify_build_evidence(manifest, VersionedBytes(data, "fixture"))
    with recovery_engine.begin() as connection:
        install_controls(connection, manifest)
        seed_runtime_evidence(connection, manifest, verified)
    with recovery_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT kind,allocated_cpu_milliseconds FROM atlas_recovery.runtime_metering " "ORDER BY kind"
        ).all() == [("build", 2000), ("push", 2000), ("root", None)]
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.runtime_attempt").scalar_one() == 3
        assert connection.exec_driver_sql(
            "SELECT code_revision,consumer_code_revision FROM atlas_recovery.runtime_build"
        ).one() == ("a" * 40, "e" * 40)
        assert connection.exec_driver_sql(
            "SELECT prior_build_metering_state,prior_build_cpu_milliseconds_bound,"
            "preparation_cpu_milliseconds FROM atlas_recovery.run"
        ).one() == ("unavailable", 60_000, 95_000)
        assert connection.exec_driver_sql(
            "SELECT kind,allocated_cpu_milliseconds FROM atlas_recovery.prior_build_attempt ORDER BY kind"
        ).all() == [("build", 2000), ("root", 1000)]
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.run_usage").scalar_one() == 0
        assert (
            connection.exec_driver_sql("SELECT runtime_build_sha256 FROM atlas_recovery.run").scalar_one()
            == sha256(data).hexdigest()
        )
