# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from finestore.atlas.execution_budget import CapacityExceeded
from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.reconciliation import OpenDispatch, RootOutcome, TerminalDispatch
from finestore.atlas.submission import submit_once
from finestore.atlas.types import ErrorClass
from finestore.testing.atlas_execution import LocalPayloadVerifier
from finestore.testing.atlas_scheduler import FileScheduler
from rigging.filesystem.conditional_object import VersionedBytes
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.atlas_recovery.control import acquire_permit, install_controls
from experiments.post_training.task_curation.atlas_recovery.dispatch import DispatchMode, FaultSubmitter
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, JobKind, jobs
from experiments.post_training.task_curation.atlas_recovery.subjects import (
    ACTOR,
    GateIntake,
    identity,
    seed_gate,
    start_request,
)
from experiments.post_training.task_curation.atlas_recovery.verification import (
    CheckOutcome,
    verify_case,
    verify_fresh_attachment,
)

pytestmark = pytest.mark.docker


def test_pre_marker_budget_refusal_consumes_no_recovery_quota(recovery_engine, gate_manifest, tmp_path):
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, gate_manifest)
        seed_gate(
            connection,
            gate_manifest,
            workspace=VersionedBytes(b"code fixture", "fixture"),
            lockfile_text="explicit offline fixture lock",
        )
    scheduler = FileScheduler(tmp_path / "provider-substitute")
    execution = ExecutionService(
        engine,
        ProviderReconciliation(engine, scheduler, ACTOR),
        LocalPayloadVerifier(tmp_path),
        GateIntake(engine, gate_manifest),
        ACTOR,
    )
    request = start_request(
        gate_manifest, Case.INTENT_COMMITTED, manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest"
    )
    execution.start_work(request)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.run_usage "
                "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                "VALUES (:id,:run,'synthetic-pre-marker-budget-test',0,0,0,110)"
            ),
            {"id": str(identity(gate_manifest, "late-budget")), "run": str(request.stage.run_id)},
        )
    guarded = FaultSubmitter(scheduler, DispatchMode.SUBMIT)
    with pytest.raises(CapacityExceeded):
        submit_once(engine, scheduler, guarded, request.dispatch.intent_id, actor=ACTOR)
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.permit").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 1
    assert not list((tmp_path / "provider-substitute").glob("*.json"))


def test_concurrent_dispatches_commit_marker_and_permit_only_for_the_last_available_slot(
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
    scheduler = FileScheduler(tmp_path / "provider-substitute")
    execution = ExecutionService(
        engine,
        ProviderReconciliation(engine, scheduler, ACTOR),
        LocalPayloadVerifier(tmp_path),
        GateIntake(engine, gate_manifest),
        ACTOR,
    )
    requests = [
        start_request(gate_manifest, case, manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest")
        for case in (Case.INTENT_COMMITTED, Case.REGISTRATION_REPLAY)
    ]
    for request in requests:
        execution.start_work(request)
    for job in jobs():
        if job.kind in (JobKind.POSTGRES, JobKind.CONTROL) or job.case == Case.DUPLICATE_COMPLETION:
            acquire_permit(engine, gate_manifest, job.name)
    barrier = Barrier(2)

    def submit(request):
        barrier.wait(timeout=5)
        try:
            return submit_once(
                engine,
                scheduler,
                FaultSubmitter(scheduler, DispatchMode.SUBMIT),
                request.dispatch.intent_id,
                actor=ACTOR,
            )
        except DBAPIError as error:
            assert error.orig.args[0]["C"] == "23514"
            return False

    with ThreadPoolExecutor(max_workers=2) as callers:
        assert sorted(callers.map(submit, requests)) == [False, True]
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.permit").scalar_one() == 4
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 2
    assert len(list((tmp_path / "provider-substitute").glob("*.json"))) == 1


@pytest.mark.parametrize("failures,expected", [(1, CheckOutcome.FAILED), (2, CheckOutcome.PASSED)])
def test_application_failure_witness_requires_both_configured_attempts(
    recovery_engine,
    gate_manifest,
    tmp_path,
    failures,
    expected,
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
    scheduler = FileScheduler(tmp_path / "provider-substitute")
    execution = ExecutionService(
        engine,
        ProviderReconciliation(engine, scheduler, ACTOR),
        LocalPayloadVerifier(tmp_path),
        GateIntake(engine, gate_manifest),
        ACTOR,
    )
    request = start_request(
        gate_manifest, Case.APPLICATION_FAILURE, manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest"
    )
    execution.start_work(request)
    submit_once(
        engine, scheduler, FaultSubmitter(scheduler, DispatchMode.SUBMIT), request.dispatch.intent_id, actor=ACTOR
    )
    with engine.connect() as connection:
        row = (
            connection.execute(
                text(
                    "SELECT i.id,i.execution_id,i.run_id,i.work_item_id,i.fencing_token,"
                    "i.target_cluster,d.scheduler_job_name FROM atlas_ledger.dispatch_intent i "
                    "JOIN atlas_ledger.dispatch_descriptor d ON d.intent_id=i.id WHERE i.id=:id"
                ),
                {"id": str(request.dispatch.intent_id)},
            )
            .mappings()
            .one()
        )
    dispatch = OpenDispatch.model_validate(dict(row))
    scheduler.terminal(
        dispatch,
        TerminalDispatch(
            scheduler_job=dispatch.scheduler_job_name,
            outcome=RootOutcome.FAILED,
            error_class=ErrorClass.INTEGRATION,
            reason_code="synthetic_failed_application",
            failure_attempts=failures,
            preemption_attempts=0,
            cost_microunits=None,
        ),
    )
    execution.reconcile()
    checks = verify_case(engine, gate_manifest, Case.APPLICATION_FAILURE)
    witness = next(check for check in checks if check.key.endswith("failed_unknown_cost_released"))
    assert witness.outcome == expected


def test_fresh_attachment_witness_needs_reconciled_identity_before_worker_completion(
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
    scheduler = FileScheduler(tmp_path / "provider-substitute")
    execution = ExecutionService(
        engine,
        ProviderReconciliation(engine, scheduler, ACTOR),
        LocalPayloadVerifier(tmp_path),
        GateIntake(engine, gate_manifest),
        ACTOR,
    )
    request = start_request(
        gate_manifest, Case.ACCEPTED_UNRECORDED, manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest"
    )
    execution.start_work(request)
    assert verify_fresh_attachment(engine, gate_manifest).outcome == CheckOutcome.FAILED
    submit_once(
        engine, scheduler, FaultSubmitter(scheduler, DispatchMode.SUBMIT), request.dispatch.intent_id, actor=ACTOR
    )
    assert verify_fresh_attachment(engine, gate_manifest).outcome == CheckOutcome.PASSED
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 0
