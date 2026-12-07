# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from uuid import uuid4

import pytest
from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.reconciliation import OpenDispatch, RootOutcome, TerminalDispatch
from finestore.atlas.types import ErrorClass
from finestore.testing.atlas_execution import (
    LocalPayloadVerifier,
    ScratchIntake,
    completion_request,
    execution_request,
    output_request,
)
from finestore.testing.atlas_scheduler import FileScheduler
from sqlalchemy import text

pytestmark = pytest.mark.docker


def child(engine, root, mode, input_path):
    environment = dict(os.environ, ATLAS_SCRATCH_DATABASE_URL=engine.url.render_as_string(hide_password=False))
    return subprocess.run(
        [sys.executable, "-m", "finestore.testing.atlas_process", mode, str(input_path), str(root)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.fixture
def process_request(atlas_engine, atlas_case, tmp_path):
    with atlas_engine.begin() as connection:
        request = execution_request(connection, atlas_case)
    path = tmp_path / "request.json"
    path.write_text(request.model_dump_json())
    return request, path


@pytest.mark.parametrize("crash", ["start-and-die", "accept-and-die"])
def test_fresh_process_recovers_committed_intent_or_ambiguous_acceptance_without_duplicate_job(
    atlas_engine, process_request, tmp_path, crash
):
    request, path = process_request
    result = child(atlas_engine, tmp_path, "start-and-die" if crash == "start-and-die" else "start", path)
    assert result.returncode == (73 if crash == "start-and-die" else 0), result.stderr
    intent_path = tmp_path / "intent"
    intent_path.write_text(str(request.dispatch.intent_id))
    if crash == "accept-and-die":
        result = child(atlas_engine, tmp_path, crash, intent_path)
        assert result.returncode == 73, result.stderr
    recovered = child(atlas_engine, tmp_path, "submit", intent_path)
    assert recovered.returncode == 0, recovered.stderr
    replayed = child(atlas_engine, tmp_path, "submit", intent_path)
    assert replayed.returncode == 0, replayed.stderr
    assert len(list((tmp_path / "scheduler").glob("*.json"))) == 1
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 1
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.dispatch_observation " "WHERE outcome='reconciled'"
            ).scalar_one()
            == 1
        )


def test_next_command_records_final_retry_exhaustion_and_keeps_unknown_cost_reserved(
    atlas_engine, atlas_case, process_request, tmp_path
):
    request, path = process_request
    assert child(atlas_engine, tmp_path, "start", path).returncode == 0
    intent_path = tmp_path / "intent"
    intent_path.write_text(str(request.dispatch.intent_id))
    assert child(atlas_engine, tmp_path, "submit", intent_path).returncode == 0
    dispatch = OpenDispatch(
        id=request.dispatch.intent_id,
        execution_id=request.execution_id,
        run_id=request.stage.run_id,
        work_item_id=request.work_item_id,
        fencing_token=1,
        target_cluster=request.dispatch.target_cluster,
        owner="service:execution",
        scheduler_job_name=request.dispatch.scheduler_job_name,
    )
    FileScheduler(tmp_path / "scheduler").terminal(
        dispatch,
        TerminalDispatch(
            scheduler_job=dispatch.scheduler_job_name,
            outcome=RootOutcome.EXHAUSTED,
            error_class=ErrorClass.INFRA,
            reason_code="external_test_root_final_retry_died",
            failure_attempts=2,
            preemption_attempts=0,
            cost_microunits=None,
        ),
    )
    # A new public write command in a fresh process must reconcile the dead root first.
    with atlas_engine.begin() as connection:
        next_request = execution_request(connection, atlas_case)
    next_path = tmp_path / "next.json"
    next_path.write_text(next_request.model_dump_json())
    result = child(atlas_engine, tmp_path, "start", next_path)
    assert result.returncode == 0, result.stderr
    with atlas_engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT state,owner,lease_expires_at FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            {"work": str(request.work_item_id)},
        ).one()
        assert (row.state, row.owner, row.lease_expires_at) == ("budget_exhausted", None, None)
        assert (
            connection.exec_driver_sql("SELECT cost_microunits FROM atlas_ledger.dispatch_terminal_result").scalar_one()
            is None
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
        assert (
            connection.execute(
                text("SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation " "WHERE intent_id=:intent"),
                {"intent": str(request.dispatch.intent_id)},
            ).scalar_one()
            == 20
        )


def test_crash_after_candidate_and_completion_commits_replays_without_losing_or_duplicating_output(
    atlas_engine, process_request, tmp_path
):
    request, path = process_request
    assert child(atlas_engine, tmp_path, "start-and-die", path).returncode == 73
    service = ExecutionService(
        atlas_engine,
        ProviderReconciliation(atlas_engine, FileScheduler(tmp_path / "scheduler"), "service:execution"),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        "service:execution",
    )
    started = service.start_work(request)
    output = output_request(request, started.lease, tmp_path)
    output_path = tmp_path / "output.json"
    output_path.write_text(output.model_dump_json())
    result = child(atlas_engine, tmp_path, "register-and-die", output_path)
    assert result.returncode == 73, result.stderr
    registered = service.register_output(output)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 0
    finish = completion_request(request, started.lease, registered.registration_id)
    finish_path = tmp_path / "finish.json"
    finish_path.write_text(finish.model_dump_json())
    result = child(atlas_engine, tmp_path, "finish-and-die", finish_path)
    assert result.returncode == 73, result.stderr
    result = child(atlas_engine, tmp_path, "finish", finish_path)
    assert result.returncode == 0, result.stderr
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.command_receipt").scalar_one() == 3


def test_duplicate_completion_processes_commit_one_result(atlas_engine, process_request, tmp_path):
    request, path = process_request
    assert child(atlas_engine, tmp_path, "start", path).returncode == 0
    service = ExecutionService(
        atlas_engine,
        ProviderReconciliation(atlas_engine, FileScheduler(tmp_path / "scheduler"), "service:execution"),
        LocalPayloadVerifier(tmp_path),
        ScratchIntake(atlas_engine),
        "service:execution",
    )
    started = service.start_work(request)
    registered = service.register_output(output_request(request, started.lease, tmp_path))
    finish = completion_request(request, started.lease, registered.registration_id)
    finish_path = tmp_path / "finish.json"
    finish_path.write_text(finish.model_dump_json())
    environment = dict(os.environ, ATLAS_SCRATCH_DATABASE_URL=atlas_engine.url.render_as_string(hide_password=False))
    processes = [
        subprocess.Popen(
            [sys.executable, "-m", "finestore.testing.atlas_process", "finish", str(finish_path), str(tmp_path)],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    try:
        for process in processes:
            _, error = process.communicate(timeout=20)
            assert process.returncode == 0, error
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.finish_stage_result").scalar_one() == 1


def test_concurrent_ingest_processes_reserve_one_canonical_source_and_one_dispatch(
    atlas_engine, process_request, tmp_path
):
    request, first_path = process_request
    candidate = request.candidate.model_copy(update={"id": uuid4()})
    second = request.model_copy(
        update={
            "candidate": candidate,
            "source_id": candidate.id,
            "execution_id": uuid4(),
            "work_item_id": uuid4(),
            "context": request.context.model_copy(update={"request_id": uuid4()}),
        }
    )
    second_path = tmp_path / "second.json"
    second_path.write_text(second.model_dump_json())
    environment = dict(os.environ, ATLAS_SCRATCH_DATABASE_URL=atlas_engine.url.render_as_string(hide_password=False))
    processes = [
        subprocess.Popen(
            [sys.executable, "-m", "finestore.testing.atlas_process", "start", str(path), str(tmp_path)],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for path in (first_path, second_path)
    ]
    try:
        for process in processes:
            process.communicate(timeout=20)
        assert sorted(process.returncode for process in processes) == [0, 1]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.source WHERE canonical_id=:id"),
                {"id": request.candidate.canonical_id},
            ).scalar_one()
            == 1
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 1


def test_marker_without_provider_acceptance_never_authorizes_another_submission(atlas_engine, process_request, tmp_path):
    request, path = process_request
    assert child(atlas_engine, tmp_path, "start", path).returncode == 0
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_attempt (intent_id,work_item_id,fencing_token,owner) "
                "SELECT id,work_item_id,fencing_token,owner FROM atlas_ledger.dispatch_intent WHERE id=:intent"
            ),
            {"intent": str(request.dispatch.intent_id)},
        )
    intent_path = tmp_path / "intent"
    intent_path.write_text(str(request.dispatch.intent_id))
    result = child(atlas_engine, tmp_path, "submit", intent_path)
    assert result.returncode == 0, result.stderr
    assert not list((tmp_path / "scheduler").glob("*.json"))
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_terminal_result").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 1
