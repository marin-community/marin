# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from typing import cast
from uuid import UUID

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from finestore.atlas.reconciliation import reconcile_open_dispatches
from finestore.testing.atlas_dispatch import seed_dispatched_run
from iris.client import IrisClient
from iris.cluster.client import ClusterClient
from iris.rpc import job_pb2
from sqlalchemy import text

from experiments.post_training.task_curation.atlas_iris import IrisDispatchScheduler

pytestmark = pytest.mark.docker


class StatusTransport:
    """External ControllerService boundary; real IrisClient decodes these responses."""

    def __init__(self, job_name, state, error=None, failure_count=2):
        self.job_name, self.state, self.error = job_name, state, error
        self.failure_count = failure_count
        self.queries = []

    def get_job_status(self, job_id):
        self.queries.append(str(job_id))
        if self.error is not None:
            raise self.error
        return job_pb2.JobStatus(
            job_id=self.job_name, state=self.state, failure_count=self.failure_count, preemption_count=0
        )

    @contextmanager
    def client(self, cluster):
        yield IrisClient(cast(ClusterClient, self))


@pytest.mark.parametrize(
    "state,error_class",
    [
        (job_pb2.JOB_STATE_FAILED, "integration"),
        (job_pb2.JOB_STATE_WORKER_FAILED, "infra"),
        (job_pb2.JOB_STATE_UNSCHEDULABLE, "infra"),
    ],
)
@pytest.mark.parametrize("failures", [1, 2])
@pytest.mark.parametrize("retry_limit", [0, 1])
def test_iris_failure_preserves_cause_without_inventing_exhaustion_or_final_cost(
    adapter_case, state, error_class, failures, retry_limit
):
    engine, case = adapter_case
    values = seed_dispatched_run(engine, case, maximum_cost_microunits=20, failure_retries=retry_limit)
    transport = StatusTransport(values["scheduler_job"], state, failure_count=failures)
    scheduler = IrisDispatchScheduler(engine, transport.client)
    result = reconcile_open_dispatches(engine, scheduler, actor="service:reconciler")
    assert result.terminal_intent_ids == (UUID(values["intent"]),)
    assert transport.queries == [values["scheduler_job"]]
    with engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT state,owner FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work"
            ),
            {"work": case.work},
        ).one()
        assert tuple(row) == ("failed", None)
        result = connection.exec_driver_sql(
            "SELECT outcome,error_class FROM atlas_ledger.dispatch_terminal_result"
        ).one()
        assert tuple(result) == ("failed", error_class)
        assert (
            connection.exec_driver_sql("SELECT cost_microunits FROM atlas_ledger.dispatch_terminal_result").scalar_one()
            is None
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0


@pytest.mark.parametrize("code", [Code.NOT_FOUND, Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED])
def test_missing_or_unreachable_iris_job_keeps_intent_unresolved_and_reserved(adapter_case, code):
    engine, case = adapter_case
    values = seed_dispatched_run(engine, case, maximum_cost_microunits=20)
    transport = StatusTransport(
        values["scheduler_job"], job_pb2.JOB_STATE_PENDING, ConnectError(code, "controlled external lookup failure")
    )
    result = reconcile_open_dispatches(
        engine, IrisDispatchScheduler(engine, transport.client), actor="service:reconciler"
    )
    assert result.unresolved_intent_ids == (UUID(values["intent"]),)
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_terminal_result").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.known_zero_usage").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_reservation").scalar_one() == 1


def test_wrong_job_readback_records_no_terminal_receipt_or_lease_release(adapter_case):
    engine, case = adapter_case
    seed_dispatched_run(engine, case, maximum_cost_microunits=20)
    transport = StatusTransport("/other/namespace", job_pb2.JOB_STATE_FAILED)
    with pytest.raises(ValueError, match="immutable dispatch identity"):
        reconcile_open_dispatches(engine, IrisDispatchScheduler(engine, transport.client), actor="service:reconciler")
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 0
        assert (
            connection.execute(
                text(
                    "SELECT owner FROM atlas_ledger.aggregate_head "
                    "WHERE aggregate_type='work_item' AND aggregate_id=:work"
                ),
                {"work": case.work},
            ).scalar_one()
            == "service:new"
        )
