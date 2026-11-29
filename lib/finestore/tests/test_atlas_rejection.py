# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime

import pytest
from finestore.atlas.reconciliation import OpenDispatch, RunningDispatch, reconcile_open_dispatches
from finestore.atlas.rejection import RejectedDispatch
from finestore.atlas.types import ErrorClass
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_another_stage, seed_dispatched_run
from sqlalchemy import Engine
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


class RejectingScheduler:
    def lookup(self, dispatch: OpenDispatch) -> RejectedDispatch:
        return RejectedDispatch(
            scheduler_job=dispatch.scheduler_job_name,
            provider="fixture-controller",
            external_receipt_id=str(dispatch.id),
            observed_at=datetime.now(UTC),
            error_class=ErrorClass.POLICY,
            reason_code="REQUEST_REJECTED_BEFORE_START",
        )


class AcceptedScheduler:
    def lookup(self, dispatch: OpenDispatch) -> RunningDispatch:
        return RunningDispatch(scheduler_job=dispatch.scheduler_job_name)


def test_definitive_prestart_rejection_records_typed_zero_and_settles_once(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    reconcile_open_dispatches(atlas_engine, RejectingScheduler(), actor="service:reconciler")
    again = reconcile_open_dispatches(atlas_engine, RejectingScheduler(), actor="service:reconciler")
    assert again.terminal_intent_ids == ()
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="after-rejection")
    seed_dispatched_run(atlas_engine, other, maximum_cost_microunits=100)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT state,owner FROM atlas_ledger.aggregate_head " "WHERE aggregate_type='work_item' ORDER BY state"
        ).all() == [
            ("claimed", "service:new"),
            ("failed", None),
        ]
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_rejection").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.known_zero_usage").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT cost_microunits FROM atlas_ledger.run_usage").scalar_one() == 0
        assert (
            connection.exec_driver_sql("SELECT actual_cost_microunits FROM atlas_ledger.budget_settlement").scalar_one()
            == 0
        )


def test_rejection_cannot_erase_a_previously_accepted_dispatch(atlas_engine: Engine, atlas_case: AtlasFixture):
    seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=80)
    reconcile_open_dispatches(atlas_engine, AcceptedScheduler(), actor="service:reconciler")
    with pytest.raises(DBAPIError, match="cannot follow acceptance"):
        reconcile_open_dispatches(atlas_engine, RejectingScheduler(), actor="service:reconciler")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.run_usage").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_observation").scalar_one() == 1
