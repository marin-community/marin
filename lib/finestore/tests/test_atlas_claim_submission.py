# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from finestore.atlas.claim_submission import ClaimedLaunch, submit_claimed
from finestore.atlas.dispatch_claims import (
    claim_dispatch,
    expire_dispatch_claims,
    request_dispatch,
    retry_dispatch_claim,
)
from finestore.testing.atlas_claims import set_dispatch_clock
from finestore.testing.atlas_dispatch import seed_dispatched_run
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker
ACTOR = "service:new"


@dataclass
class ProviderBoundary:
    launches: list[ClaimedLaunch] = field(default_factory=list)
    fail_preparation: bool = False
    lose_reply: bool = False

    @contextmanager
    def prepare(self, launch: ClaimedLaunch):
        if self.fail_preparation:
            raise OSError("workspace temporarily unavailable")
        yield PreparedProviderBoundary(self, launch)


@dataclass(frozen=True)
class PreparedProviderBoundary:
    provider: ProviderBoundary
    launch: ClaimedLaunch

    def submit(self):
        self.provider.launches.append(self.launch)
        if self.provider.lose_reply:
            raise ConnectionError("provider accepted but reply was lost")


def test_ambiguous_launch_retry_retains_allocations_and_one_claim(atlas_engine, atlas_case):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10, failure_retries=0)
    request = UUID(values["intent"])
    provider = ProviderBoundary(lose_reply=True)
    with pytest.raises(ConnectionError):
        submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    provider.lose_reply = False
    assert submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    assert len(provider.launches) == 2
    assert provider.launches[0] == provider.launches[1]
    held = claim_dispatch(
        atlas_engine,
        request,
        generation=1,
        job_name=values["scheduler_job"],
        native_replica=0,
        native_attempt=0,
        native_attempt_uid="000000000000000a",
        incarnation_id=uuid4(),
        actor=ACTOR,
    )
    assert held is not None
    assert (
        claim_dispatch(
            atlas_engine,
            request,
            generation=1,
            job_name=values["scheduler_job"],
            native_replica=0,
            native_attempt=0,
            native_attempt_uid="000000000000000a",
            incarnation_id=uuid4(),
            actor=ACTOR,
        )
        is None
    )
    assert not submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT atlas_ledger.dispatch_cost_exposure(id) FROM atlas_ledger.execution"
            ).scalar_one()
            == 20
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0


def test_local_preparation_failure_creates_no_rpc_reservation(atlas_engine, atlas_case):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10, failure_retries=0)
    provider = ProviderBoundary(fail_preparation=True)
    with pytest.raises(OSError):
        submit_claimed(atlas_engine, provider, UUID(values["intent"]), actor=ACTOR)
    assert provider.launches == []
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_launch").scalar_one() == 0
    provider.fail_preparation = False
    assert submit_claimed(atlas_engine, provider, UUID(values["intent"]), actor=ACTOR)


def test_unknown_duplicate_allocation_cannot_exceed_retry_cap(atlas_engine, atlas_case):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10, failure_retries=0)
    request = UUID(values["intent"])
    provider = ProviderBoundary()
    assert submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    assert submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    with pytest.raises(DBAPIError, match="execution dispatch budget exhausted"):
        submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    assert len(provider.launches) == 2
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_launch").scalar_one() == 2
        assert (
            connection.exec_driver_sql(
                "SELECT atlas_ledger.dispatch_cost_exposure(id) FROM atlas_ledger.execution"
            ).scalar_one()
            == 20
        )


def test_pre_rpc_cap_recheck_observes_late_usage_and_preserves_reservation(atlas_engine, atlas_case):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10, failure_retries=0)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.run_usage "
                "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                "VALUES (:id,:run,'late-observed-usage',0,0,0,101)"
            ),
            {"id": str(uuid4()), "run": atlas_case.run},
        )
    provider = ProviderBoundary()
    with pytest.raises(DBAPIError, match="execution dispatch budget exhausted"):
        submit_claimed(atlas_engine, provider, UUID(values["intent"]), actor=ACTOR)
    assert provider.launches == []
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 10
        )


def test_marker_before_rpc_death_expires_and_new_generation_can_launch(atlas_engine, atlas_case):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10, failure_retries=0)
    request = UUID(values["intent"])
    with atlas_engine.begin() as connection:
        submitted = request_dispatch(connection, request, actor=ACTOR)

    # This boundary dies before sending. The ledger conservatively retains the marker.
    class BeforeRpcDeath:
        @contextmanager
        def prepare(self, launch):
            yield self

        def submit(self):
            raise BrokenPipeError("process died before the RPC")

    with pytest.raises(BrokenPipeError):
        submit_claimed(atlas_engine, BeforeRpcDeath(), request, actor=ACTOR)
    with atlas_engine.begin() as connection:
        set_dispatch_clock(connection, submitted.start_deadline_at + timedelta(seconds=1))
    assert expire_dispatch_claims(atlas_engine) == (request,)
    next_generation = retry_dispatch_claim(atlas_engine, request, actor=ACTOR)
    provider = ProviderBoundary()
    assert submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    assert provider.launches[0].job_name == next_generation.job_name != submitted.job_name
    assert (
        claim_dispatch(
            atlas_engine,
            request,
            generation=1,
            job_name=submitted.job_name,
            native_replica=0,
            native_attempt=0,
            native_attempt_uid="000000000000000a",
            incarnation_id=uuid4(),
            actor=ACTOR,
        )
        is None
    )
    assert (
        claim_dispatch(
            atlas_engine,
            request,
            generation=2,
            job_name=next_generation.job_name,
            native_replica=0,
            native_attempt=0,
            native_attempt_uid="000000000000000a",
            incarnation_id=uuid4(),
            actor=ACTOR,
        )
        is not None
    )


def test_late_usage_does_not_absorb_another_unknown_launch_reservation(atlas_engine, atlas_case):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10, failure_retries=0)
    provider = ProviderBoundary()
    request = UUID(values["intent"])
    assert submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    assert submit_claimed(atlas_engine, provider, request, actor=ACTOR)
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.run_usage "
                "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                "VALUES (:id,:run,'late-base-allocation',0,0,0,15)"
            ),
            {"id": str(uuid4()), "run": atlas_case.run},
        )
    with atlas_engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT atlas_ledger.dispatch_cost_exposure(id) FROM atlas_ledger.execution"
            ).scalar_one()
            == 25
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
