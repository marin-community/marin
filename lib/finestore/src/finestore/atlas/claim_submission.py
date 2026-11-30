# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch claim-gated workers after durable PostgreSQL submission and capacity checks."""

from contextlib import AbstractContextManager
from typing import Protocol
from uuid import UUID, uuid4

from sqlalchemy import Engine, text

from finestore.atlas.dispatch import DispatchPlan, dispatch_plan_sha256
from finestore.atlas.dispatch_claims import DispatchClaim, DispatchState, expire_dispatch_claims, request_dispatch
from finestore.atlas.dispatch_store import load_dispatch_contract
from finestore.atlas.execution_store import ExecutionConflict, check_run_definitions
from finestore.atlas.run_inputs import check_verified_input, revalidate_run_inputs
from finestore.atlas.submission import PreparedDispatch
from finestore.atlas.types import Record


class ClaimedLaunch(Record):
    plan: DispatchPlan
    request_id: UUID
    generation: int
    job_name: str


class ClaimDispatchSubmitter(Protocol):
    def prepare(self, launch: ClaimedLaunch) -> AbstractContextManager[PreparedDispatch]:
        """Freeze a request whose first application step acquires the exact claim.

        The implementation binds the worker's control identity to this request,
        generation and job. It must not start plan.argv before claim success.
        """
        ...


def submit_claimed(engine: Engine, submitter: ClaimDispatchSubmitter, request_id: UUID, *, actor: str) -> bool:
    """Reconcile only the ledger, prepare outside locks, reserve, then send one RPC.

    A lost reply leaves an immutable launch reservation. Another invocation may
    try the same SUBMITTED generation, with another conservative reservation;
    RUNNING and terminal generations are never submitted. There is no scheduler
    status lookup or reliance on the caller surviving the RPC.
    """
    expire_dispatch_claims(engine)
    with engine.begin() as connection:
        connection.execute(text("SELECT atlas_ledger.lock_dispatch_request(:id)"), {"id": str(request_id)})
        held = request_dispatch(connection, request_id, actor=actor)
        if held.state != DispatchState.SUBMITTED:
            return False
        plan = load_dispatch_contract(connection, request_id)
    launch = ClaimedLaunch(plan=plan, request_id=request_id, generation=held.generation, job_name=held.job_name)
    with submitter.prepare(launch) as prepared:
        with engine.begin() as connection:
            connection.execute(text("SELECT atlas_ledger.lock_dispatch_request(:id)"), {"id": str(request_id)})
            current = (
                connection.execute(
                    text(
                        "SELECT c.*,atlas_ledger.dispatch_heartbeat_seconds() AS heartbeat_seconds "
                        "FROM atlas_ledger.dispatch_claim c WHERE request_id=:id FOR UPDATE"
                    ),
                    {"id": str(request_id)},
                )
                .mappings()
                .one()
            )
            current = DispatchClaim.model_validate(dict(current))
            if current.state != DispatchState.SUBMITTED:
                return False
            if (current.generation, current.job_name, current.actor) != (held.generation, held.job_name, actor):
                raise ExecutionConflict("prepared launch belongs to a superseded dispatch generation")
            # The insert serializes on execution and reserves cost/retries before
            # any input-head locks, matching the normal command lock order.
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.dispatch_launch "
                    "(id,request_id,generation,job_name,request_sha256,actor,"
                    "additional_cost_microunits,additional_retries) "
                    "VALUES (:id,:request,:generation,:job,:digest,:actor,0,0)"
                ),
                {
                    "id": str(uuid4()),
                    "request": str(request_id),
                    "generation": launch.generation,
                    "job": launch.job_name,
                    "digest": dispatch_plan_sha256(plan),
                    "actor": actor,
                },
            )
            check_run_definitions(connection, held.run_id)
            check_verified_input(connection, "artifact", plan.workspace_artifact_id)
            revalidate_run_inputs(connection, held.run_id)
        prepared.submit()
    return True
