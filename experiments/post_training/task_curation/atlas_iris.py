# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only Iris reconciliation binding; dispatch remains separately gated."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from finestore.atlas.dispatch_store import load_dispatch_contract
from finestore.atlas.reconciliation import (
    OpenDispatch,
    RootOutcome,
    RunningDispatch,
    TerminalDispatch,
    UnresolvedDispatch,
)
from finestore.atlas.types import ErrorClass
from iris.client import IrisClient
from iris.cluster.types import JobName
from iris.resources.state import TERMINAL_JOB_STATES, JobState
from sqlalchemy import Engine


@dataclass(frozen=True)
class IrisDispatchScheduler:
    engine: Engine
    clients: Callable[[str], AbstractContextManager[IrisClient]]

    def lookup(self, dispatch: OpenDispatch) -> UnresolvedDispatch | RunningDispatch | TerminalDispatch:
        with self.engine.connect() as connection:
            plan = load_dispatch_contract(connection, dispatch.id)
        try:
            with self.clients(dispatch.target_cluster) as client:
                status = client.job_status(JobName.from_wire(dispatch.scheduler_job_name))
        except ConnectError as error:
            if error.code in (Code.NOT_FOUND, Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED):
                # No lookup error proves a pre-start rejection or final zero cost.
                return UnresolvedDispatch(reason=f"iris_lookup_{error.code.name.lower()}")
            raise
        job_name = str(status.job_id)
        if job_name != plan.scheduler_job_name:
            raise ValueError("Iris readback differs from the immutable dispatch identity")
        if status.state not in TERMINAL_JOB_STATES:
            return RunningDispatch(scheduler_job=job_name)
        if status.state == JobState.SUCCEEDED:
            outcome, error_class = RootOutcome.SUCCEEDED, None
        elif status.state == JobState.KILLED:
            outcome, error_class = RootOutcome.CANCELLED, None
        elif (
            status.failure_count > plan.retries.failure_retries
            or status.preemption_count > plan.retries.preemption_retries
        ):
            outcome, error_class = RootOutcome.EXHAUSTED, ErrorClass.INFRA
        else:
            outcome = RootOutcome.FAILED
            error_class = (
                ErrorClass.INFRA
                if status.state in (JobState.WORKER_FAILED, JobState.UNSCHEDULABLE)
                else ErrorClass.INTEGRATION
            )
        return TerminalDispatch(
            scheduler_job=job_name,
            outcome=outcome,
            error_class=error_class,
            reason_code=f"iris_{status.state.name.lower()}",
            failure_attempts=status.failure_count,
            preemption_attempts=status.preemption_count,
            cost_microunits=None,
        )
