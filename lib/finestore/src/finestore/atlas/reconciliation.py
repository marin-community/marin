# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pull terminal root observations into the ledger without holding locks over I/O."""

from enum import StrEnum
from typing import Protocol
from uuid import UUID, uuid4

from pydantic import Field
from sqlalchemy import Engine, text

from finestore.atlas.rejection import RejectedDispatch, record_rejection_usage
from finestore.atlas.types import ErrorClass, Record


class RootOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    EXHAUSTED = "exhausted"
    CANCELLED = "cancelled"


class OpenDispatch(Record):
    id: UUID
    execution_id: UUID
    run_id: UUID
    work_item_id: UUID
    fencing_token: int
    target_cluster: str
    owner: str
    scheduler_job_name: str


class UnresolvedDispatch(Record):
    reason: str = Field(pattern=r".*\S.*")


class RunningDispatch(Record):
    scheduler_job: str = Field(pattern=r".*\S.*")


class TerminalDispatch(Record):
    scheduler_job: str = Field(pattern=r".*\S.*")
    outcome: RootOutcome
    error_class: ErrorClass | None
    reason_code: str = Field(pattern=r".*\S.*")
    failure_attempts: int = Field(ge=0)
    preemption_attempts: int = Field(ge=0)
    cost_microunits: int | None = Field(ge=0)


class DispatchScheduler(Protocol):
    def lookup(
        self, dispatch: OpenDispatch
    ) -> UnresolvedDispatch | RunningDispatch | TerminalDispatch | RejectedDispatch:
        """Read by deterministic correlation identity; never submit during lookup."""
        ...


class ReconciliationResult(Record):
    terminal_intent_ids: tuple[UUID, ...]
    unresolved_intent_ids: tuple[UUID, ...]


TERMINAL_WORK_STATES = frozenset({"completed", "failed", "budget_exhausted", "cancelled"})
WORK_EVENT_BY_OUTCOME = {
    RootOutcome.SUCCEEDED: "completed",
    RootOutcome.FAILED: "failed",
    RootOutcome.EXHAUSTED: "budget_exhausted",
    RootOutcome.CANCELLED: "cancelled",
}


def reconcile_open_dispatches(engine: Engine, scheduler: DispatchScheduler, *, actor: str) -> ReconciliationResult:
    """Reconcile all open intents before an execution command or root startup.

    Scheduler reads happen before write transactions. Each observation and its
    work transition commit together. Rechecking under the work/intent locks makes
    concurrent or interrupted reconciliation safe. An ambiguous lookup stays
    unresolved and grants no permission to submit another job.
    """
    with engine.connect() as connection:
        intents = tuple(
            OpenDispatch.model_validate(dict(row))
            for row in connection.execute(
                text(
                    "SELECT i.id,i.execution_id,i.run_id,i.work_item_id,i.fencing_token,i.target_cluster,"
                    "i.owner,d.scheduler_job_name FROM atlas_ledger.dispatch_intent i "
                    "LEFT JOIN atlas_ledger.dispatch_descriptor d ON d.intent_id=i.id WHERE NOT EXISTS "
                    "(SELECT 1 FROM atlas_ledger.dispatch_observation o "
                    "JOIN atlas_ledger.dispatch_terminal_result t ON t.observation_id=o.id WHERE o.intent_id=i.id) "
                    "AND NOT EXISTS (SELECT 1 FROM atlas_ledger.dispatch_claim c "
                    "WHERE c.request_id=i.id AND c.state NOT IN ('SUBMITTED','RUNNING')) "
                    "ORDER BY i.id"
                )
            ).mappings()
        )
    terminal, unresolved = [], []
    for intent in intents:
        observation = scheduler.lookup(intent)
        if not isinstance(observation, UnresolvedDispatch) and observation.scheduler_job != intent.scheduler_job_name:
            raise ValueError("scheduler job identity differs from the persisted dispatch")
        _record_dispatch_observation(engine, intent, observation, actor=actor)
        if isinstance(observation, (TerminalDispatch, RejectedDispatch)):
            terminal.append(intent.id)
        elif isinstance(observation, UnresolvedDispatch):
            unresolved.append(intent.id)
    return ReconciliationResult(terminal_intent_ids=tuple(terminal), unresolved_intent_ids=tuple(unresolved))


def _record_dispatch_observation(
    engine: Engine,
    intent: OpenDispatch,
    observation: UnresolvedDispatch | RunningDispatch | TerminalDispatch | RejectedDispatch,
    *,
    actor: str,
) -> None:
    """Commit a readback, preserving a newer lease holder and terminal states."""
    values = {
        "intent": str(intent.id),
        "work": str(intent.work_item_id),
        "run": str(intent.run_id),
        "fence": intent.fencing_token,
        "observation": str(uuid4()),
        "actor": actor,
    }
    with engine.begin() as connection:
        head = connection.execute(
            text(
                "SELECT * FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type='work_item' AND aggregate_id=:work FOR UPDATE"
            ),
            values,
        ).one()
        connection.execute(text("SELECT id FROM atlas_ledger.dispatch_intent WHERE id=:intent FOR UPDATE"), values).one()
        prior = connection.execute(
            text(
                "SELECT o.*,t.outcome AS terminal_outcome FROM atlas_ledger.dispatch_observation o "
                "LEFT JOIN atlas_ledger.dispatch_terminal_result t ON t.observation_id=o.id "
                "WHERE o.intent_id=:intent ORDER BY (t.observation_id IS NOT NULL) DESC,"
                "o.observed_at DESC,o.id DESC LIMIT 1"
            ),
            values,
        ).first()
        if prior is not None and prior.terminal_outcome is not None:
            return
        if isinstance(observation, UnresolvedDispatch):
            outcome, job, reason = "ambiguous", None, observation.reason
        elif isinstance(observation, RunningDispatch):
            outcome, job, reason = "reconciled", observation.scheduler_job, "root_running"
        elif isinstance(observation, RejectedDispatch):
            outcome, job, reason = "rejected", observation.scheduler_job, observation.reason_code
        else:
            outcome, job, reason = "terminal", observation.scheduler_job, observation.reason_code
        if prior is not None and (prior.outcome, prior.scheduler_job, prior.reason) == (outcome, job, reason):
            return
        values |= {"observation_outcome": outcome, "job": job, "reason": reason}
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_observation (id,intent_id,outcome,scheduler_job,reason) "
                "VALUES (:observation,:intent,:observation_outcome,:job,:reason)"
            ),
            values,
        )
        if isinstance(observation, RejectedDispatch):
            result = TerminalDispatch(
                scheduler_job=observation.scheduler_job,
                outcome=RootOutcome.FAILED,
                error_class=observation.error_class,
                reason_code=observation.reason_code,
                failure_attempts=0,
                preemption_attempts=0,
                cost_microunits=0,
            )
        elif isinstance(observation, TerminalDispatch):
            result = observation
        else:
            return
        if result.outcome == RootOutcome.SUCCEEDED:
            completed = connection.execute(
                text(
                    "SELECT EXISTS (SELECT 1 FROM atlas_ledger.stage_completion "
                    "WHERE run_id=:run AND work_item_id=:work AND fencing_token=:fence)"
                ),
                values,
            ).scalar_one()
            if not completed:
                result = result.model_copy(
                    update={
                        "outcome": RootOutcome.FAILED,
                        "error_class": ErrorClass.INTEGRATION,
                        "reason_code": "root_exit_without_completion",
                    }
                )
        values |= {
            "outcome": result.outcome.value,
            "error_class": result.error_class.value if result.error_class is not None else None,
            "reason_code": result.reason_code,
            "failures": result.failure_attempts,
            "preemptions": result.preemption_attempts,
            "cost": result.cost_microunits,
        }
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_terminal_result "
                "(observation_id,outcome,error_class,reason_code,failure_attempts,preemption_attempts,cost_microunits) "
                "VALUES (:observation,:outcome,:error_class,:reason_code,:failures,:preemptions,:cost)"
            ),
            values,
        )
        if isinstance(observation, RejectedDispatch):
            record_rejection_usage(
                connection,
                intent_id=intent.id,
                run_id=intent.run_id,
                observation_id=UUID(values["observation"]),
                rejection=observation,
                actor=actor,
            )
        if head.fencing_token < intent.fencing_token or head.owner != intent.owner or head.state in TERMINAL_WORK_STATES:
            return
        values |= {
            "event": str(uuid4()),
            "revision": head.revision,
            "previous": str(head.event_id) if head.event_id is not None else None,
            "state": head.state,
            "fence": head.fencing_token,
            "terminal": WORK_EVENT_BY_OUTCOME[result.outcome],
        }
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,"
                "to_state,fencing_token,actor,reason,scheduler_job,error_class,error_code,"
                "reconciliation_observation_id) "
                "VALUES (:event,'work_item',:work,:revision+1,:revision,:previous,:terminal,:state,:terminal,"
                ":fence,:actor,:reason_code,:job,:error_class,:reason_code,:observation)"
            ),
            values,
        )
