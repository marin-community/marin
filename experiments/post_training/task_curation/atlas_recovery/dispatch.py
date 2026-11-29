# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fault-inject fresh dispatch callers around the maintained native Iris binding."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

from finestore.atlas.dispatch import DispatchPlan
from finestore.atlas.execution_budget import CapacityExceeded, CapacityKind
from finestore.atlas.execution_service import ExecutionService
from finestore.atlas.submission import DispatchSubmitter, PreparedDispatch, submit_once
from sqlalchemy import Engine, text

from experiments.post_training.task_curation.atlas_recovery.control import acquire_permit
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, GateManifest
from experiments.post_training.task_curation.atlas_recovery.subjects import ACTOR, identity, start_request

FAULT_EXIT = 73
CAPACITY_EXIT = 76


class DispatchMode(StrEnum):
    START_AND_DIE = "start-and-die"
    SUBMIT = "submit"
    ACCEPT_AND_DIE = "accept-and-die"
    BUDGET_REFUSAL = "budget-refusal"


@dataclass(frozen=True)
class FaultPrepared:
    prepared: PreparedDispatch
    mode: DispatchMode

    def submit(self) -> None:
        if self.mode == DispatchMode.BUDGET_REFUSAL:
            raise RuntimeError("the refused sixth workload reached the RPC boundary")
        self.prepared.submit()
        if self.mode == DispatchMode.ACCEPT_AND_DIE:
            # Real LaunchJobRequest returned its exact accepted identity. The
            # caller dies before submit_once can record an observation.
            os._exit(FAULT_EXIT)


@dataclass(frozen=True)
class BoundedSubmitter:
    native: DispatchSubmitter
    engine: Engine
    manifest: GateManifest
    mode: DispatchMode

    @contextmanager
    def prepare(self, plan: DispatchPlan) -> Iterator[PreparedDispatch]:
        with self.native.prepare(plan) as prepared:
            if self.mode != DispatchMode.BUDGET_REFUSAL:
                acquire_permit(self.engine, self.manifest, plan.scheduler_job_name)
            yield FaultPrepared(prepared, self.mode)


def dispatch_caller(
    execution: ExecutionService,
    native: DispatchSubmitter,
    manifest: GateManifest,
    case: Case,
    mode: DispatchMode,
    *,
    manifest_uri: str,
) -> None:
    """Reconstruct from the sealed manifest; no inherited Python result is reused."""
    engine = execution.engine
    request = start_request(manifest, case, manifest_uri=manifest_uri)
    execution.start_work(request)
    if mode == DispatchMode.START_AND_DIE:
        os._exit(FAULT_EXIT)
    if mode == DispatchMode.BUDGET_REFUSAL:
        if case != Case.BUDGET_REFUSAL:
            raise ValueError("synthetic budget usage is restricted to its isolated fixture execution")
        with engine.begin() as connection:
            # This fixture is labelled synthetic in its policy and event ID.
            # It never represents actual provider prices or CPU metering.
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.run_usage "
                    "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
                    "VALUES (:id,:run,'synthetic-budget-cap-test-only',0,0,0,110) ON CONFLICT DO NOTHING"
                ),
                {"id": str(identity(manifest, "synthetic-budget-usage")), "run": str(request.stage.run_id)},
            )
    guarded = BoundedSubmitter(native, engine, manifest, mode)
    try:
        submit_once(engine, execution.scheduler, guarded, request.dispatch.intent_id, actor=ACTOR)
    except CapacityExceeded as error:
        if mode != DispatchMode.BUDGET_REFUSAL or error.kind != CapacityKind.COST:
            raise
        if (error.exposure, error.limit) != (110, 100):
            raise RuntimeError("budget refusal did not observe the intended synthetic exposure") from error
        raise SystemExit(CAPACITY_EXIT) from None
    if mode == DispatchMode.BUDGET_REFUSAL:
        raise RuntimeError("the synthetic over-budget dispatch was not refused")
