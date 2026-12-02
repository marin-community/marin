# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write the rollout events of a Marin run to Finelog's ``rolloutengine`` tables.

Rows carry the run's ``run_id`` and ``run_attempt_id`` from ``marin.rollout_runs``. A job whose task attempts run
in a child job passes both to the child with ``rollout_run_env``; a job started without them uses its own Iris
identity. Finelog is telemetry here: when it is unreachable the run continues without rows.
"""

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace

from finelog.client import LogClient
from iris.runtime import telemetry as runtime_telemetry
from rolloutengine.finelog_observer import FinelogObserver, FinelogRolloutLog, RolloutScope

logger = logging.getLogger(__name__)

RUN_ID_ENV = "MARIN_ROLLOUT_RUN_ID"
RUN_ATTEMPT_ID_ENV = "MARIN_ROLLOUT_RUN_ATTEMPT_ID"
FLUSH_TIMEOUT = 60.0


def rollout_run_env(run_id: str) -> dict[str, str]:
    """The variables that give a child job's rows this process's ``run_id`` and run attempt, under Iris."""
    runtime = runtime_telemetry.resolve(run_id=run_id)
    if runtime is None:
        return {}
    return {RUN_ID_ENV: run_id, RUN_ATTEMPT_ID_ENV: runtime.attributes["execution_uid"]}


@dataclass(frozen=True)
class RolloutLog:
    """The rollout tables of one process and the run fields of its rows."""

    log: FinelogRolloutLog
    scope: RolloutScope
    content_fraction: float

    def observer(
        self, *, group_id: str, repetition_index: int, retry_index: int, policy_step: int | None = None
    ) -> FinelogObserver:
        """Write one task attempt's rows: its rollout group, its repetition in that group, its earlier retries, and
        the policy step it sampled from (None for attempts outside a training loop)."""
        scope = replace(
            self.scope,
            group_id=group_id,
            repetition_index=repetition_index,
            retry_index=retry_index,
            policy_step=self.scope.policy_step if policy_step is None else policy_step,
        )
        return FinelogObserver(self.log, scope, content_fraction=self.content_fraction)


@asynccontextmanager
async def rollout_log(
    *, phase: str, content_fraction: float, policy_step: int | None = None
) -> AsyncIterator[RolloutLog | None]:
    """Open the rollout tables under Iris, and flush them on exit; yield ``None`` outside Iris.

    ``policy_step`` stamps the base scope for processes whose attempts all sample the same
    weights; per-attempt steps go through ``RolloutLog.observer`` instead.
    """
    runtime = runtime_telemetry.resolve(
        run_id=os.environ.get(RUN_ID_ENV), execution_uid=os.environ.get(RUN_ATTEMPT_ID_ENV)
    )
    if runtime is None:
        logger.debug("no in-cluster Iris context; writing no rollout events")
        yield None
        return
    if RUN_ID_ENV not in os.environ:
        logger.info("%s is not set; rollout events carry this job's run %s", RUN_ID_ENV, runtime.attributes["run_id"])
    # Finelog registers the tables and sends rows in the background; ``flush`` logs the rows it did not confirm.
    client = LogClient.connect(runtime.endpoint, resolver=runtime.resolver)
    log = FinelogRolloutLog(client)
    scope = RolloutScope(
        run_id=runtime.attributes["run_id"],
        run_attempt_id=runtime.attributes["execution_uid"],
        phase=phase,
        policy_step=policy_step,
    )
    try:
        yield RolloutLog(log, scope, content_fraction)
    finally:
        try:
            await asyncio.to_thread(log.flush, FLUSH_TIMEOUT)
        finally:
            client.close()
