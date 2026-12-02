# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write SkyRL rollout events to Finelog's ``rolloutengine`` tables.

Rows carry the run identity from the task runtime's telemetry environment and, per task
attempt, its training phase and the policy step it sampled from. Finelog is telemetry
here: when it is unreachable the run continues without rows.
"""

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from finelog.client import LogClient
from iris.runtime import telemetry as runtime_telemetry
from rolloutengine.finelog_observer import FinelogObserver, FinelogRolloutLog, RolloutScope

logger = logging.getLogger(__name__)

RUN_ID_ENV = "SKYRL_RUN_ID"
RUN_ATTEMPT_ID_ENV = "SKYRL_EXECUTION_UID"
FLUSH_TIMEOUT = 60.0


@dataclass(frozen=True)
class RolloutLog:
    """The rollout tables of one worker process and the run fields of its rows."""

    log: FinelogRolloutLog
    run_id: str
    run_attempt_id: str
    content_fraction: float

    def attempt_scope(
        self, *, phase: str, policy_step: int | None, group_id: str, repetition_index: int, retry_index: int
    ) -> RolloutScope:
        """One task attempt's rows: its phase, the policy step it sampled from, and its group placement."""
        return RolloutScope(
            run_id=self.run_id,
            run_attempt_id=self.run_attempt_id,
            phase=phase,
            policy_step=policy_step,
            group_id=group_id,
            repetition_index=repetition_index,
            retry_index=retry_index,
        )

    def observer(self, scope: RolloutScope) -> FinelogObserver:
        return FinelogObserver(self.log, scope, content_fraction=self.content_fraction)


@asynccontextmanager
async def rollout_log(content_fraction: float | None) -> AsyncIterator[RolloutLog | None]:
    """Open the rollout tables under Iris; yield ``None`` when disabled or outside Iris."""
    if content_fraction is None:
        yield None
        return
    runtime = runtime_telemetry.resolve(
        run_id=os.environ.get(RUN_ID_ENV), execution_uid=os.environ.get(RUN_ATTEMPT_ID_ENV)
    )
    if runtime is None:
        logger.debug("no in-cluster Iris context; writing no rollout events")
        yield None
        return
    # Finelog registers the tables and sends rows in the background; ``flush`` logs the rows it did not confirm.
    client = LogClient.connect(runtime.endpoint, resolver=runtime.resolver)
    log = FinelogRolloutLog(client)
    try:
        yield RolloutLog(log, runtime.attributes["run_id"], runtime.attributes["execution_uid"], content_fraction)
    finally:
        try:
            await asyncio.to_thread(log.flush, FLUSH_TIMEOUT)
        finally:
            client.close()
