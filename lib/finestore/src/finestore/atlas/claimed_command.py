# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claim before launching task work and renew only inside the owning job."""

import os
import re
import subprocess
from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol
from uuid import UUID, uuid4

from rigging.tunnel import terminate_process_group

from finestore.atlas.dispatch_claims import DispatchClaim
from finestore.atlas.types import DispatchFence

FENCE_ENVIRONMENT = "ATLAS_DISPATCH_FENCE"
# Simulated provider fields until the authority transport verifies native identity.
NATIVE_TASK_ENVIRONMENT = "IRIS_TASK_ID"
NATIVE_ATTEMPT_UID_ENVIRONMENT = "IRIS_ATTEMPT_UID"
NATIVE_ATTEMPT_PATTERN = re.compile(r"^(\d+):(\d+)$")

DUPLICATE_EXIT_CODE = 79


class ClaimControl(Protocol):
    def claim(
        self,
        request_id: UUID,
        generation: int,
        job_name: str,
        native_replica: int,
        native_attempt: int,
        native_attempt_uid: str,
        incarnation_id: UUID,
    ) -> DispatchClaim | None:
        """Authenticate the expected job and atomically grant one process claim."""
        ...

    def renew(self, fence: DispatchFence) -> DispatchClaim: ...

    def complete(self, fence: DispatchFence) -> None:
        """Require the matching committed stage result before marking success."""
        ...

    def fail(self, fence: DispatchFence, exit_code: int) -> None: ...


class ClaimedCommandOutcome(StrEnum):
    DUPLICATE = "duplicate"
    COMPLETED = "completed"


def outcome_exit_code(outcome: ClaimedCommandOutcome) -> int:
    """The wrapper process exit for an outcome; a duplicate loser never spawns work."""
    return DUPLICATE_EXIT_CODE if outcome is ClaimedCommandOutcome.DUPLICATE else 0


def native_attempt_identity(job_name: str) -> tuple[int, int, str]:
    """Parse the simulated native task slot and attempt UID, or fail closed.

    The provider injects these into the task process environment; the sealed
    child environment is separate.
    """
    task_id = os.environ.get(NATIVE_TASK_ENVIRONMENT, "")
    attempt_uid = os.environ.get(NATIVE_ATTEMPT_UID_ENVIRONMENT, "")
    slot = task_id[len(job_name) + 1 :] if task_id.startswith(f"{job_name}/") else ""
    match = NATIVE_ATTEMPT_PATTERN.fullmatch(slot) if attempt_uid else None
    if match is None:
        raise RuntimeError(f"native attempt identity is missing or does not match {job_name}")
    return int(match.group(1)), int(match.group(2)), attempt_uid


def run_claimed_command(
    control: ClaimControl,
    *,
    request_id: UUID,
    generation: int,
    job_name: str,
    argv: tuple[str, ...],
    environment: Mapping[str, str],
) -> ClaimedCommandOutcome:
    """Exit a loser before task work; stop a child if lease renewal fails.

    This loop is owned by the in-region task process. It installs no local agent
    or scheduler. The binding supplies the sealed command and declared environment;
    the control client carries authentication, never PostgreSQL credentials.
    """
    native_replica, native_attempt, native_attempt_uid = native_attempt_identity(job_name)
    held = control.claim(request_id, generation, job_name, native_replica, native_attempt, native_attempt_uid, uuid4())
    if held is None:
        return ClaimedCommandOutcome.DUPLICATE
    fence = held.fence()
    child_environment = dict(environment) | {FENCE_ENVIRONMENT: fence.model_dump_json()}
    with subprocess.Popen(argv, env=child_environment, start_new_session=True) as process:
        try:
            while True:
                try:
                    exit_code = process.wait(timeout=held.heartbeat_seconds)
                    break
                except subprocess.TimeoutExpired:
                    held = control.renew(fence)
        except BaseException:
            terminate_process_group(process)
            raise
        if exit_code != 0:
            control.fail(fence, exit_code)
            raise subprocess.CalledProcessError(exit_code, argv)
    control.complete(fence)
    return ClaimedCommandOutcome.COMPLETED


def main(control: ClaimControl, *, request_id: UUID, generation: int, job_name: str, argv: tuple[str, ...]) -> int:
    """The wrapper entrypoint: claim, supervise one sealed child, map the outcome.

    A duplicate loser exits 79 before spawning the child; a child failure
    propagates its nonzero exit code.
    """
    try:
        return outcome_exit_code(
            run_claimed_command(
                control,
                request_id=request_id,
                generation=generation,
                job_name=job_name,
                argv=argv,
                environment=dict(os.environ),
            )
        )
    except subprocess.CalledProcessError as failure:
        return failure.returncode
