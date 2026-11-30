# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claim before launching task work and renew only inside the owning job."""

import subprocess
from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol
from uuid import UUID, uuid4

from rigging.tunnel import terminate_process_group

from finestore.atlas.dispatch_claims import DispatchClaim
from finestore.atlas.types import DispatchFence

FENCE_ENVIRONMENT = "ATLAS_DISPATCH_FENCE"


class ClaimControl(Protocol):
    def claim(self, request_id: UUID, generation: int, job_name: str, incarnation_id: UUID) -> DispatchClaim | None:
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
    held = control.claim(request_id, generation, job_name, uuid4())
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
