# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claim before launching task work and renew only inside the owning job."""

import logging
import os
import re
import signal
import subprocess
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from rigging.tunnel import terminate_process_group
from sqlalchemy.exc import SQLAlchemyError

from finestore.atlas.dispatch_claims import DispatchClaim, DispatchClaimLost, NativeAttempt
from finestore.atlas.types import DispatchFence

logger = logging.getLogger(__name__)

FENCE_ENVIRONMENT = "ATLAS_DISPATCH_FENCE"
# Simulated provider fields until the authority transport verifies native identity.
NATIVE_TASK_ENVIRONMENT = "IRIS_TASK_ID"
NATIVE_ATTEMPT_UID_ENVIRONMENT = "IRIS_ATTEMPT_UID"
NATIVE_ATTEMPT_PATTERN = re.compile(r"^(\d+):(\d+)$")

DUPLICATE_EXIT_CODE = 79
DEFAULT_TERMINATION_GRACE_SECONDS = 10.0


class ClaimControl(Protocol):
    def claim(self, request_id: UUID, generation: int, job_name: str, native: NativeAttempt) -> DispatchClaim | None:
        """Authenticate the expected job and atomically grant one process claim."""
        ...

    def renew(self, fence: DispatchFence) -> DispatchClaim: ...

    def complete(self, fence: DispatchFence) -> None:
        """Require the matching committed stage result before marking success."""
        ...

    def fail(self, fence: DispatchFence, exit_code: int) -> None: ...

    def superseded(self, fence: DispatchFence) -> None:
        """Record a lost attempt's termination; the current owner stays live."""
        ...


class ClaimedCommandOutcome(StrEnum):
    DUPLICATE = "duplicate"
    COMPLETED = "completed"


class StopReason(StrEnum):
    CHILD_EXITED = "child_exited"
    CLAIM_LOST = "claim_lost"
    RENEWAL_FAILED = "renewal_failed"


def outcome_exit_code(outcome: ClaimedCommandOutcome) -> int:
    """The wrapper process exit for an outcome; a duplicate loser never spawns work."""
    return DUPLICATE_EXIT_CODE if outcome is ClaimedCommandOutcome.DUPLICATE else 0


def native_attempt_identity(job_name: str, environment: Mapping[str, str]) -> NativeAttempt:
    """Parse the simulated native task slot and attempt UID, or fail closed.

    The provider injects these into the task process environment; the sealed
    child environment is separate, so the caller passes its source explicitly.
    """
    task_id = environment.get(NATIVE_TASK_ENVIRONMENT, "")
    attempt_uid = environment.get(NATIVE_ATTEMPT_UID_ENVIRONMENT, "")
    slot = task_id[len(job_name) + 1 :] if task_id.startswith(f"{job_name}/") else ""
    match = NATIVE_ATTEMPT_PATTERN.fullmatch(slot) if attempt_uid else None
    if match is None:
        raise RuntimeError(f"native attempt identity is missing or does not match {job_name}")
    return NativeAttempt(replica=int(match.group(1)), attempt=int(match.group(2)), uid=attempt_uid)


def _terminate_child(process: subprocess.Popen, stop_lock: threading.Lock, grace_seconds: float) -> None:
    """Stop the child process group once; the kill itself holds ``stop_lock``.

    PID reuse cannot redirect the kill: the group is addressed while ``poll``
    proves the child has not been reaped. The watcher's plain ``process.wait()``
    needs no lock; only the terminating side holds it.
    """
    with stop_lock:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace_seconds)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            terminate_process_group(process)
        except ProcessLookupError:
            return
        process.wait()


def _run_renewals(
    control: ClaimControl,
    fence: DispatchFence,
    held: DispatchClaim,
    process: subprocess.Popen,
    stop: threading.Event,
    reasons: list[StopReason],
    renew_interval: int,
) -> None:
    """Renew the lease on the supervisor's own cadence until supervision stops.

    A dead child is never kept alive: every renewal is preceded by a liveness
    check, so a lease cannot be extended after the child exited. Transient
    renewal errors retry within the live lease budget; exhaustion or an
    unrecoverable error fails closed instead of leaving the child running
    unsupervised. A zero-row renewal is the takeover signal.
    """
    while not stop.is_set():
        if stop.wait(renew_interval):
            return
        if process.poll() is not None:
            return
        try:
            held = control.renew(fence)
        except DispatchClaimLost:
            reasons.append(StopReason.CLAIM_LOST)
            stop.set()
            return
        except (OSError, TimeoutError, SQLAlchemyError) as error:
            # Transient transport or database trouble: retry within the lease.
            logger.warning("dispatch renewal retrying within the lease: %s", error)
            expiry = held.lease_expires_at
            if expiry is None or datetime.now(UTC) >= expiry:
                reasons.append(StopReason.RENEWAL_FAILED)
                stop.set()
                return
            continue
        except Exception as error:
            # A programming error will not heal; fail closed immediately.
            logger.exception("dispatch renewal failed closed")
            reasons.append(StopReason.RENEWAL_FAILED)
            stop.set()
            _ = error
            return


def run_claimed_command(
    control: ClaimControl,
    *,
    request_id: UUID,
    generation: int,
    job_name: str,
    argv: tuple[str, ...],
    environment: Mapping[str, str],
    renewal_interval: int | None = None,
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS,
) -> ClaimedCommandOutcome:
    """Exit a loser before task work; stop a child the moment the claim is lost.

    This loop is owned by the in-region task process. It installs no local agent
    or scheduler. The binding supplies the sealed command and declared environment;
    the control client carries authentication, never PostgreSQL credentials.
    """
    native = native_attempt_identity(job_name, os.environ)
    held = control.claim(request_id, generation, job_name, native)
    if held is None:
        return ClaimedCommandOutcome.DUPLICATE
    fence = held.fence()
    interval = renewal_interval if renewal_interval is not None else held.heartbeat_seconds
    child_environment = dict(environment) | {FENCE_ENVIRONMENT: fence.model_dump_json()}
    stop = threading.Event()
    reasons: list[StopReason] = []
    stop_lock = threading.Lock()

    def watch_child() -> None:
        process.wait()
        reasons.append(StopReason.CHILD_EXITED)
        stop.set()

    watcher = threading.Thread(target=watch_child, daemon=True)
    with subprocess.Popen(argv, env=child_environment, start_new_session=True) as process:
        renewals = threading.Thread(
            target=_run_renewals, args=(control, fence, held, process, stop, reasons, interval), daemon=True
        )
        watcher.start()
        renewals.start()
        try:
            stop.wait()
        except BaseException:
            # A supervisor signal must not leave the child group running.
            stop.set()
            _terminate_child(process, stop_lock, termination_grace_seconds)
            raise
        stop_reason = reasons[0] if reasons else StopReason.CHILD_EXITED
        if stop_reason in (StopReason.CLAIM_LOST, StopReason.RENEWAL_FAILED):
            _terminate_child(process, stop_lock, termination_grace_seconds)
            if stop_reason is StopReason.CLAIM_LOST:
                control.superseded(fence)
            raise DispatchClaimLost(f"dispatch claim lost ({stop_reason.value}); child terminated")
        stop.set()
        renewals.join(timeout=termination_grace_seconds)
        exit_code = process.returncode
        if exit_code != 0:
            control.fail(fence, exit_code)
            raise subprocess.CalledProcessError(exit_code, argv)
    control.complete(fence)
    return ClaimedCommandOutcome.COMPLETED


def main(control: ClaimControl, *, request_id: UUID, generation: int, job_name: str, argv: tuple[str, ...]) -> int:
    """The wrapper entrypoint: claim, supervise one sealed child, map the outcome.

    A duplicate loser exits 79 before spawning the child; a child failure
    propagates its nonzero exit code; a lost claim also reports 79 because no
    work from this attempt may be attributed to it afterwards.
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
    except DispatchClaimLost:
        return DUPLICATE_EXIT_CODE
