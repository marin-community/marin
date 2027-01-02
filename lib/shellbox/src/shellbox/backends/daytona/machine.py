# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the machine contract on a Daytona sandbox."""

import asyncio
import base64
import errno
import json
import logging
import math
import os
import re
import shlex
import stat
import tarfile
import tempfile
import threading
import time
import uuid
from asyncio import sleep
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import wraps
from http import HTTPStatus
from pathlib import Path, PurePosixPath
from typing import Concatenate, ParamSpec, TypeVar

from daytona import (
    AsyncDaytona,
    AsyncSandbox,
    CreateSandboxFromImageParams,
    CreateSandboxFromSnapshotParams,
    DaytonaConflictError,
    DaytonaConnectionError,
    DaytonaError,
    DaytonaNotFoundError,
    DaytonaRateLimitError,
    DaytonaTimeoutError,
    DaytonaValidationError,
    ExecuteResponse,
    Image,
    SandboxState,
)
from rigging import telemetry
from rigging.task_errors import RetryDisposition
from rigging.telemetry.serialization import EventBody
from rigging.timing import ExponentialBackoff

from shellbox.backends.daytona.errors import (
    DAYTONA_CREATE_OPERATION,
    DAYTONA_DELETE_OPERATION,
    daytona_error_identity,
    daytona_operation_failure,
    machine_errors,
)
from shellbox.backends.daytona.process import DaytonaProcessSession
from shellbox.backends.daytona.snapshot import (
    daytona_image,
    ensure_snapshot,
    snapshot_request_for_spec,
    validate_dockerfile,
    validate_source,
)
from shellbox.backends.daytona.transient import TRANSIENT_RETRIES, retry_transient
from shellbox.backends.docker.machine import INTERRUPT_TIMEOUT, KILL_PROCESS_GROUP_COMMAND, START_COMMAND
from shellbox.image import DOCKERFILE, DockerBuildContext, DockerfileSource, RegistryImage, TaskResource, stage_image
from shellbox.machine import (
    DAYTONA_MAX_SANDBOX_DISK_MB,
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    CommandOutputLost,
    ExitReason,
    MachineCapability,
    MachineDiskFull,
    MachineOperationFailed,
    MachineSpec,
    MachineStartupRefused,
    MachineTerminated,
    MachineUnavailable,
    NetworkPolicy,
    ProcessMachine,
    ProcessScope,
    Result,
    UnsupportedMachineSpec,
    matches_execution_requirements,
)
from shellbox.network_observation import NetworkObservation, NetworkState, record_network_observation
from shellbox.process_session import finish_owned, own_cleanup
from shellbox.task import MachineFactory
from shellbox.transfer import upload_resource_archive

DEFAULT_SANDBOX_TTL_MINUTES = 360
DEFAULT_AUTO_STOP_MINUTES = 30
DEFAULT_OUTPUT_COLLECTION_TIMEOUT = 60
logger = logging.getLogger(__name__)
CONTROL_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
CONTROL_CWD = "/"

# A started sandbox answers its first command quickly, or a replacement sandbox should be tried.
STARTUP_RETRY_BUDGET_SECONDS = 120.0
ROOT_COMMAND_USERS = frozenset({"root", "0", "0:0"})
UNSUPPORTED_USER_GROUP = "Daytona does not support execution users with an explicit group"
COUNT_PREFIX = "SHELLBOX_COUNT="
EXIT_PREFIX = "SHELLBOX_EXIT="
# A launch request now starts the command in the background and returns, so no single request is held open for
# the episode; the exit code is read from the completion file with short control calls instead. The provider
# closes any request at 3600 s of age with a 504, which a long FACET episode always reaches.
LAUNCHED_MARKER = "SHELLBOX_LAUNCHED"
COMMAND_FAST_PATH_SECONDS = 2.5
COMMAND_LAUNCH_CHECK_SECONDS = 0.05
COMMAND_POLL_SECONDS = 25.0
GONE_MARKER = "SHELLBOX_GONE"
CLAIMED_MARKER = "SHELLBOX_CLAIMED"
CLIPPED_OUTPUT_SUFFIX = ".limited"
PROVIDER_DIAGNOSTIC_CHAR_LIMIT = 4096
DISK_FULL_MESSAGE = os.strerror(errno.ENOSPC)
# Go context errors in a sandbox's error reason: the provider stopped the build, not the task's Dockerfile.
PROVIDER_BUILD_INTERRUPTIONS = ("context canceled", "context deadline exceeded")
# Daytona's create rate belongs to the organization, and every root draws on the same account, so an
# unbounded fan-out from dozens of roots is what produces the throttle responses themselves. A root keeps
# at most this many creations in flight and queues the rest behind them.
MAX_CONCURRENT_CREATES = 2
_CREATE_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_CREATES)
MISSING_CONTAINER_IP_MESSAGE = "no IP address found"
# Daytona's runner answers 400 with these when its Docker daemon cannot inspect a started sandbox's container.
CONTAINER_INSPECT_FAILURE_MESSAGE = "failed to inspect sandbox container"
DOCKER_DAEMON_ERROR_MESSAGE = "Error response from daemon"
# The exit trap records the command's status, so a request that lost its connection can still read it.
RUN_COMMAND = (
    'pidfile=$1; completed=$2; shift 2; echo $$ > "$pidfile"; '
    'trap \'echo $? > "$completed"; rm -f "$pidfile"\' EXIT; "$@"'
)
STOP_COMMAND = (
    "pidfile=$1; completed=$2; "
    '[ ! -f "$completed" ] || exit 0; '
    'if read -r pid < "$pidfile"; then '
    'case "$pid" in ""|*[!0-9]*) exit 1;; esac; '
    '[ "$pid" -gt 1 ] || exit 1; set -- "$pid"; ' + KILL_PROCESS_GROUP_COMMAND + ' && exit 0; fi; [ -f "$completed" ]'
)


# An offline sandbox may reach only TEST-NET-1 (RFC 5737), which is never routed. Daytona's ``network_block_all=True``
# breaks DNS but leaves outbound TCP open.
CUTOFF_ALLOW_LIST = "192.0.2.0/24"
OFFLINE_NETWORK: Mapping[str, str | bool] = {"network_allow_list": CUTOFF_ALLOW_LIST}
CUTOFF_TIMEOUT = 60.0
CUTOFF_POLL = 5.0
OPEN_EGRESS_RETRIES = 2
# A provider-side start failure is worth a fresh sandbox: it is what the caller would get from a retried
# attempt, and a start that never finished is the queue's largest single cause of a missing grade.
MAX_START_RETRIES = 3
# The provider names a create it cannot fit with this error, so it is a capacity refusal, not a bad spec.
DAYTONA_VALIDATION_ERROR = "DaytonaValidationError"
EGRESS_RETRY_LABEL = "shellbox.egress_retry"
PROBE_OPEN = "OPEN"
OFFLINE_DISCARD_EVENT = "daytona_offline_discard"
PROBE_CLOSED = "CLOSED"
PROBE_UNAVAILABLE = "NO_PROBE"
# Only an explicit CLOSED counts as offline; a missing tool or any other output fails closed.
# An address family with no route fails to connect, which counts as closed.
EGRESS_PROBE_TARGETS = (("1.1.1.1", 443), ("8.8.8.8", 443), ("2606:4700:4700::1111", 443))
GUEST_SECRET_ENV_PATTERN = (
    r"(^|_)(API_KEY|ACCESS_KEY_ID|SECRET_ACCESS_KEY|SECRET_KEY|TOKEN|PASSWORD|PASSWD|"
    r"CREDENTIALS|PRIVATE_KEY|AUTHORIZATION|BEARER)(_|$)"
)
# Inspect names and presence inside the guest. Emit only the exit status.
GUEST_SECRET_CHECK = r"""
guest_environment=$(env) || exit 1
printf '%s\n' "$guest_environment" | awk -F= -v secret_pattern=__SECRET_PATTERN__ '
    toupper($1) ~ secret_pattern &&
    $0 !~ /^[^=]+=(EMPTY|unused)?$/ { found = 1 }
    END { exit found }
' || exit 1
for file in /run/rigging/secrets/* /run/secrets/* /root/.aws/credentials \
    /root/.config/gcloud/application_default_credentials.json /root/.cache/huggingface/token \
    /root/.netrc /root/.docker/config.json; do
    if [ -f "$file" ]; then exit 1; fi
done
"""


def egress_probe(targets: tuple[tuple[str, int], ...]) -> str:
    """A root script that prints OPEN if any target accepts a TCP connection, CLOSED if none does.

    Before probing it proves the probe works: a connection to a closed loopback port must be refused. A bash
    without ``/dev/tcp`` support or a missing ``timeout`` prints NO_PROBE instead of a false CLOSED.
    """
    tools = f"command -v timeout >/dev/null && command -v bash >/dev/null || {{ echo {PROBE_UNAVAILABLE}; exit 0; }}"
    control = (
        "case $(timeout 5 bash -c 'exec 3<>/dev/tcp/127.0.0.1/1' 2>&1) in "
        f"*'onnection refused'*) ;; *) echo {PROBE_UNAVAILABLE}; exit 0;; esac"
    )
    attempts = "; ".join(
        f"timeout 5 bash -c 'exec 3<>/dev/tcp/{address}/{port}' 2>/dev/null && {{ echo {PROBE_OPEN}; exit 0; }}"
        for address, port in targets
    )
    return f"{tools}; {control}; {attempts}; echo {PROBE_CLOSED}"


def retryable_start_failure(error: MachineOperationFailed) -> bool:
    """Whether a start failure is the provider's, so another sandbox is worth trying.

    A refusal Shellbox raises itself, such as an inconclusive egress probe or a network rule the sandbox
    cannot satisfy, carries no provider identity and would meet the same refusal again.

    The provider rejects a create with a validation error when the account cannot fit the sandbox, which is
    a capacity refusal rather than a malformed request: the same spec succeeds minutes later. It is the
    largest class of lost starts, so it is retried here even though the identity is marked permanent. A
    genuinely invalid spec still fails, at the cost of the bounded retries.
    """
    failure = error.failure
    if failure is None:
        return False
    if failure.retry_disposition is RetryDisposition.TRANSIENT:
        return True
    return failure.cause_type == DAYTONA_VALIDATION_ERROR and failure.provider_status_code == HTTPStatus.BAD_REQUEST


def _control_command(script: str) -> str:
    return shlex.join(
        (
            "/bin/sh",
            "-c",
            f"_SHELLBOX_COMMAND_PATH=$PATH; export _SHELLBOX_COMMAND_PATH; "
            f"PATH={CONTROL_PATH}; export PATH; {script}",
        )
    )


async def _create_sandbox(
    client: AsyncDaytona, params: CreateSandboxFromSnapshotParams | CreateSandboxFromImageParams, timeout: float
) -> AsyncSandbox:
    """Create a sandbox under a caller-owned name, so that repeating a create Daytona already accepted finds it.

    Throttling is retried until the caller's deadline, and a request that failed in transit up to
    ``TRANSIENT_RETRIES`` times.

    Raises:
        MachineUnavailable: Daytona removed the sandbox before it started.
        MachineTerminated: The sandbox entered an error state, or a build failure the task's own image cannot
            explain.
        ConnectionError: A request still failed in transit after its retries, or Daytona answered other than by
            refusing it in its JSON error format, such as with a gateway's error page.
    """
    assert params.name is not None
    backoff = ExponentialBackoff(initial=1, maximum=30, factor=2, jitter=0.5)
    transient_retries = 0

    async def create() -> AsyncSandbox:
        """Create the sandbox while holding one of this root's create slots."""
        acquired = False
        try:
            # A cancellation that lands while a worker thread is waiting for the slot must not release a
            # slot this call never held, or the limiter would admit more creates than it should.
            await asyncio.get_running_loop().run_in_executor(None, _CREATE_SLOTS.acquire)
            acquired = True
            return await client.create(params, timeout=timeout)
        finally:
            if acquired:
                _CREATE_SLOTS.release()

    async def retry_or_raise(error: DaytonaError, lost: str) -> None:
        nonlocal transient_retries
        if transient_retries == TRANSIENT_RETRIES:
            raise ConnectionError(f"{lost} sandbox {params.name}: {error}") from error
        transient_retries += 1
        delay = backoff.next_interval()
        logger.warning("Retrying Daytona creation after %s: delay=%.3f", type(error).__name__, delay)
        await sleep(delay)

    while True:
        try:
            try:
                return await create()
            except DaytonaConflictError:
                sandbox = await client.get(params.name)
                await sandbox.wait_for_sandbox_start(timeout=timeout)
                return sandbox
        except DaytonaNotFoundError as error:
            raise MachineUnavailable(f"Daytona removed sandbox {params.name} before it started") from error
        except DaytonaRateLimitError as error:
            retry_after = max(
                (
                    int(value)
                    for name, value in (error.headers or {}).items()
                    if name.lower().startswith("retry-after") and str(value).isdecimal()
                ),
                default=0,
            )
            delay = max(retry_after, backoff.next_interval())
            logger.warning("Retrying throttled Daytona creation: delay=%.3f", delay)
            await sleep(delay)
        except (DaytonaConnectionError, DaytonaTimeoutError) as error:
            # A connection that cannot succeed, such as one whose TLS certificate fails verification, is permanent.
            if (
                daytona_error_identity(error, operation=DAYTONA_CREATE_OPERATION).retry_disposition
                is RetryDisposition.PERMANENT
            ):
                raise
            await retry_or_raise(error, "Lost the connection to Daytona creating")
        except DaytonaError as error:
            # The SDK reports a sandbox that failed to start without a status code; its state names the failure.
            if error.status_code is None:
                failure = await _provider_start_failure(client, params, error)
                if failure is not None:
                    raise MachineTerminated(f"Daytona sandbox {params.name} {failure}: {error}") from error
                raise
            # The API's own refusal, such as of an invalid sandbox spec, is the provider's verdict.
            if error.status_code < HTTPStatus.INTERNAL_SERVER_ERROR and _json_error_response(error):
                raise
            await retry_or_raise(error, "Daytona failed to create")


async def _provider_start_failure(
    client: AsyncDaytona, params: CreateSandboxFromSnapshotParams | CreateSandboxFromImageParams, error: DaytonaError
) -> str | None:
    """Describe how the sandbox ``params`` names failed to start on the provider's side, or return None.

    ``ERROR`` is a provider failure. ``BUILD_FAILED`` is one for a snapshot, whose image was already built, or when
    the provider interrupted the build; otherwise a sandbox built from an image failed on the task's own Dockerfile,
    which a retry cannot repair. A failed state lookup is recorded as a note on ``error``.
    """
    assert params.name is not None
    try:
        sandbox = await client.get(params.name)
    except DaytonaError as lookup_error:
        error.add_note(f"Reading the state of Daytona sandbox {params.name} also failed: {lookup_error}")
        return None
    if sandbox.state == SandboxState.ERROR:
        return f"entered its error state ({sandbox.error_reason})"
    if sandbox.state != SandboxState.BUILD_FAILED:
        return None
    reason = sandbox.error_reason or ""
    if isinstance(params, CreateSandboxFromSnapshotParams) or any(
        interruption in reason.lower() for interruption in PROVIDER_BUILD_INTERRUPTIONS
    ):
        return f"failed its build ({reason})"
    return None


async def _keep_active(sandbox: AsyncSandbox, interval: float) -> None:
    """Renew activity while the machine is open; running guest processes do not renew it."""
    while True:
        await sleep(interval)
        try:
            await sandbox.refresh_activity(request_timeout=INTERRUPT_TIMEOUT)
        except DaytonaError as error:
            logger.warning("Cannot renew Daytona sandbox activity: %s", error)


async def _stop_keepalive(task: asyncio.Task[None]) -> None:
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


class _OpenEgress(Exception):
    """A completed offline egress probe still reported open egress when polling ended."""


def _declarative_image(source: RegistryImage | DockerfileSource, retry_token: str | None) -> str | Image:
    """Build the declarative image for a start attempt, busting runner cache on egress retries."""
    image = daytona_image(source)
    if retry_token is None:
        return image
    declarative = Image.base(image) if isinstance(image, str) else image
    label = f'LABEL {EGRESS_RETRY_LABEL}="{retry_token}"'
    commands = [label] if declarative.dockerfile().endswith("\n") else ["", label]
    return declarative.dockerfile_commands(commands)


async def _log_open_egress(client: AsyncDaytona, sandbox: AsyncSandbox, name: str, *, deadline: float) -> None:
    """Log the runner that left an offline sandbox open, refreshing the sandbox record when possible."""
    runner_id = sandbox.runner_id
    allow_list_matches = None
    refresh_timeout = min(INTERRUPT_TIMEOUT, deadline - asyncio.get_running_loop().time())
    if refresh_timeout > 0:
        try:
            async with asyncio.timeout(refresh_timeout):
                refreshed = await client.get(name)
            runner_id = refreshed.runner_id
            allow_list_matches = refreshed.network_allow_list == CUTOFF_ALLOW_LIST
        except (DaytonaError, TimeoutError) as lookup_error:
            logger.warning(
                "Could not refresh runner_id for open Daytona sandbox=%s (%s): %s",
                sandbox.id,
                name,
                lookup_error,
            )
    logger.warning(
        "Discarding offline Daytona sandbox=%s runner_id=%s probe=%s",
        sandbox.id,
        runner_id,
        PROBE_OPEN,
    )
    telemetry.event(
        OFFLINE_DISCARD_EVENT,
        EventBody(
            {
                "sandbox_id": sandbox.id,
                "runner_id": runner_id or "unknown",
                "offline_allow_list_matches": allow_list_matches,
            }
        ),
    )


async def _delete_named_sandbox(
    client: AsyncDaytona,
    name: str,
    *,
    wait: bool = False,
    timeout: float | None = None,
) -> None:
    """Delete the sandbox, retrying gateway errors and state changes until ``timeout`` expires.

    When ``timeout`` expires after a retried provider error, raise that error rather than a bare timeout.
    """
    backoff = ExponentialBackoff(initial=1, maximum=4, factor=2, jitter=0)
    retried: DaytonaError | None = None
    effective_timeout = INTERRUPT_TIMEOUT if timeout is None else timeout
    loop = asyncio.get_running_loop()
    delete_deadline = loop.time() + effective_timeout
    try:
        async with asyncio.timeout_at(delete_deadline):
            while True:
                try:
                    sandbox = await client.get(name)
                    if wait:
                        remaining = max(1.0, delete_deadline - loop.time())
                        await client.delete(sandbox, timeout=remaining, wait=True)
                    else:
                        await client.delete(sandbox)
                    return
                except DaytonaNotFoundError:
                    return
                except DaytonaConflictError as error:
                    # Daytona refuses deletion while the sandbox is still starting or stopping.
                    logger.warning("Retrying Daytona sandbox deletion during a state change: %s: %s", name, error)
                    retried = error
                except DaytonaError as error:
                    if (
                        daytona_error_identity(error, operation=DAYTONA_DELETE_OPERATION).retry_disposition
                        is not RetryDisposition.TRANSIENT
                    ):
                        raise
                    logger.warning(
                        "Retrying Daytona sandbox deletion after %s: %s",
                        f"HTTP {error.status_code}" if error.status_code else type(error).__name__,
                        name,
                    )
                    retried = error
                await sleep(backoff.next_interval())
    except TimeoutError as error:
        if retried is not None:
            raise retried from None
        if wait:
            raise MachineOperationFailed(
                f"Daytona sandbox {name} did not reach destroyed state within {effective_timeout:.1f}s"
            ) from error
        raise


@asynccontextmanager
async def _open_client(client_factory: Callable[[], AsyncDaytona]) -> AsyncIterator[AsyncDaytona]:
    """Open a client and close it within ``INTERRUPT_TIMEOUT``, abandoning a close that does not finish."""
    client = client_factory()
    await client.__aenter__()
    try:
        yield client
    finally:
        # The SDK's close waits for its event stream to end, without a limit.
        closing = own_cleanup(client.__aexit__(None, None, None))
        done, _ = await asyncio.wait((closing,), timeout=INTERRUPT_TIMEOUT)
        if done:
            closing.result()
        else:
            logger.warning("Abandoning a Daytona client that did not close")
            closing.cancel()


class DaytonaImageBuild(StrEnum):
    """How a sandbox gets its image.

    ``SNAPSHOT`` builds each distinct image once into a named account snapshot and starts
    sandboxes from it; snapshots persist and count against the account's snapshot quota.
    ``DECLARATIVE`` builds the image for every sandbox and creates no snapshot. The account
    must permit declarative builds.
    """

    SNAPSHOT = "snapshot"
    DECLARATIVE = "declarative"


class DaytonaNetworkMode(StrEnum):
    BLOCK_ALL = "block_all"
    UNRESTRICTED = "unrestricted"
    NETWORK_ALLOW_LIST = "network_allow_list"
    DOMAIN_ALLOW_LIST = "domain_allow_list"


@dataclass(frozen=True)
class DaytonaNetworkPolicy:
    mode: DaytonaNetworkMode
    value: str | None = None

    @classmethod
    def from_config(cls, policy: Mapping[str, str]) -> "DaytonaNetworkPolicy":
        """Parse a declarative policy, rejecting unknown fields."""
        if policy.keys() - {"mode", "value"}:
            raise ValueError("Unknown Daytona network policy fields")
        return cls(DaytonaNetworkMode(policy["mode"]), policy.get("value"))

    def parameters(self) -> dict[str, str | bool]:
        """Return the provider's mutually exclusive network policy fields.

        ``BLOCK_ALL`` is sent as the unroutable allow-list, because the provider's own block-all setting does not
        stop egress.
        """
        mode = DaytonaNetworkMode(self.mode)
        if mode in (DaytonaNetworkMode.NETWORK_ALLOW_LIST, DaytonaNetworkMode.DOMAIN_ALLOW_LIST):
            if not self.value:
                raise ValueError(f"{self.mode} requires an allow list")
            return {mode.value: self.value}
        if self.value is not None:
            raise ValueError(f"{self.mode} does not accept an allow list")
        if mode == DaytonaNetworkMode.BLOCK_ALL:
            return dict(OFFLINE_NETWORK)
        return {"network_block_all": False}


def _json_error_response(error: DaytonaError) -> bool:
    """Whether the response that raised ``error`` is in Daytona's JSON error format."""
    content_type = next(
        (str(value) for name, value in (error.headers or {}).items() if name.lower() == "content-type"), ""
    )
    return content_type.partition(";")[0].strip().lower() == "application/json"


def _toolbox_rejection(error: DaytonaError) -> bool:
    """Whether a started sandbox's toolbox refused the request itself, for example for a path that does not exist,
    in its JSON error format."""
    # The SDK reports a failed file transfer's HTTP response without its status code.
    if not isinstance(error, DaytonaValidationError | DaytonaNotFoundError) or error.status_code is None:
        return False
    if _runner_fault(error):
        return False
    return _json_error_response(error)


def _runner_fault(error: DaytonaError) -> bool:
    """Whether Daytona reported its own runner failing to reach a started sandbox's container, such as an
    unresolved container IP or a Docker daemon error, as a refused request."""
    message = str(error)
    return any(
        marker in message
        for marker in (MISSING_CONTAINER_IP_MESSAGE, CONTAINER_INSPECT_FAILURE_MESSAGE, DOCKER_DAEMON_ERROR_MESSAGE)
    )


class DaytonaOutputUnavailable(ConnectionError):
    """A command ran, but its output could not be read back from the sandbox."""


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _sandbox_errors(
    operation: str,
) -> Callable[
    [Callable[Concatenate["DaytonaMachine", _P], Awaitable[_T]]],
    Callable[Concatenate["DaytonaMachine", _P], Awaitable[_T]],
]:
    """``machine_errors`` for a machine method, recording the machine's sandbox in the failure."""

    def decorate(
        method: Callable[Concatenate["DaytonaMachine", _P], Awaitable[_T]],
    ) -> Callable[Concatenate["DaytonaMachine", _P], Awaitable[_T]]:
        @wraps(method)
        async def wrapper(machine: "DaytonaMachine", *args: _P.args, **kwargs: _P.kwargs) -> _T:
            async with machine_errors(operation, machine.sandbox):
                return await method(machine, *args, **kwargs)

        return wrapper

    return decorate


class DaytonaMachine(ProcessMachine):
    """One Daytona sandbox. Each command gets a fresh process and shared files."""

    def __init__(
        self,
        sandbox: AsyncSandbox,
        spec: MachineSpec,
        resources: AsyncExitStack,
        *,
        output_collection_timeout: float = DEFAULT_OUTPUT_COLLECTION_TIMEOUT,
        accept_observed_egress: bool = False,
    ):
        self.sandbox = sandbox
        self.spec = spec
        self.resources = resources
        self.output_collection_timeout = output_collection_timeout
        self.accept_observed_egress = accept_observed_egress
        self._closed = False
        # Why the machine closed itself, after which its sandbox is in an unknown state.
        self._lost: BaseException | None = None
        self._sessions: set[DaytonaProcessSession] = set()
        self._acquisitions: set[asyncio.Task[None]] = set()
        self._closing: asyncio.Task[None] | None = None
        self._user_switch_checked = False

    def _require_open(self) -> None:
        """Raise ``MachineTerminated`` once the machine closed itself after a failure; using it after its owner
        closed it is a ``RuntimeError``."""
        if not self._closed:
            return
        if self._lost is not None:
            raise MachineTerminated(f"The Daytona machine was closed after {self._lost!r}") from self._lost
        raise RuntimeError("Machine is closed")

    async def _close_after(self, failure: BaseException) -> None:
        self._lost = self._lost or failure
        await self._close_owned()

    async def _control(self, script: str):
        """Run a root command that is safe to run twice, repeating a request that failed in transit."""
        return await retry_transient(lambda: self.sandbox.process.exec(_control_command(script), cwd=CONTROL_CWD))

    async def _require_user_switch(self) -> None:
        if self._user_switch_checked:
            return
        capabilities = await self._control("su --help")
        if capabilities.exit_code or "--session-command" not in capabilities.result:
            raise UnsupportedMachineSpec("Non-root Daytona commands require util-linux su --session-command")
        self._user_switch_checked = True

    async def _user_argv(self, argv: tuple[str, ...], user: str | None) -> tuple[str, ...]:
        if user is None or user in ROOT_COMMAND_USERS:
            return argv
        if ":" in user:
            raise UnsupportedMachineSpec(UNSUPPORTED_USER_GROUP)
        if user.isdecimal():
            account = await self._control(f"getent passwd {shlex.quote(user)}")
            if account.exit_code or not account.result.strip():
                raise ValueError(f"Execution user {user} has no guest account")
            user = account.result.split(":", 1)[0]
        await self._require_user_switch()
        return ("su", "-s", "/bin/sh", "-m", user, "--session-command", shlex.join(argv))

    @_sandbox_errors("open_process")
    async def open_process(self, command: Command) -> DaytonaProcessSession:
        """Attach persistent binary pipes through one provider session and log stream."""
        self._require_open()
        if not command.argv or command.stdin or command.timeout is not None:
            raise ValueError("Process sessions require argv and own stdin and their lifetime")
        if command.output_limit_bytes < 0:
            raise ValueError("Output limit must be nonnegative")

        async def cleanup_failed() -> None:
            if not self._closed:
                await self._close_after(MachineTerminated("Cannot delete a Daytona process session"))

        session = DaytonaProcessSession(
            self.sandbox.process,
            f"shellbox-{uuid.uuid4().hex}",
            stderr_limit=command.output_limit_bytes,
            release=self._sessions.discard,
            failed_cleanup=cleanup_failed,
            provider_failures=self._provider_failures,
        )
        self._sessions.add(session)

        async def start() -> None:
            async with asyncio.timeout(INTERRUPT_TIMEOUT):
                argv = await self._user_argv(command.argv, command.user)
                await session.start(argv, command.cwd or self.spec.workdir or None, {**self.spec.env, **command.env})

        acquisition = asyncio.create_task(start())
        self._acquisitions.add(acquisition)
        try:
            await asyncio.shield(acquisition)
            self._require_open()
            return session
        except BaseException as error:
            try:
                await finish_owned(acquisition)
            except BaseException as acquisition_error:
                if acquisition_error is not error:
                    error.add_note(f"Daytona process acquisition failed ({type(acquisition_error).__name__})")
            try:
                await finish_owned(own_cleanup(session.close()))
            except Exception as cleanup_error:
                error.add_note(f"Daytona process cleanup failed ({type(cleanup_error).__name__})")
            raise
        finally:
            self._acquisitions.discard(acquisition)

    async def _command_result(self, exit_code: int, stdout_path: str, stderr_path: str, limit: int) -> Result:
        # Measure and cap both streams in a single provider round trip. The files
        # stay under the command directory until its normal cleanup.
        count = await self._control(
            "measure_and_cap() { "
            'size=$(wc -c < "$1") || return; '
            'if [ "$size" -gt "$2" ] && [ "$2" -gt 0 ]; then '
            f'head -c "$2" "$1" > "$1{CLIPPED_OUTPUT_SUFFIX}" || return; '
            'fi; printf "%d" "$size"; }; '
            f"out=$(measure_and_cap {shlex.quote(stdout_path)} {limit}) && "
            f"err=$(measure_and_cap {shlex.quote(stderr_path)} {limit}) && "
            f'printf \'{COUNT_PREFIX}%s %s\\n\' "$out" "$err"'
        )
        if count.exit_code:
            raise CommandOutputLost(f"Failed to measure command output: {count.result}")
        match = re.search(rf"(?m)^{COUNT_PREFIX}([0-9]+) ([0-9]+)$", count.result)
        if match is None:
            raise DaytonaOutputUnavailable(f"Invalid command output sizes: {count.result!r}")

        stdout_size, stderr_size = map(int, match.groups())
        stdout, stdout_truncated = await self._download_output(stdout_path, stdout_size, limit)
        stderr, stderr_truncated = await self._download_output(stderr_path, stderr_size, limit)
        return Result(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            reason=ExitReason.EXITED,
        )

    async def _download_output(self, path: str, size: int, limit: int) -> tuple[bytes, bool]:
        """Return the bounded stream bytes and whether any bytes were dropped."""
        truncated = size > limit
        if not size or not limit:
            return b"", truncated
        source = f"{path}{CLIPPED_OUTPUT_SUFFIX}" if truncated else path
        data = await retry_transient(lambda: self.sandbox.fs.download_file(source))
        assert isinstance(data, bytes)
        return data, truncated

    async def _exit_after_lost_request(
        self, request: Callable[[], Awaitable[ExecuteResponse]], pidfile: str, completed: str
    ) -> tuple[int, str]:
        """Repeat a command request that failed in transit and return the command's exit code and diagnostic."""
        response = await retry_transient(request)
        diagnostic = response.result or ""
        lines = diagnostic.splitlines()
        if CLAIMED_MARKER not in lines and LAUNCHED_MARKER not in lines:
            # No earlier request started the command and this one did not detach it, so this response is the
            # command's own.
            return response.exit_code, diagnostic
        return await self._poll_command(pidfile, completed)

    async def _poll_command(self, pidfile: str, completed: str) -> tuple[int, str]:
        """Read a detached command's exit code with short control calls instead of one long request."""
        backoff = ExponentialBackoff(
            initial=COMMAND_POLL_SECONDS, maximum=COMMAND_POLL_SECONDS * 1.2, factor=1, jitter=0
        )
        pidfile, completed = shlex.quote(pidfile), shlex.quote(completed)
        # The exit trap writes the exit code before it removes the pidfile. A pidfile that names a dead
        # process next to an empty exit code means the command shell was killed, so no exit code will come.
        # If neither completed nor pidfile exists after several probes, the wrapper never wrote a pidfile
        # or the sandbox lost its /tmp state, so fail instead of polling until the episode deadline.
        probe = (
            f"if [ -s {completed} ]; then printf '{EXIT_PREFIX}%s\\n' \"$(cat {completed})\"; "
            f"elif {{ read -r pid < {pidfile}; }} 2>/dev/null; then "
            f'if ! kill -0 "$pid" 2>/dev/null && [ ! -s {completed} ]; then echo {GONE_MARKER}; fi; '
            f"else echo MISSING_PIDFILE; fi"
        )
        missing_pid_probes = 0
        while True:
            status = (await self._control(probe)).result or ""
            match = re.search(rf"(?m)^{EXIT_PREFIX}([0-9]+)$", status)
            if match is not None:
                return int(match.group(1)), ""
            if re.search(rf"(?m)^{GONE_MARKER}$", status):
                raise RuntimeError("Daytona command ended without an exit code after its request was lost")
            if re.search(r"(?m)^MISSING_PIDFILE$", status):
                missing_pid_probes += 1
                if missing_pid_probes >= 10:
                    raise RuntimeError("Daytona command lost its pidfile and exit status after its request was lost")
            else:
                missing_pid_probes = 0
            await sleep(backoff.next_interval())

    async def _stop_command(self, pidfile: str, completed_path: str) -> None:
        async with asyncio.timeout(INTERRUPT_TIMEOUT):
            stopped = await self.sandbox.process.exec(
                _control_command(shlex.join(("/bin/sh", "-c", STOP_COMMAND, "stop-command", pidfile, completed_path))),
                cwd=CONTROL_CWD,
            )
            if stopped.exit_code:
                raise RuntimeError(stopped.result)

    async def _remove_command_files(self, prefix: str) -> None:
        async with asyncio.timeout(INTERRUPT_TIMEOUT):
            removed = await self._control(f"rm -rf {shlex.quote(prefix)}")
            if removed.exit_code:
                raise RuntimeError("Cannot remove Daytona command files")

    async def _close_preserving_failure(self, failure: BaseException) -> None:
        try:
            await self._close_after(failure)
        except Exception as cleanup_error:
            failure.add_note(f"Daytona machine cleanup failed: {cleanup_error!r}")

    async def _cleanup_cancelled_command(
        self,
        prefix: str,
        pidfile: str,
        completed_path: str,
        launch_requested: bool,
        cancellation: asyncio.CancelledError,
    ) -> None:
        try:
            if launch_requested:
                await finish_owned(own_cleanup(self._stop_command(pidfile, completed_path)))
            # Cancellation during staging leaves only private files. Keeping the machine
            # available lets the verifier grade work from commands that already finished.
            await finish_owned(own_cleanup(self._remove_command_files(prefix)))
        except BaseException as cleanup_error:
            cancellation.add_note(f"Daytona command cancellation cleanup failed ({type(cleanup_error).__name__})")
            try:
                await finish_owned(own_cleanup(self._close_after(cleanup_error)))
            except BaseException as close_error:
                cancellation.add_note(f"Daytona machine cleanup failed ({type(close_error).__name__})")

    @asynccontextmanager
    async def _provider_failures(self) -> AsyncIterator[None]:
        """Raise a request the started sandbox's toolbox rejected as is, a lost provider connection or any other
        failure of a started sandbox as ``ConnectionError``, and any failure of a sandbox that is no longer started
        as ``MachineTerminated``."""
        try:
            yield
        except (DaytonaConnectionError, DaytonaTimeoutError) as error:
            raise ConnectionError(f"Lost the connection to Daytona sandbox {self.sandbox.id}: {error}") from error
        except DaytonaError as error:
            try:
                await self.sandbox.refresh_data(request_timeout=INTERRUPT_TIMEOUT)
            except DaytonaNotFoundError:
                raise MachineTerminated(f"Daytona sandbox {self.sandbox.id} no longer exists: {error}") from error
            except DaytonaError as probe_error:
                raise ConnectionError(
                    f"Cannot check Daytona sandbox {self.sandbox.id} after {error}: {probe_error}"
                ) from error
            if self.sandbox.state != SandboxState.STARTED:
                raise MachineTerminated(f"Daytona sandbox {self.sandbox.id} is {self.sandbox.state}: {error}") from error
            if _toolbox_rejection(error):
                raise
            # Any other answer, such as a failed authentication or a page from a server that a task's network
            # changes put in the toolbox's place, means the toolbox cannot serve the sandbox.
            raise ConnectionError(f"Daytona cannot reach sandbox {self.sandbox.id}: {error}") from error

    async def open_process_scope(self) -> ProcessScope:
        raise UnsupportedMachineSpec("Daytona does not provide confirmed scoped descendant teardown")

    @_sandbox_errors("run")
    async def run(self, command: Command) -> Result:
        self._require_open()
        if not command.argv:
            raise ValueError("Command argv is empty")
        if command.output_limit_bytes < 0:
            raise ValueError("Output limit must be nonnegative")
        prefix = f"/tmp/.shellbox-{uuid.uuid4().hex}"
        stdin_path, stdout_path, stderr_path = (f"{prefix}/{part}" for part in ("in", "out", "err"))
        script_path = f"{prefix}/command.sh"
        pidfile, completed_path, claim_path = f"{prefix}/pid", f"{prefix}/completed", f"{prefix}/claimed"
        launch_requested = False
        primary_error = None
        exit_code = None
        diagnostic = ""
        environment = {**self.spec.env, **command.env}
        try:
            async with self._provider_failures():
                async with asyncio.timeout(command.timeout) as deadline:
                    argv = (
                        "/bin/sh",
                        "-c",
                        'PATH=$_SHELLBOX_COMMAND_PATH; unset _SHELLBOX_COMMAND_PATH; export PATH; exec "$@"',
                        "shellbox-agent",
                        *command.argv,
                    )
                    argv = await self._user_argv(argv, command.user)
                    argv = (
                        "/bin/sh",
                        "-c",
                        START_COMMAND,
                        "shellbox-start",
                        "/bin/sh",
                        "-c",
                        RUN_COMMAND,
                        "shellbox-command",
                        pidfile,
                        completed_path,
                        *argv,
                    )
                    # The atomically claimed directory keeps retries from running the command twice.
                    claim = shlex.quote(claim_path)
                    pid = shlex.quote(pidfile)
                    completed = shlex.quote(completed_path)
                    # Acknowledge only after the detached process publishes its state. The provider may
                    # reclaim the launch request's process group as soon as the request returns.
                    # Give quick commands a chance to finish in the launch request, since otherwise they
                    # can wait a full polling interval before the caller sees their result.
                    fast_path_checks = (
                        round(COMMAND_FAST_PATH_SECONDS / COMMAND_LAUNCH_CHECK_SECONDS)
                        if command.timeout is None or command.timeout > COMMAND_FAST_PATH_SECONDS
                        else 0
                    )
                    script = (
                        f"if ! mkdir {claim} 2>/dev/null; then "
                        f"if [ -d {claim} ]; then echo {CLAIMED_MARKER}; exit 0; fi; "
                        "echo 'Cannot claim Daytona command directory' >&2; exit 125; fi; "
                        f"{shlex.join(argv)} < {shlex.quote(stdin_path) if command.stdin else '/dev/null'} "
                        f"> {shlex.quote(stdout_path)} 2> {shlex.quote(stderr_path)} & "
                        "launcher=$!; checks=0; "
                        f'while kill -0 "$launcher" 2>/dev/null; do '
                        f"if [ -s {completed} ]; then echo {LAUNCHED_MARKER}; exit 0; fi; "
                        f'if [ -s {pid} ] && [ "$checks" -ge {fast_path_checks} ]; then '
                        f"echo {LAUNCHED_MARKER}; exit 0; fi; "
                        "checks=$((checks + 1)); "
                        f"sleep {COMMAND_LAUNCH_CHECK_SECONDS}; done; "
                        'wait "$launcher"; status=$?; '
                        f"if [ -s {completed} ]; then echo {LAUNCHED_MARKER}; exit 0; fi; "
                        '[ "$status" -ne 0 ] || status=125; exit "$status"'
                    )
                    # The name is random, so `-p` only makes a repeated request succeed.
                    prepared = await self._control(f"umask 077; mkdir -p {shlex.quote(prefix)}")
                    if prepared.exit_code and DISK_FULL_MESSAGE in prepared.result:
                        raise MachineDiskFull(f"Daytona sandbox {self.sandbox.id} is full: {prepared.result}")
                    if prepared.exit_code:
                        raise RuntimeError(f"Cannot create private command directory: {prepared.result}")
                    if command.stdin:
                        stdin = command.stdin
                        await retry_transient(lambda: self.sandbox.fs.upload_file_stream(stdin, stdin_path))
                    # Nested shell quoting can exceed execve's single-argument limit
                    # even when every original command argument fits.
                    await retry_transient(lambda: self.sandbox.fs.upload_file_stream(script.encode(), script_path))
                    launch_requested = True

                    def request():
                        return self.sandbox.process.exec(
                            _control_command(shlex.join(("/bin/sh", script_path))),
                            cwd=command.cwd or self.spec.workdir or None,
                            env=environment,
                            timeout=math.ceil(command.timeout + 10) if command.timeout is not None else None,
                        )

                    started = time.monotonic()
                    try:
                        response = await request()
                        launched = response.result or ""
                        if LAUNCHED_MARKER in launched.splitlines() or CLAIMED_MARKER in launched.splitlines():
                            exit_code, diagnostic = await self._poll_command(pidfile, completed_path)
                        else:
                            exit_code, diagnostic = response.exit_code, launched
                    except DaytonaError as error:
                        if (
                            daytona_error_identity(error, operation="run").retry_disposition
                            is not RetryDisposition.TRANSIENT
                        ):
                            raise
                        logger.warning(
                            "Reattaching to a Daytona command after %s (status=%s provider_error=%s age=%.1fs)",
                            type(error).__name__,
                            getattr(error, "status_code", None),
                            getattr(error, "error_code", None),
                            time.monotonic() - started,
                        )
                        exit_code, diagnostic = await self._exit_after_lost_request(request, pidfile, completed_path)
                async with asyncio.timeout(self.output_collection_timeout):
                    try:
                        return await self._command_result(
                            exit_code, stdout_path, stderr_path, command.output_limit_bytes
                        )
                    except Exception as error:
                        error.add_note(
                            "Daytona exec response: "
                            + json.dumps(
                                {
                                    "exit_code": exit_code,
                                    "diagnostic": diagnostic[:PROVIDER_DIAGNOSTIC_CHAR_LIMIT],
                                    "diagnostic_truncated": len(diagnostic) > PROVIDER_DIAGNOSTIC_CHAR_LIMIT,
                                }
                            )
                        )
                        raise
        except TimeoutError as error:
            if exit_code is not None:
                primary_error = DaytonaOutputUnavailable("Cannot collect Daytona command output")
                raise primary_error from error
            if not deadline.expired():
                primary_error = error
                raise
            if not launch_requested:
                return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
            try:
                await self._stop_command(pidfile, completed_path)
            except asyncio.CancelledError as cancellation:
                primary_error = cancellation
                await self._cleanup_cancelled_command(prefix, pidfile, completed_path, launch_requested, cancellation)
                raise
            except Exception as error:
                # Closing the machine ends it, so the caller sees the machine as terminated.
                primary_error = MachineTerminated(
                    "Daytona sandbox stopped responding to the command stop request"
                    if isinstance(error, TimeoutError)
                    else "Cannot stop the Daytona command process group"
                )
                await self._close_preserving_failure(primary_error)
                raise primary_error from error
            return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        except asyncio.CancelledError as cancellation:
            primary_error = cancellation
            await self._cleanup_cancelled_command(prefix, pidfile, completed_path, launch_requested, cancellation)
            raise
        except BaseException as error:
            primary_error = error
            raise
        finally:
            if not self._closed and not isinstance(primary_error, asyncio.CancelledError):
                try:
                    await self._remove_command_files(prefix)
                except asyncio.CancelledError as cancellation:
                    await self._close_preserving_failure(cancellation)
                    raise
                except Exception as error:
                    if primary_error is None:
                        primary_error = MachineTerminated(
                            "Daytona sandbox stopped responding to command file cleanup"
                            if isinstance(error, TimeoutError)
                            else "Cannot remove Daytona command files"
                        )
                        await self._close_preserving_failure(primary_error)
                        raise primary_error from error
                    primary_error.add_note(f"Daytona command cleanup failed: {error}")
                    await self._close_preserving_failure(primary_error)

    async def upload_resource(self, resource: TaskResource) -> None:
        if resource.mtime_ns is None:
            await super().upload_resource(resource)
        else:
            await upload_resource_archive(self, resource)

    @_sandbox_errors("upload")
    async def upload(self, source: Path, target: str) -> None:
        self._require_open()
        # Each transfer rewrites its target, so a transfer that lost its connection starts over.
        async with self._provider_failures():
            await retry_transient(lambda: self._upload(source, target))

    async def _upload(self, source: Path, target: str) -> None:
        if source.is_dir():
            with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
                with tarfile.open(archive.name, "w:gz") as tar:
                    tar.add(source, arcname=".")
                remote_archive = f"/tmp/.shellbox-{uuid.uuid4().hex}.tar.gz"
                await self.sandbox.fs.upload_file_stream(Path(archive.name).read_bytes(), remote_archive)
            result = await self.sandbox.process.exec(
                _control_command(
                    f"mkdir -p {shlex.quote(target)} && tar xzf {shlex.quote(remote_archive)} -C {shlex.quote(target)}"
                    f"; status=$?; rm -f {shlex.quote(remote_archive)}; exit $status"
                ),
                cwd=CONTROL_CWD,
            )
        else:
            parent = str(PurePosixPath(target).parent)
            result = await self.sandbox.process.exec(
                _control_command(f"mkdir -p {shlex.quote(parent)}"), cwd=CONTROL_CWD
            )
            if result.exit_code:
                raise RuntimeError(f"Failed to create {parent}: {result.result}")
            await self.sandbox.fs.upload_file_stream(source.read_bytes(), target)
            mode = stat.S_IMODE(source.stat().st_mode)
            result = await self.sandbox.process.exec(
                _control_command(f"chmod {mode:o} {shlex.quote(target)}"),
                cwd=CONTROL_CWD,
            )
        if result.exit_code:
            raise RuntimeError(f"Failed to upload {source}: {result.result}")

    @_sandbox_errors("download")
    async def download(self, source: str, target: Path) -> None:
        self._require_open()
        async with self._provider_failures():
            await retry_transient(lambda: self._download(source, target))

    async def _download(self, source: str, target: Path) -> None:
        probe = await self.sandbox.process.exec(_control_command(f"test -d {shlex.quote(source)}"), cwd=CONTROL_CWD)
        if probe.exit_code == 0:
            remote_archive = f"/tmp/.shellbox-{uuid.uuid4().hex}.tar.gz"
            result = await self.sandbox.process.exec(
                _control_command(f"tar czf {shlex.quote(remote_archive)} -C {shlex.quote(source)} ."), cwd=CONTROL_CWD
            )
            if result.exit_code:
                raise RuntimeError(f"Failed to archive {source}: {result.result}")
            try:
                data = await self.sandbox.fs.download_file(remote_archive)
                assert isinstance(data, bytes)
                target.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
                    Path(archive.name).write_bytes(data)
                    with tarfile.open(archive.name, "r:gz") as tar:
                        tar.extractall(target, filter="data")
            finally:
                await self.sandbox.process.exec(
                    _control_command(f"rm -f {shlex.quote(remote_archive)}"), cwd=CONTROL_CWD
                )
            return
        data = await self.sandbox.fs.download_file(source)
        assert isinstance(data, bytes)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    @_sandbox_errors("block_network")
    async def block_network(self) -> None:
        """Switch the running sandbox to the offline allow-list, then prove from inside it that egress is closed."""
        self._require_open()
        await retry_transient(lambda: self.sandbox.update_network_settings(**OFFLINE_NETWORK))
        if self.accept_observed_egress:
            await _observe_guest_egress(self.sandbox, NetworkState.CLOSED, phase="after_setup")
            return
        try:
            # The probes poll for CUTOFF_TIMEOUT; the last one may then run for one command timeout.
            async with asyncio.timeout(CUTOFF_TIMEOUT + INTERRUPT_TIMEOUT):
                await _require_no_egress(self.sandbox)
        except _OpenEgress as error:
            raise MachineOperationFailed(str(error)) from None
        except TimeoutError as error:
            raise MachineOperationFailed("The Daytona sandbox's egress probe did not answer") from error

    @_sandbox_errors(DAYTONA_DELETE_OPERATION)
    async def close(self) -> None:
        await self._close_owned()

    async def _close_owned(self) -> None:
        if self._closing is None:
            self._closed = True
            self._closing = own_cleanup(self._close())
        try:
            await asyncio.shield(self._closing)
        except asyncio.CancelledError as error:
            try:
                await finish_owned(self._closing)
            except Exception as cleanup_error:
                error.add_note(f"Daytona cleanup failed ({type(cleanup_error).__name__})")
            raise

    async def _close(self) -> None:
        try:
            await asyncio.gather(*tuple(self._acquisitions), return_exceptions=True)
            results = await asyncio.gather(
                *(session.close() for session in tuple(self._sessions)), return_exceptions=True
            )
        finally:
            await self.resources.aclose()
        for result in results:
            if isinstance(result, BaseException):
                raise result


async def _startup_command(sandbox: AsyncSandbox, script: str, cwd: str | None = CONTROL_CWD) -> ExecuteResponse:
    """Run a root command in a started sandbox, retrying a request that failed in transit for a bounded time.

    A sandbox's first commands can take longer than one request to answer, so the retry budget is far longer than
    a normal request. It is bounded all the same: an unreachable sandbox used to retry until the caller's episode
    deadline, which stranded the attempt for hours without recording anything. Failing here instead hands the
    attempt back to the retry that builds a fresh sandbox.

    Raises:
        ConnectionError: The new sandbox never answered, which a new sandbox can repair.
    """
    try:
        async with asyncio.timeout(STARTUP_RETRY_BUDGET_SECONDS):
            return await retry_transient(
                lambda: sandbox.process.exec(_control_command(script), cwd=cwd, timeout=INTERRUPT_TIMEOUT),
                retries=math.inf,
            )
    except TimeoutError as error:
        raise ConnectionError(
            f"Daytona sandbox {sandbox.id} did not answer its startup command within "
            f"{STARTUP_RETRY_BUDGET_SECONDS:.0f} s"
        ) from error
    except DaytonaError as error:
        if not _runner_fault(error):
            raise
        raise ConnectionError(f"Daytona cannot reach new sandbox {sandbox.id}: {error}") from error


async def _observe_guest_egress(sandbox: AsyncSandbox, requested: NetworkState, *, phase: str) -> None:
    """Audit guest credentials and retain the requested and measured state."""
    audit = await _startup_command(sandbox, GUEST_SECRET_CHECK, cwd=CONTROL_CWD)
    if audit.exit_code != 0:
        raise MachineOperationFailed("Daytona guest credential check failed")
    if not sandbox.runner_id:
        try:
            async with asyncio.timeout(CUTOFF_POLL):
                await sandbox.refresh_data(request_timeout=CUTOFF_POLL)
        except (DaytonaError, TimeoutError) as error:
            logger.warning("Daytona runner metadata unavailable during egress audit (%s)", type(error).__name__)
    probe = await _startup_command(sandbox, egress_probe(EGRESS_PROBE_TARGETS), cwd=CONTROL_CWD)
    answer = (probe.result.strip().splitlines() or [""])[-1]
    observed = NetworkState.UNKNOWN
    if probe.exit_code == 0 and answer in (PROBE_OPEN, PROBE_CLOSED):
        observed = NetworkState(answer.lower())
    record_network_observation(
        NetworkObservation(requested, observed, sandbox.runner_id or "unknown", sandbox.id, phase)
    )
    if observed is NetworkState.UNKNOWN and requested is NetworkState.CLOSED:
        raise MachineOperationFailed("Daytona guest egress probe did not return a measurement")


async def _require_no_egress(
    sandbox: AsyncSandbox,
    *,
    deadline: float | None = None,
    reapply: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Prove from inside the sandbox, as root, that public addresses refuse TCP connections.

    The provider applies a network policy asynchronously, so the probe repeats every ``CUTOFF_POLL`` seconds for
    up to ``CUTOFF_TIMEOUT`` seconds. If ``deadline`` arrives after a completed ``OPEN`` answer, that ``OPEN``
    result is raised instead of a startup timeout. A new sandbox can reapply its policy once within
    the polling window. Only a completed probe that answers CLOSED passes.
    """
    loop = asyncio.get_running_loop()
    poll_deadline = loop.time() + CUTOFF_TIMEOUT
    last_open_result: str | None = None
    policy_reapplied = False
    try:
        async with asyncio.timeout_at(deadline):
            while True:
                probe = await _startup_command(sandbox, egress_probe(EGRESS_PROBE_TARGETS))
                # The provider may print shell diagnostics, such as a failed getcwd, before the script's answer.
                answer = (probe.result.strip().splitlines() or [""])[-1]
                if probe.exit_code == 0 and answer == PROBE_OPEN:
                    last_open_result = probe.result.strip()
                    if reapply is not None and loop.time() < poll_deadline:
                        try:
                            async with asyncio.timeout_at(min(poll_deadline, loop.time() + CUTOFF_POLL)):
                                await reapply()
                            policy_reapplied = True
                        except (DaytonaError, TimeoutError) as error:
                            logger.warning("Could not reapply Daytona offline policy (%s)", type(error).__name__)
                        reapply = None
                if (probe.exit_code == 0 and answer != PROBE_OPEN) or loop.time() >= poll_deadline:
                    break
                await asyncio.sleep(CUTOFF_POLL)
    except TimeoutError:
        if last_open_result is not None:
            raise _OpenEgress(
                f"The Daytona sandbox has egress although its network is blocked: {last_open_result!r}"
            ) from None
        raise
    # The SDK reports a missing exit status as None, which is not a completed probe.
    if probe.exit_code != 0 or answer != PROBE_CLOSED:
        message = f"The Daytona sandbox has egress although its network is blocked: {probe.result.strip()!r}"
        if probe.exit_code == 0 and answer == PROBE_OPEN:
            raise _OpenEgress(message)
        raise MachineOperationFailed(message)
    if policy_reapplied:
        telemetry.event(
            "daytona_offline_policy_reapplied",
            EventBody({"sandbox_id": sandbox.id, "runner_id": sandbox.runner_id or "unknown"}),
        )


async def _prepared_spec(sandbox: AsyncSandbox, spec: MachineSpec) -> MachineSpec:
    """Check that a started sandbox can run commands, create its workdir, and return ``spec`` with it resolved."""
    prepared = await _startup_command(sandbox, "command -v setsid")
    if prepared.exit_code:
        raise UnsupportedMachineSpec("Daytona task images require setsid for command timeout recovery")
    if not spec.workdir:
        default_cwd = await _startup_command(sandbox, "pwd -L", cwd=None)
        image_workdir = default_cwd.result.removesuffix("\n")
        if default_cwd.exit_code or not PurePosixPath(image_workdir).is_absolute():
            raise RuntimeError(f"Cannot resolve Daytona image workdir: {default_cwd.result!r}")
        return replace(spec, workdir=image_workdir)
    workdir_result = await _startup_command(sandbox, shlex.join(("mkdir", "-p", "--", spec.workdir)))
    if workdir_result.exit_code:
        raise RuntimeError(f"Failed to create workdir {spec.workdir}: {workdir_result.result!r}")
    return spec


class DaytonaMachineFactory(MachineFactory):
    """Create a Daytona sandbox from a registry image or Docker build context."""

    backend: Backend = Backend.DAYTONA

    def __init__(
        self,
        client_factory: Callable[[], AsyncDaytona] | None = AsyncDaytona,
        *,
        ttl_minutes: int = DEFAULT_SANDBOX_TTL_MINUTES,
        auto_stop_interval: int = DEFAULT_AUTO_STOP_MINUTES,
        labels: Mapping[str, str] | None = None,
        create_timeout: float = 600,
        output_collection_timeout: float = DEFAULT_OUTPUT_COLLECTION_TIMEOUT,
        accept_observed_egress: bool = False,
        network_policy: DaytonaNetworkPolicy | None = None,
        image_build: DaytonaImageBuild = DaytonaImageBuild.SNAPSHOT,
    ):
        if auto_stop_interval < 0:
            raise ValueError("Daytona auto-stop interval must be nonnegative")
        self.client_factory = client_factory
        self.ttl_minutes = ttl_minutes
        self.auto_stop_interval = auto_stop_interval
        self.labels = {"owner": "shellbox", **(labels or {})}
        self.create_timeout = create_timeout
        self.output_collection_timeout = output_collection_timeout
        self.accept_observed_egress = accept_observed_egress
        self._online_network = {"network_block_all": False} if network_policy is None else network_policy.parameters()
        # A ``block_all`` policy makes every spec offline, including specs that allow the network.
        self._online_blocks_all = network_policy is not None and network_policy.mode == DaytonaNetworkMode.BLOCK_ALL
        self.image_build = image_build

    def _clients(self) -> Callable[[], AsyncDaytona]:
        """Resolve the configured client factory for one provider session."""
        if self.client_factory is None:
            raise ValueError("Daytona requires an explicit host connection")
        return self.client_factory

    def _check_spec(self, spec: MachineSpec) -> DockerfileSource | DockerBuildContext | RegistryImage:
        source = spec.source
        if not isinstance(source, DockerfileSource | DockerBuildContext | RegistryImage):
            raise UnsupportedMachineSpec("Daytona requires a registry image or Docker build context")
        if spec.storage_mb is not None and spec.storage_mb > DAYTONA_MAX_SANDBOX_DISK_MB:
            raise UnsupportedMachineSpec(
                f"Daytona caps a sandbox disk at {DAYTONA_MAX_SANDBOX_DISK_MB} MB, not {spec.storage_mb} MB"
            )
        user = spec.required_command_user
        if user is not None and user not in ROOT_COMMAND_USERS and ":" in user:
            raise UnsupportedMachineSpec(UNSUPPORTED_USER_GROUP)
        return source

    def _offline(self, spec: MachineSpec) -> bool:
        return spec.network is not NetworkPolicy.ALLOW or self._online_blocks_all

    def _network_parameters(self, spec: MachineSpec) -> Mapping[str, str | bool]:
        if not self._offline(spec):
            return self._online_network
        if MachineCapability.NETWORK in spec.capabilities:
            raise UnsupportedMachineSpec("Daytona guest policy blocks required network access")
        return OFFLINE_NETWORK

    def matches(self, spec: MachineSpec) -> bool:
        try:
            source = self._check_spec(spec)
            self._network_parameters(spec)
            if isinstance(source, DockerBuildContext):
                dockerfile = next(resource for resource in source.files if resource.path == DOCKERFILE)
                validate_dockerfile(base64.b64decode(dockerfile.source.content_base64).decode())
            elif isinstance(source, DockerfileSource):
                validate_source(source)
        except UnsupportedMachineSpec:
            return False
        reference = source.reference if isinstance(source, RegistryImage) else None
        return matches_execution_requirements(
            spec,
            capabilities=LINUX_PROCESS_CAPABILITIES
            | MachineCapability.CUSTOM_USER
            | MachineCapability.ISOLATED_LOOPBACK
            | MachineCapability.NETWORK_CUTOFF,
            image_reference=reference,
            backend=self.backend,
        )

    @machine_errors(DAYTONA_CREATE_OPERATION)
    async def create(self, spec: MachineSpec) -> DaytonaMachine:
        timeout = self.create_timeout if spec.startup_timeout is None else spec.startup_timeout
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        attempt = 0
        start_backoff = ExponentialBackoff(initial=1, maximum=15, factor=2, jitter=0.5)
        while True:
            try:
                return await self._create_once(spec, timeout, deadline, attempt=attempt)
            except _OpenEgress as error:
                # Only replace a sandbox before it has been handed to the caller for setup.
                timeout = deadline - loop.time()
                if attempt == OPEN_EGRESS_RETRIES or timeout <= 0:
                    raise MachineOperationFailed(str(error)) from None
                attempt += 1
            except MachineOperationFailed as error:
                timeout = deadline - loop.time()
                if not retryable_start_failure(error) or attempt >= MAX_START_RETRIES or timeout <= 0:
                    raise
                attempt += 1
                delay = min(start_backoff.next_interval(), timeout)
                logger.warning("Retrying Daytona start after %s: delay=%.3f", type(error).__name__, delay)
                await sleep(delay)

    async def _create_once(
        self,
        spec: MachineSpec,
        timeout: float,
        deadline: float,
        *,
        attempt: int,
    ) -> DaytonaMachine:
        if self.accept_observed_egress and any(
            re.search(GUEST_SECRET_ENV_PATTERN, key.upper()) and value not in ("", "EMPTY", "unused")
            for key, value in spec.env.items()
        ):
            raise UnsupportedMachineSpec("Observed Daytona egress requires a secret-free guest environment")
        started = time.monotonic()
        network = self._network_parameters(spec)
        loop = asyncio.get_running_loop()
        async with AsyncExitStack() as lifetime:
            client = await lifetime.enter_async_context(_open_client(self._clients()))
            async with asyncio.timeout_at(deadline), AsyncExitStack() as build:
                source = build.enter_context(stage_image(self._check_spec(spec)))
                request = snapshot_request_for_spec(replace(spec, source=source))
                name = f"shellbox-{uuid.uuid4().hex}"
                sandbox_fields = dict(
                    name=name,
                    os_user="root",
                    env_vars=spec.env,
                    **network,
                    ttl_minutes=self.ttl_minutes,
                    auto_stop_interval=self.auto_stop_interval,
                    auto_delete_interval=0,
                    labels=dict(self.labels),
                )
                snapshot_name = None
                if self.image_build == DaytonaImageBuild.SNAPSHOT:
                    snapshot_name = await ensure_snapshot(client, request)
                    params = CreateSandboxFromSnapshotParams(snapshot=snapshot_name, **sandbox_fields)
                else:
                    retry_token = name if attempt > 0 else None
                    params = CreateSandboxFromImageParams(
                        image=_declarative_image(request.source, retry_token),
                        resources=request.resources,
                        **sandbox_fields,
                    )
                wait_for_destruction = False

                async def cleanup() -> None:
                    remaining = deadline - loop.time()
                    wait = wait_for_destruction and remaining > 0
                    delete_timeout = max(INTERRUPT_TIMEOUT, remaining) if wait else None
                    await _delete_named_sandbox(client, name, wait=wait, timeout=delete_timeout)

                lifetime.push_async_callback(cleanup)
                try:
                    sandbox = await _create_sandbox(client, params, timeout=timeout)
                except (ConnectionError, DaytonaError) as error:
                    # A create that lost its answer may still own a sandbox. The lifetime stack
                    # must finish deleting it by name before Shellbox sees a startup refusal.
                    provider_error = error if isinstance(error, DaytonaError) else error.__cause__
                    if isinstance(provider_error, DaytonaError):
                        failure = daytona_operation_failure(
                            provider_error, operation=DAYTONA_CREATE_OPERATION, elapsed=time.monotonic() - started
                        )
                        if failure.retry_disposition is RetryDisposition.TRANSIENT:
                            raise MachineStartupRefused("Daytona sandbox creation failed", failure=failure) from error
                    raise
            if self.auto_stop_interval:
                keepalive = asyncio.create_task(_keep_active(sandbox, self.auto_stop_interval * 60 / 3))
                lifetime.push_async_callback(_stop_keepalive, keepalive)
            try:
                async with machine_errors("start", sandbox):
                    async with asyncio.timeout_at(deadline):
                        effective_spec = await _prepared_spec(sandbox, spec)
                    if self.accept_observed_egress:
                        requested = NetworkState.CLOSED if self._offline(spec) else NetworkState.OPEN
                        async with asyncio.timeout_at(deadline):
                            await _observe_guest_egress(sandbox, requested, phase="startup")
                    elif self._offline(spec):
                        try:
                            await _require_no_egress(
                                sandbox,
                                deadline=deadline,
                                reapply=lambda: sandbox.update_network_settings(**OFFLINE_NETWORK),
                            )
                        except _OpenEgress:
                            wait_for_destruction = attempt < OPEN_EGRESS_RETRIES
                            await _log_open_egress(client, sandbox, name, deadline=deadline)
                            raise
                    machine = DaytonaMachine(
                        sandbox,
                        effective_spec,
                        lifetime,
                        output_collection_timeout=self.output_collection_timeout,
                        accept_observed_egress=self.accept_observed_egress,
                    )
                    if spec.required_command_user is not None and spec.required_command_user not in ROOT_COMMAND_USERS:
                        async with asyncio.timeout_at(deadline):
                            await machine._require_user_switch()
            except TimeoutError as error:
                raise ConnectionError(
                    f"Daytona sandbox {sandbox.id} did not answer before its startup deadline"
                ) from error
            machine.resources = lifetime.pop_all()
            return machine
