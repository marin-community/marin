# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a registry image as an Iris SANDBOX job and exec into its container."""

import ast
import asyncio
import base64
import errno
import logging
import math
import re
import shlex
import stat
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path, PurePosixPath

import httpx
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cli.connect import ControllerEndpoint, connect_controller
from iris.client import IrisClient, Job, Task
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.resources.state import TaskState
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.compression import IRIS_RPC_COMPRESSIONS
from iris.rpc.controller_connect import ControllerServiceClientSync
from iris.rpc.errors import DEFAULT_RETRY_MAX_ATTEMPTS, DEFAULT_RETRY_MAX_ELAPSED, extract_error_details
from rigging.credentials import ClientCredentials
from rigging.secrets import SecretSpec, resolve_secret_spec
from rigging.timing import Duration, ExponentialBackoff, retry_with_backoff

from shellbox.image import RegistryImage, TaskResource
from shellbox.machine import (
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    CommandOutcomeUnknown,
    ExecSetupFailed,
    ExitReason,
    GuestHelperFailed,
    GuestPathError,
    Machine,
    MachineCancelled,
    MachineCapability,
    MachineResourceExhausted,
    MachineSpec,
    MachineStartupRefused,
    MachineTerminated,
    MachineUnavailable,
    NetworkPolicy,
    ProcessScope,
    RequestNotSent,
    Result,
    UnsupportedMachineSpec,
    check_guest_file,
    matches_execution_requirements,
    read_file_script,
    write_file_script,
)
from shellbox.process_session import PROBE_PROCESS_GROUP_COMMAND, PROCESS_GROUP_ABSENT_EXIT_CODE
from shellbox.task import MachineFactory
from shellbox.transfer import upload_resource_archive

# The worker runs `docker exec` or `kubectl exec` with the command as argv, and Linux caps one
# argument at 128 KiB (MAX_ARG_STRLEN). An upload chunk travels base64-encoded inside one
# `sh -c` script, so 64 KiB of data (87,384 encoded bytes) leaves room for the target path.
TRANSFER_CHUNK_BYTES = 64 * 1024
READ_FILE_SIZE = read_file_script('wc -c < "$p"')
TRUNCATE_FILE = write_file_script('true > "$p"')

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_MB = 2048
DEFAULT_DISK_MB = 10240
DEFAULT_SCHEDULING_TIMEOUT = 600
IDLE_ENTRYPOINT = "trap 'exit 0' TERM INT; sleep infinity & wait"
"""Keeps the sandbox alive for exec while exiting promptly when Iris stops it."""
DEFAULT_JOB_TTL = 6 * 60 * 60
RPC_PADDING_SECONDS = 60
# Grace between SIGTERM and SIGKILL when an in-container command timeout fires.
TIMEOUT_KILL_AFTER = 5.0
# Controller exec deadline beyond the command timeout: kill-after grace plus exec and RPC latency.
TIMEOUT_BACKSTOP = 30.0
TIMEOUT_POLL_INTERVAL = 0.05
SIGKILL_DRAIN_SECONDS = 5.0
TIMED_OUT_EXIT_CODE = 124
EXIT_STATUS_TERMINATOR = "END"
SESSION_PROBE_EXIT_CODE = 7
# How long ``close`` waits for admitted execs to end after it cancels the sandbox job.
CLOSE_DRAIN_SECONDS = 60
EXEC_SHED_BACKOFF = ExponentialBackoff(initial=0.5, maximum=10.0, factor=2.0)
# How much of each stuck exec's command ``close`` quotes when the drain times out.
STUCK_EXEC_PREVIEW_CHARS = 120

# ALLOW reaches public internet addresses only; neither mode reaches the cluster.
EGRESS_POLICIES = {
    NetworkPolicy.ALLOW: job_pb2.EGRESS_POLICY_INTERNET,
    NetworkPolicy.DENY: job_pb2.EGRESS_POLICY_NONE,
}


# lib/iris's ``BoundedThreadExecutor`` raises this before the exec handler runs when the controller's exec pool is
# full. Iris attaches no typed detail, so the text is matched exactly; a test pins it against the real executor.
EXEC_ADMISSION_REFUSED = "Blocking RPC capacity exhausted"


def _exec_was_refused(error: BaseException) -> bool:
    """The controller's exec pool refused the exec before its handler ran.

    Only this refusal is retried. Any other RESOURCE_EXHAUSTED may follow execution: the generated client also
    raises it for a reply larger than its configured read limit.
    """
    return (
        isinstance(error, ConnectError)
        and error.code == Code.RESOURCE_EXHAUSTED
        and error.message == EXEC_ADMISSION_REFUSED
    )


def _exec_timed_out(error: BaseException) -> bool:
    """The local client deadline or the worker's execution backstop expired."""
    if not isinstance(error, ConnectError):
        return False
    if error.code == Code.DEADLINE_EXCEEDED and isinstance(error.__cause__, TimeoutError):
        return True
    details = extract_error_details(error)
    return details is not None and details.exception_type == "subprocess.TimeoutExpired"


def _raise_if_unreachable(error: BaseException) -> None:
    """Report a controller that stayed unreachable through the Iris client's own retry as ``MachineUnavailable``."""
    if isinstance(error, MachineUnavailable):
        return
    if _never_connected(error):
        raise RequestNotSent(f"Iris request was never sent: {error}") from error
    if (isinstance(error, ConnectError) and error.code == Code.UNAVAILABLE) or isinstance(
        error, (ConnectionError, httpx.ConnectError)
    ):
        raise MachineUnavailable(f"Iris controller unavailable: {error}") from error


def _never_connected(error: BaseException) -> bool:
    """The request failed to open a connection, so the controller never received it."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, (httpx.ConnectError, ConnectionRefusedError)):
            return True
        cause = cause.__cause__
    return False


# The Kubernetes client parses the exec status channel as an integer; the controller reports a failure
# there as exit code 1 with this ValueError text, so the command's own outcome is unknown.
UNKNOWN_EXEC_STATUS = "invalid literal for int()"
_UNKNOWN_EXEC_STATUS_PREFIX = UNKNOWN_EXEC_STATUS + " with base 10: "
# Container runtime errors on an exec into a sandbox that is gone, even while its task still reads RUNNING.
DEAD_CONTAINER_MARKERS = (
    "error executing command in container",
    "cannot exec in a",
    "not running",
    "container not found",
)
DEAD_CONTAINER_POD = re.compile(r" has no live container \(pod [^)]*: (?:Succeeded|Failed|missing)\)")
# The Kubernetes client raises this when the exec websocket upgrade gets no reply. The client sends the command in
# the upgrade request, so the command may have run.
EXEC_SETUP_FAILURE = "'NoneType' object has no attribute 'decode'"
EXEC_CONNECTION_LOST = "Connection to remote host was lost."
PARENT_TERMINATED = re.compile(r"Cannot submit job: parent job .+ has terminated \(state=JOB_STATE_\w+\)")
INACTIVE_SUBMITTER = re.compile(r"(?:task token job|attempt) \S+ is not active")


def _exec_status_detail(status: str) -> str:
    """The cause quoted in an unknown-status error; the controller may truncate it mid-quote."""
    quoted = status.removeprefix(_UNKNOWN_EXEC_STATUS_PREFIX)
    if quoted == status:
        return status
    try:
        decoded = ast.literal_eval(quoted)
    except (ValueError, SyntaxError):
        return quoted[1:] if quoted[:1] in ("'", '"') else quoted
    return decoded if isinstance(decoded, str) else quoted


def _command_failure(response: controller_pb2.Controller.ExecInContainerResponse) -> str | None:
    """Why an exec reply carries no exit status of the command, or ``None`` when it does."""
    lines = (response.error or (response.stderr if response.exit_code else "")).splitlines()
    if lines and lines[-1].startswith(UNKNOWN_EXEC_STATUS):
        return _exec_status_detail(lines[-1])
    return response.error or None


def _container_gone(error: str) -> bool:
    return DEAD_CONTAINER_POD.search(error) is not None or any(marker in error for marker in DEAD_CONTAINER_MARKERS)


# Starts a child command in a new session when ``setsid`` cannot preserve its exit status.
PYTHON_SESSION_LAUNCHER = (
    "import subprocess, sys; "
    "rc = subprocess.run(sys.argv[1:], start_new_session=True).returncode; "
    "sys.exit(128 - rc if rc < 0 else rc)"
)

# Static POSIX shell body for timed Iris commands. ``_timed_script`` prepends a short header of ``_sb_*``
# assignments and ``set -- <argv>`` so no values are interpolated into this script body.
TIMED_SUPERVISOR = r"""
_sb_group_alive() {
    if [ -r /proc/1/stat ]; then
        sh -c "$_sb_group_probe" shellbox-probe "$1"
        [ "$?" -ne "$_sb_absent_rc" ]
    else
        kill -0 -"$1" 2>/dev/null
    fi
}

_sb_wait_for_group_exit() {
    _i=0
    while [ "$_i" -lt "$2" ] && _sb_group_alive "$1"; do
        sleep "$_sb_poll"
        _i=$((_i + 1))
    done
}

_sb_start_timer() {
    (
        _done=0
        _spid=
        # The parent sends SIGTERM as soon as the command exits. If SIGTERM arrives before sleep starts
        # (or before _spid is set), _done=1 makes the subshell exit immediately instead of sleeping or
        # signaling a finished process group.
        trap '_done=1; if [ -n "$_spid" ]; then kill "$_spid" 2>/dev/null; exit 0; fi' TERM
        [ "$_done" = 1 ] && exit 0
        sleep "$_sb_limit" &
        _spid=$!
        [ "$_done" = 1 ] && { kill "$_spid" 2>/dev/null; exit 0; }
        wait "$_spid" 2>/dev/null || exit 1
        _spid=
        [ "$_done" = 0 ] || exit 0
        true > "$_sb_timed_out" || exit 1
        # Cold session startup can outlast a short command budget. The RPC backstop bounds this wait;
        # a failed launcher can still cancel the timer before it records a group.
        while [ "$_done" = 0 ] && [ ! -s "$_sb_pgid" ]; do
            sleep 0.02 || exit 1
        done
        # Once teardown starts, a racing normal exit must not interrupt it.
        trap ':' TERM
        [ "$_done" = 0 ] || exit 0
        read -r _g < "$_sb_pgid" 2>/dev/null && [ "$_g" -gt 1 ] 2>/dev/null || exit 1
        kill -TERM -"$_g" 2>/dev/null
        _sb_wait_for_group_exit "$_g" "$_sb_kill_ticks"
        if _sb_group_alive "$_g"; then
            kill -KILL -"$_g" 2>/dev/null
            _sb_wait_for_group_exit "$_g" "$_sb_drain_ticks"
        fi
    ) </dev/null >/dev/null 2>&1 &
    _sb_tpid=$!
}

_sb_run_in_session() {
    set -- sh -c "$_sb_session_entry" shellbox-pgid "$_sb_pgid" "$_sb_in" "$_sb_out" "$_sb_err" "$@"
    case "$_sb_session_mode" in
        wait)
            setsid -w -- "$@"
            ;;
        plain)
            setsid -- "$@"
            ;;
        python3)
            python3 -I -c "$_sb_python_launcher" "$@"
            ;;
    esac
}

_sb_report() {
    _sb_rc=$1
    if [ ! -s "$_sb_pgid" ]; then
        kill -TERM "$_sb_tpid" 2>/dev/null
        wait "$_sb_tpid" 2>/dev/null
        printf '%s\n' "$_sb_launch_failed_marker"
        exit "$_sb_rc"
    fi
    # First check avoids interrupting a timer that already fired and started tearing down the group.
    if [ ! -f "$_sb_timed_out" ]; then
        kill -TERM "$_sb_tpid" 2>/dev/null
        wait "$_sb_tpid" 2>/dev/null || exit 1
        # Second check catches a timer that woke and created $_sb_timed_out just before receiving SIGTERM.
        if [ ! -f "$_sb_timed_out" ]; then
            printf '%s %s %s\n' "$_sb_exited_marker" "$_sb_rc" "$_sb_exit_status_end"
            exit "$_sb_rc"
        fi
    fi
    wait "$_sb_tpid" 2>/dev/null || exit 1
    if read -r _sb_g < "$_sb_pgid" 2>/dev/null && [ "$_sb_g" -gt 1 ] 2>/dev/null && ! _sb_group_alive "$_sb_g"; then
        printf '%s\n' "$_sb_timed_out_marker"
    fi
    exit "$_sb_timeout_rc"
}

if ! { true > "$_sb_out" && true > "$_sb_err"; }; then
    printf '%s\n' "$_sb_launch_failed_marker"
    exit 1
fi
cd "$_sb_cwd" 2>> "$_sb_err" || { printf '%s 1 %s\n' "$_sb_exited_marker" "$_sb_exit_status_end"; exit 1; }
_sb_session_mode=
if command -v setsid >/dev/null 2>&1; then
    setsid -w -- sh -c 'exit "$1"' shellbox-probe "$_sb_probe_status" >/dev/null 2>&1
    if [ "$?" -eq "$_sb_probe_status" ]; then
        _sb_session_mode=wait
    else
        setsid -- sh -c 'exit "$1"' shellbox-probe "$_sb_probe_status" >/dev/null 2>&1
        [ "$?" -ne "$_sb_probe_status" ] || _sb_session_mode=plain
    fi
fi
if [ -z "$_sb_session_mode" ] && command -v python3 >/dev/null 2>&1 && python3 -I -c '' >/dev/null 2>&1; then
    _sb_session_mode=python3
fi
if [ -n "$_sb_session_mode" ]; then
    _sb_start_timer
    _sb_run_in_session "$@"
    _sb_report "$?"
else
    # No command has started. The caller can dispatch it with an unpadded client deadline.
    printf '%s\n' "$_sb_no_launcher_marker"
fi
"""


@dataclass(frozen=True, slots=True)
class _CommandExec:
    script: str
    direct_script: str
    stdin_path: str
    stdout_path: str
    stderr_path: str
    cleanup_paths: tuple[str, ...]
    exec_timeout: float | None
    exited_marker: str
    timed_out_marker: str
    launch_failed_marker: str
    no_launcher_marker: str


def _timed_script(
    *,
    exports: str,
    cwd: str,
    argv: tuple[str, ...],
    stdin_path: str | None,
    stdout_path: str,
    stderr_path: str,
    pgid_path: str,
    timed_out_path: str,
    timeout: float,
    kill_after: float,
    exited_marker: str,
    timed_out_marker: str,
    launch_failed_marker: str,
    no_launcher_marker: str,
) -> str:
    """Build guest timeout supervision and report the outcome via stdout markers.

    Without a session launcher, report that no command started so the caller can use a direct RPC deadline.

    Contract on exec stdout:
    - ``<exited_marker> <exit_code> END``: command finished with ``exit_code``,
      independent of any controller-substituted status if the exec deadline fires while closing.
    - ``<timed_out_marker>``: command exceeded ``timeout`` and no live process-group members remain;
      partial output is in ``stdout_path`` / ``stderr_path``.
    - ``<launch_failed_marker>``: capture setup or session launch failed before starting the command; caller raises
      ``GuestHelperFailed``.
    - ``<no_launcher_marker>``: no session launcher is available; no command has started.
    - No complete marker: completion or teardown could not be confirmed; caller closes the sandbox.
    """
    assignments = {
        "_sb_in": stdin_path if stdin_path is not None else "/dev/null",
        "_sb_out": stdout_path,
        "_sb_err": stderr_path,
        "_sb_pgid": pgid_path,
        "_sb_timed_out": timed_out_path,
        "_sb_cwd": cwd,
        "_sb_limit": format(Decimal(str(timeout)), "f"),
        "_sb_poll": f"{TIMEOUT_POLL_INTERVAL:g}",
        "_sb_kill_ticks": str(max(1, math.ceil(kill_after / TIMEOUT_POLL_INTERVAL))),
        "_sb_drain_ticks": str(max(1, math.ceil(SIGKILL_DRAIN_SECONDS / TIMEOUT_POLL_INTERVAL))),
        "_sb_exited_marker": exited_marker,
        "_sb_exit_status_end": EXIT_STATUS_TERMINATOR,
        "_sb_probe_status": str(SESSION_PROBE_EXIT_CODE),
        "_sb_timed_out_marker": timed_out_marker,
        "_sb_launch_failed_marker": launch_failed_marker,
        "_sb_no_launcher_marker": no_launcher_marker,
        "_sb_session_entry": (
            'printf "%s\\n" "$$" > "$1" || exit 1\n'
            "_in=$2; _out=$3; _err=$4; shift 4; (\n"
            f"{exports}\n"
            '"$@"\n) < "$_in" > "$_out" 2> "$_err"'
        ),
        "_sb_group_probe": PROBE_PROCESS_GROUP_COMMAND,
        "_sb_absent_rc": str(PROCESS_GROUP_ABSENT_EXIT_CODE),
        "_sb_timeout_rc": str(TIMED_OUT_EXIT_CODE),
        "_sb_python_launcher": PYTHON_SESSION_LAUNCHER,
    }
    header = "\n".join(f"{name}={shlex.quote(value)}" for name, value in assignments.items())
    return "\n".join((header, f"set -- {shlex.join(argv)}", TIMED_SUPERVISOR))


def _build_command_exec(command: Command, spec_env: Mapping[str, str], workdir: str, run_id: str) -> _CommandExec:
    merged_env = {**spec_env, **command.env}
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) for key in merged_env):
        raise ValueError("Environment variable names must be shell identifiers")
    exports = "\n".join(f"export {key}={shlex.quote(value)}" for key, value in merged_env.items())
    prefix = f"/tmp/.shellbox-{run_id}"
    stdin_path, stdout_path, stderr_path, pgid_path, timed_out_path = (
        f"{prefix}-{part}" for part in ("in", "out", "err", "pgid", "timedout")
    )
    exited_marker = f"SHELLBOX_EXITED_{run_id}"
    timed_out_marker = f"SHELLBOX_TIMED_OUT_{run_id}"
    launch_failed_marker = f"SHELLBOX_LAUNCH_FAILED_{run_id}"
    no_launcher_marker = f"SHELLBOX_NO_LAUNCHER_{run_id}"
    cwd = command.cwd or workdir
    command_line = (
        f"{shlex.join(command.argv)} < {shlex.quote(stdin_path) if command.stdin else '/dev/null'} "
        f"> {shlex.quote(stdout_path)} 2> {shlex.quote(stderr_path)}"
    )
    if command.timeout is not None:
        direct_script = (
            f"cd {shlex.quote(cwd)} 2>> {shlex.quote(stderr_path)} || {{ "
            f"printf '%s 1 %s\\n' {exited_marker} {EXIT_STATUS_TERMINATOR}; exit 1; }}\n"
            f"(\n{exports}\n{command_line}\n)\n_sb_rc=$?\n"
            f"printf '%s %s %s\\n' {exited_marker} \"$_sb_rc\" {EXIT_STATUS_TERMINATOR}\n"
            'exit "$_sb_rc"'
        )
        script = _timed_script(
            exports=exports,
            cwd=cwd,
            argv=command.argv,
            stdin_path=stdin_path if command.stdin else None,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            pgid_path=pgid_path,
            timed_out_path=timed_out_path,
            timeout=command.timeout,
            kill_after=TIMEOUT_KILL_AFTER,
            exited_marker=exited_marker,
            timed_out_marker=timed_out_marker,
            launch_failed_marker=launch_failed_marker,
            no_launcher_marker=no_launcher_marker,
        )
        exec_timeout: float | None = command.timeout + TIMEOUT_BACKSTOP
        cleanup_paths = (stdin_path, stdout_path, stderr_path, pgid_path, timed_out_path)
    else:
        direct_script = f"{exports}\ncd {shlex.quote(cwd)} || exit 1\n{command_line}"
        script = direct_script
        exec_timeout = None
        cleanup_paths = (stdin_path, stdout_path, stderr_path)
    return _CommandExec(
        script=script,
        direct_script=direct_script,
        stdin_path=stdin_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        cleanup_paths=cleanup_paths,
        exec_timeout=exec_timeout,
        exited_marker=exited_marker,
        timed_out_marker=timed_out_marker,
        launch_failed_marker=launch_failed_marker,
        no_launcher_marker=no_launcher_marker,
    )


def _classify_timed_outcome(
    response: controller_pb2.Controller.ExecInContainerResponse,
    spec: _CommandExec,
) -> tuple[ExitReason, int | None] | None:
    """Classify a timed exec response from its per-run stdout markers.

    Returns ``(ExitReason.EXITED, exit_code)`` or ``(ExitReason.TIMED_OUT, None)`` when the
    sandbox can stay open, ``None`` when no complete outcome marker is present (caller must
    close the sandbox), or raises ``GuestHelperFailed`` when the session launcher failed
    before starting the command.
    """
    stdout_lines = response.stdout.splitlines()
    if spec.launch_failed_marker in stdout_lines:
        raise GuestHelperFailed(f"Iris command supervisor failed ({response.exit_code}): {response.stderr.strip()}")
    if spec.timed_out_marker in stdout_lines:
        return ExitReason.TIMED_OUT, None
    exited_prefix = f"{spec.exited_marker} "
    exited_suffix = f" {EXIT_STATUS_TERMINATOR}"
    for line in stdout_lines:
        if line.startswith(exited_prefix) and line.endswith(exited_suffix):
            code_text = line[len(exited_prefix) : -len(exited_suffix)]
            if code_text.isdigit():
                return ExitReason.EXITED, int(code_text)
    return None


# IrisMachine retains the baseline between resets. Space-delimited records encode
# process identities and top-level paths so arbitrary guest filenames cannot split records.
RESET = r"""
set -eu
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
cd /
baseline=$1
proc=$3
fs_root=$4
workdir=$fs_root$2
vanished=1
[ -r "$proc/1/stat" ]
set -- "$fs_root"/app "$fs_root"/workspace "$fs_root"/tests "$fs_root"/tmp "$workdir"

# A vanished process is harmless. An unreadable or malformed identity aborts reset.
read_stat() {
    record=$(cat "$1/stat" 2>/dev/null) || {
        if [ -e "$1/stat" ]; then return 2; fi
        return "$vanished"
    }
    # Drop the command name, which may itself contain parentheses and spaces.
    fields=${record##*) }
    set -f
    set -- $fields
    set +f
    [ "$#" -ge 20 ] || return 2
    parent=$2
    shift 19
    started=$1
    case "$parent:$started" in *[!0-9:]*|:*) return 2;; esac
}

root_key() {
    printf '%s' "$1" | base64 -w 0
}

root_attributes() {
    stat -c '%a:%u:%g' -- "$1"
}

saved_root_attributes() {
    for record in $baseline; do
        case "$record" in
            "m:$1:"*) printf '%s\n' "${record#*"m:$1:"}"; return 0;;
        esac
    done
    return 1
}

clear_root() {
    if [ ! -d "$1" ] || [ -L "$1" ]; then
        rm -f -- "$1"
        return
    fi
    for entry in "$1"/* "$1"/.[!.]* "$1"/..?*; do
        case "$entry" in "$fs_root"/tmp/.shellbox*) continue;; esac
        rm -rf -- "$entry"
    done
}

capture_baseline=
if [ -z "$baseline" ]; then
    capture_baseline=1
    for path in "$proc"/[0-9]*; do
        if read_stat "$path"; then
            baseline="$baseline p:${path##*/}:$started"
        else
            [ "$?" -eq "$vanished" ] || exit 1
        fi
    done
    for path in "$@"; do
        key=$(root_key "$path")
        baseline="$baseline r:$key"
        if [ -d "$path" ] && [ ! -L "$path" ]; then
            attributes=$(root_attributes "$path")
            baseline="$baseline m:$key:$attributes"
        fi
    done
fi

ancestors=" "
pid=$$
while [ "$pid" -gt 0 ]; do
    case "$ancestors" in *" $pid "*) break;; esac
    ancestors="$ancestors$pid "
    if read_stat "$proc/$pid"; then
        pid=$parent
    else
        [ "$?" -eq "$vanished" ] || exit 1
        break
    fi
done

for path in "$proc"/[0-9]*; do
    pid=${path##*/}
    case "$ancestors" in *" $pid "*) continue;; esac
    if read_stat "$path"; then
        case " $baseline " in *" p:$pid:$started "*) continue;; esac
        previous_start=$started
        if ! kill -KILL "$pid" 2>/dev/null; then
            if read_stat "$path"; then
                [ "$started" != "$previous_start" ] || exit 1
            else
                [ "$?" -eq "$vanished" ] || exit 1
            fi
        fi
    else
        [ "$?" -eq "$vanished" ] || exit 1
    fi
done

for path in "$fs_root"/* "$fs_root"/.[!.]* "$fs_root"/..?*; do
    [ -e "$path" ] || [ -L "$path" ] || continue
    key=$(root_key "$path")
    case " $baseline " in *" r:$key "*) continue;; esac
    if [ -n "$capture_baseline" ]; then
        baseline="$baseline r:$key"
    else
        clear_root "$path"
    fi
done

# Clean parent roots first so a nested workdir can be recreated afterwards.
for path in "$@"; do
    clear_root "$path"
    mkdir -p -- "$path"
    key=$(root_key "$path")
    attributes=$(root_attributes "$path")
    if saved=$(saved_root_attributes "$key"); then
        if [ "$attributes" != "$saved" ]; then
            if [ "${attributes#*:}" != "${saved#*:}" ]; then
                chown "${saved#*:}" -- "$path"
            fi
            # An explicit numeric mode clears any added special bits.
            chmod "00${saved%%:*}" -- "$path"
        fi
    else
        [ -n "$capture_baseline" ] || exit 1
        baseline="$baseline m:$key:$attributes"
    fi
done
printf '%s\n' "$baseline"
"""


@dataclass(frozen=True)
class ExecOutput:
    """The completed command's exit code and text output from one Iris container exec."""

    exit_code: int
    stdout: str
    stderr: str


class IrisMachine(Machine):
    """One Iris task container; file transfer uses bounded base64 exec calls."""

    def __init__(
        self,
        endpoint: ControllerEndpoint,
        client: IrisClient,
        rpc: ControllerServiceClientSync,
        job: Job,
        task: Task,
        spec: MachineSpec,
    ):
        self.endpoint = endpoint
        self.client = client
        self.rpc = rpc
        self.job = job
        self.task = task
        self.spec = spec
        self._reset_baseline = ""
        self._closed = False
        self._container_user: tuple[str, str] | None = None
        # Guards ``_closed`` and ``_in_flight`` so ``close`` cannot interleave with an exec attempt's
        # check-then-send; it can only wait for attempts that already passed the check.
        self._admission = threading.Condition()
        self._in_flight: dict[str, list[str]] = {}

    def _send(
        self, argv: list[str], timeout: float | None, *, rpc_timeout: float | None = None
    ) -> controller_pb2.Controller.ExecInContainerResponse:
        """Send one exec with a fresh RPC deadline per attempt; admission backoff spends no command budget."""
        seconds = math.ceil(timeout) if timeout is not None else -1
        request = controller_pb2.Controller.ExecInContainerRequest(
            task_id=self.task.task_id.to_wire(), command=argv, timeout_seconds=seconds
        )
        timeout_ms = (seconds + RPC_PADDING_SECONDS) * 1000 if seconds >= 0 else DEFAULT_JOB_TTL * 1000
        if rpc_timeout is not None:
            timeout_ms = math.ceil(rpc_timeout * 1000)

        def attempt() -> controller_pb2.Controller.ExecInContainerResponse:
            # Closing the machine must prevent a later retry from admitting another exec.
            with self._admission:
                if self._closed:
                    raise MachineTerminated("Machine is closed")
                attempt_id = uuid.uuid4().hex
                self._in_flight[attempt_id] = argv
            try:
                return self.rpc.exec_in_container(request, timeout_ms=timeout_ms)
            finally:
                with self._admission:
                    del self._in_flight[attempt_id]
                    self._admission.notify_all()

        return retry_with_backoff(
            attempt,
            retryable=_exec_was_refused,
            max_attempts=DEFAULT_RETRY_MAX_ATTEMPTS,
            max_elapsed=DEFAULT_RETRY_MAX_ELAPSED,
            backoff=EXEC_SHED_BACKOFF,
            operation=f"Iris exec in {self.task.task_id}",
        )

    def _exec_sync(self, argv: list[str], timeout: float | None = None) -> ExecOutput:
        """Run a helper exec; ``run`` classifies its own command's exec separately."""
        try:
            response = self._send(argv, timeout)
        except Exception as error:
            _raise_if_unreachable(error)
            if isinstance(error, ConnectError):
                self._raise_if_terminated(error)
            raise
        # The controller appends task and attempt state to Kubernetes backend errors.
        transport_error = response.error.partition("; task state ")[0]
        if transport_error == EXEC_SETUP_FAILURE:
            raise ExecSetupFailed(f"Iris exec failed: {response.error}")
        if transport_error == EXEC_CONNECTION_LOST:
            raise self._unattributed_outcome(response.error, container_gone=False)
        lines = (response.error or (response.stderr if response.exit_code else "")).splitlines()
        if lines and lines[-1].startswith(UNKNOWN_EXEC_STATUS):
            detail = _exec_status_detail(lines[-1])
            error = RuntimeError(f"Iris exec failed: {detail}")
            if detail.startswith("Internal error occurred"):
                raise MachineUnavailable(str(error)) from error
            raise error
        if response.error:
            error = RuntimeError(f"Iris exec failed: {response.error}")
            self._raise_if_terminated(error)
            if _container_gone(response.error):
                raise MachineTerminated(str(error)) from error
            raise error
        return ExecOutput(exit_code=response.exit_code, stdout=response.stdout, stderr=response.stderr)

    def _termination(self, cause: object) -> MachineTerminated | None:
        """The error for a sandbox task that is no longer running, or ``None`` while it runs."""
        status = self.task.status()
        if status.state == TaskState.RUNNING:
            return None
        detail = str(status.error_message or cause)
        kind = MachineTerminated
        if "oomkilled" in detail.lower():
            kind = MachineResourceExhausted
            detail += f" (memory request: {self.spec.memory_mb or DEFAULT_MEMORY_MB} MiB)"
        return kind(f"Iris sandbox task {self.task.task_id} is {status.state}: {detail}")

    def _raise_if_terminated(self, cause: Exception) -> None:
        """Raise ``MachineTerminated`` from ``cause`` when the sandbox task is no longer running."""
        try:
            termination = self._termination(cause)
        except Exception as error:
            _raise_if_unreachable(error)
            raise
        if termination is not None:
            raise termination from cause

    def _unattributed_outcome(self, failure: str, container_gone: bool) -> MachineTerminated | CommandOutcomeUnknown:
        """The outcome of a command whose exec was attempted but returned no exit status. Never raises.

        The command may have run, so no outcome is retried on this machine. The status lookup can only report the
        machine gone, so a dead sandbox restarts as terminated, or holds when OOM-killed; its own failure is detail.
        """
        try:
            termination = self._termination(failure)
        except Exception as error:
            termination, failure = None, f"{failure} (sandbox status lookup failed: {error!r})"
        if termination is not None:
            return termination
        if container_gone:
            return MachineTerminated(f"Iris exec failed: {failure}")
        return CommandOutcomeUnknown(f"The command may have run; its result was lost: {failure}")

    async def _script(self, script: str, timeout: float | None = None) -> ExecOutput:
        return await asyncio.to_thread(self._exec_sync, ["sh", "-c", script], timeout)

    async def _checked(self, script: str) -> str:
        response = await self._script(script)
        if response.exit_code:
            raise GuestHelperFailed(f"Iris command failed ({response.exit_code}): {response.stderr or response.stdout}")
        return response.stdout

    async def _path_checked(self, script: str, path: str) -> str:
        """Run a file transfer script on a caller-chosen ``path``.

        A classified path fault raises ``GuestPathError``; any other failure is the guest helpers'.
        """
        response = await self._script(f"LC_ALL=C; p={shlex.quote(path)}; {script}")
        check_guest_file(response.exit_code, response.stderr or response.stdout, path)
        return response.stdout

    async def _upload_bytes(self, data: bytes, target: str, *, caller_path: bool = False) -> None:
        quoted = shlex.quote(target)
        if caller_path:
            await self._path_checked(TRUNCATE_FILE, target)
        else:
            await self._checked(f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))} && : > {quoted}")
        for offset in range(0, len(data), TRANSFER_CHUNK_BYTES):
            encoded = base64.b64encode(data[offset : offset + TRANSFER_CHUNK_BYTES]).decode("ascii")
            await self._checked(f"printf '%s' {encoded} | base64 -d >> {quoted}")

    async def _download_bytes(
        self, source: str, limit: int | None = None, *, classify_path_errors: bool = False
    ) -> tuple[bytes, bool]:
        quoted = shlex.quote(source)
        measured = (
            self._path_checked(READ_FILE_SIZE, source) if classify_path_errors else self._checked(f"wc -c < {quoted}")
        )
        size = int((await measured).strip())
        count = size if limit is None else min(size, limit)
        chunks = []
        for offset in range(0, count, TRANSFER_CHUNK_BYTES):
            length = min(TRANSFER_CHUNK_BYTES, count - offset)
            encoded = await self._checked(f"tail -c +{offset + 1} {quoted} | head -c {length} | base64")
            chunks.append(base64.b64decode(encoded))
            if len(chunks[-1]) != length:
                # The pipeline reports only its encoder's status; a file that vanished reads as a short chunk.
                if classify_path_errors:
                    await self._path_checked(READ_FILE_SIZE, source)
                raise GuestHelperFailed(f"Read {len(chunks[-1])} of {length} bytes at offset {offset} of {source}")
        return b"".join(chunks), size > count

    async def _user_identity(self) -> tuple[str, str]:
        """The ``(uid, name)`` the container runs commands as; Iris exec cannot switch users."""
        if self._container_user is None:
            uid, name = (await self._checked("id -u && id -un")).split()
            self._container_user = (uid, name)
        return self._container_user

    async def open_process_scope(self) -> ProcessScope:
        raise UnsupportedMachineSpec("Iris does not provide confirmed scoped descendant teardown")

    async def _close_preserving_outcome(self, outcome: BaseException | None = None) -> None:
        """Close after an interruption without replacing its classified result or exception."""
        try:
            await self.close()
        except Exception as cleanup_error:
            if outcome is None:
                logger.warning("Could not close Iris sandbox after command interruption", exc_info=True)
            else:
                outcome.add_note(f"Sandbox cleanup failed: {cleanup_error}")

    async def run(self, command: Command) -> Result:
        if self._closed:
            raise MachineTerminated("Machine is closed")
        if command.user is not None and command.user not in await self._user_identity():
            uid, name = await self._user_identity()
            raise UnsupportedMachineSpec(
                f"Iris runs every command as the container user {name} ({uid}); cannot run as {command.user}"
            )
        if not command.argv:
            raise ValueError("Command argv is empty")
        if command.output_limit_bytes < 0:
            raise ValueError("Output limit must be nonnegative")
        if command.timeout is not None:
            if not math.isfinite(command.timeout):
                raise ValueError("Command timeout must be finite")
            if command.timeout <= 0:
                return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        command_exec = _build_command_exec(command, self.spec.env, self.spec.workdir, uuid.uuid4().hex)
        if command.stdin:
            await self._upload_bytes(command.stdin, command_exec.stdin_path)
        # The command may be retried on this machine only when it was positively never sent: the connection was
        # refused before any request bytes were written, or the exec pool refused admission before its handler ran.
        #   dispatch  never connected, or admission refused  -> MachineUnavailable (retry)
        #             machine closed before admitting it     -> MachineTerminated
        #             backstop deadline                      -> TIMED_OUT, machine closed
        #             any other error                        -> unattributed outcome
        #   decide    reply without the command's exit status, including the WebSocket setup-failure text,
        #             which the Kubernetes client reports after an exec whose upgrade reply was lost
        #                                                    -> unattributed outcome
        #             missing outcome marker                 -> unattributed outcome, machine closed
        #             confirmed in-container timeout         -> TIMED_OUT, partial output captured, machine kept open
        #   capture   guest helper failed or sandbox gone    -> GuestHelperFailed / MachineTerminated
        #             missing capture or other error        -> CommandOutcomeUnknown
        #   cleanup   any error or nonzero exit              -> logged; outcome unchanged
        # An unattributed outcome is CommandOutcomeUnknown, or MachineTerminated once the sandbox is gone.
        try:
            try:
                # An exec without a positive deadline falls back to the controller's short Kubernetes default.
                response = await asyncio.to_thread(
                    self._send, ["sh", "-c", command_exec.script], command_exec.exec_timeout
                )
                if (
                    command.timeout is not None
                    and command_exec.no_launcher_marker in response.stdout.splitlines()
                    and _command_failure(response) is None
                ):
                    response = await asyncio.to_thread(
                        self._send,
                        ["sh", "-c", command_exec.direct_script],
                        command.timeout + RPC_PADDING_SECONDS,
                        rpc_timeout=command.timeout,
                    )
            except MachineTerminated:
                raise  # The machine closed before admitting the exec.
            except Exception as error:
                if _exec_was_refused(error) or _never_connected(error):
                    raise MachineUnavailable(f"Iris exec was never sent: {error}") from error
                if command.timeout is not None and _exec_timed_out(error):
                    await self._close_preserving_outcome()
                    return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
                interrupted = await asyncio.to_thread(self._unattributed_outcome, repr(error), False)
                if isinstance(error, ConnectError) and error.code == Code.DEADLINE_EXCEEDED:
                    await self._close_preserving_outcome(interrupted)
                raise interrupted from error
            if (failure := _command_failure(response)) is not None:
                gone = _container_gone(response.error)
                raise await asyncio.to_thread(self._unattributed_outcome, failure, gone)
            outcome = ExitReason.EXITED
            exit_code: int | None = response.exit_code
            if command.timeout is not None:
                classified = _classify_timed_outcome(response, command_exec)
                if classified is None:
                    interrupted = await asyncio.to_thread(
                        self._unattributed_outcome,
                        f"exec ended without outcome marker (exit {response.exit_code})",
                        False,
                    )
                    await self._close_preserving_outcome(interrupted)
                    raise interrupted
                outcome, exit_code = classified
            try:
                stdout, stdout_truncated = await self._download_bytes(
                    command_exec.stdout_path, command.output_limit_bytes, classify_path_errors=True
                )
                stderr, stderr_truncated = await self._download_bytes(
                    command_exec.stderr_path, command.output_limit_bytes, classify_path_errors=True
                )
            except GuestPathError as error:
                if error.errno == errno.ENOENT:
                    raise CommandOutcomeUnknown("The command ran; its output capture is missing") from error
                raise GuestHelperFailed(f"Cannot read the command output capture: {error}") from error
            except (GuestHelperFailed, MachineTerminated):
                raise  # Known outcomes: a broken guest helper holds, and a dead or OOM-killed sandbox keeps its kind.
            except Exception as error:
                raise CommandOutcomeUnknown(f"The command ran; its output was lost: {error!r}") from error
            return Result(exit_code, stdout, stderr, stdout_truncated, stderr_truncated, outcome)
        except asyncio.CancelledError as cancelled:
            await self._close_preserving_outcome(cancelled)
            raise
        finally:
            if not self._closed:
                paths = shlex.join(command_exec.cleanup_paths)
                try:
                    removed = await self._script(f"rm -f {paths}")
                except Exception as error:
                    logger.warning("Could not remove Iris command capture files %s: %s", paths, error)
                else:
                    if removed.exit_code:
                        detail = f"(exit {removed.exit_code}): {removed.stderr or removed.stdout}"
                        logger.warning("Could not remove Iris command capture files %s %s", paths, detail)

    async def reset(self) -> bool:
        """Exclusively clear task roots and non-runtime processes; preserve mount points."""
        workdir = PurePosixPath(self.spec.workdir)
        if workdir.anchor != "/" or len(workdir.parts) < 2 or ".." in workdir.parts:
            raise MachineTerminated("Iris reset requires an absolute task workdir below the filesystem root")
        try:
            # Reset kills new sibling processes, including a command supervisor's timer.
            # Run this trusted helper with the RPC deadline instead of a guest timer.
            command = ["sh", "-c", RESET, "shellbox-reset", self._reset_baseline, str(workdir), "/proc", ""]
            try:
                result = await asyncio.to_thread(self._send, command, 30)
            except MachineTerminated:
                raise
            except Exception as error:
                if _exec_was_refused(error) or _never_connected(error):
                    raise MachineUnavailable(f"Iris reset was never sent: {error}") from error
                if _exec_timed_out(error):
                    raise MachineTerminated("Iris reset timed out") from error
                raise await asyncio.to_thread(self._unattributed_outcome, repr(error), False) from error
            if (failure := _command_failure(result)) is not None:
                gone = _container_gone(result.error)
                raise await asyncio.to_thread(self._unattributed_outcome, failure, gone)
            if result.exit_code != 0:
                raise MachineTerminated(f"Iris reset failed: {result.stderr}")
            baseline = result.stdout.strip()
            if not baseline:
                raise MachineTerminated("Iris reset returned no baseline")
            self._reset_baseline = baseline
        except BaseException:
            await self.close()
            raise
        return True

    async def upload_resource(self, resource: TaskResource) -> None:
        if resource.mtime_ns is None:
            await super().upload_resource(resource)
        else:
            await upload_resource_archive(self, resource)

    async def upload(self, source: Path, target: str) -> None:
        if source.is_dir():
            with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
                with tarfile.open(archive.name, "w:gz") as tar:
                    tar.add(source, arcname=".")
                remote_archive = f"/tmp/.shellbox-{uuid.uuid4().hex}.tar.gz"
                await self._upload_bytes(Path(archive.name).read_bytes(), remote_archive)
            try:
                await self._checked(
                    f"mkdir -p {shlex.quote(target)} && tar xzf {shlex.quote(remote_archive)} -C {shlex.quote(target)}"
                )
            finally:
                await self._script(f"rm -f {shlex.quote(remote_archive)}")
            return
        await self._upload_bytes(source.read_bytes(), target, caller_path=True)
        mode = stat.S_IMODE(source.stat().st_mode)
        await self._checked(f"chmod {mode:o} -- {shlex.quote(target)}")

    async def download_file(self, source: str, target: Path) -> None:
        """Download one file; a directory raises ``GuestPathError`` with ``EISDIR`` before any transfer."""
        data, _ = await self._download_bytes(source, classify_path_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    async def _write_file(self, target: str, data: bytes) -> None:
        await self._upload_bytes(data, target, caller_path=True)

    async def download(self, source: str, target: Path) -> None:
        try:
            await self.download_file(source, target)
            return
        except GuestPathError as error:
            if error.errno != errno.EISDIR:
                raise
        remote_archive = f"/tmp/.shellbox-{uuid.uuid4().hex}.tar.gz"
        await self._checked(f"tar czf {shlex.quote(remote_archive)} -C {shlex.quote(source)} .")
        try:
            data, _ = await self._download_bytes(remote_archive)
            target.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
                Path(archive.name).write_bytes(data)
                with tarfile.open(archive.name, "r:gz") as tar:
                    tar.extractall(target, filter="data")
        finally:
            await self._script(f"rm -f {shlex.quote(remote_archive)}")

    def _drain_in_flight(self) -> None:
        with self._admission:
            if self._admission.wait_for(lambda: not self._in_flight, timeout=CLOSE_DRAIN_SECONDS):
                return
            stuck = [shlex.join(argv)[:STUCK_EXEC_PREVIEW_CHARS] for argv in self._in_flight.values()]
        raise RuntimeError(
            f"{len(stuck)} Iris exec(s) still in flight {CLOSE_DRAIN_SECONDS} s after terminating the sandbox: "
            + "; ".join(stuck)
        )

    async def close(self) -> None:
        with self._admission:
            if self._closed:
                return
            self._closed = True
        try:
            await asyncio.to_thread(self.job.cancel)
            # Terminating the task ends execs the controller already admitted and refuses later ones,
            # so attempts that passed the closed check return; once they have, none can start.
            await asyncio.to_thread(self._drain_in_flight)
        finally:
            try:
                await asyncio.to_thread(self.client.shutdown)
            finally:
                self.endpoint.close()


class IrisMachineFactory(MachineFactory):
    """Submit a CPU-only Iris SANDBOX job from a registry image.

    Secret references are resolved only at job submission. A factory configured
    with secrets must be reserved for trusted private grading, never actor jobs.
    """

    backend: Backend = Backend.IRIS

    def __init__(
        self,
        *,
        cluster: str | None = None,
        controller_url: str | None = None,
        scheduling_timeout: int = DEFAULT_SCHEDULING_TIMEOUT,
        job_ttl: int = DEFAULT_JOB_TTL,
        disk_mb: int = DEFAULT_DISK_MB,
        secret_env: Mapping[str, SecretSpec] | None = None,
    ):
        if cluster is not None and controller_url is not None:
            raise ValueError("Specify either an Iris cluster or a controller URL")
        self.cluster = cluster
        self.controller_url = controller_url
        self.scheduling_timeout = scheduling_timeout
        self.job_ttl = job_ttl
        self.disk_mb = disk_mb
        self.secret_env = dict(secret_env or {})

    def _check_spec(self, spec: MachineSpec) -> RegistryImage:
        if spec.gpus:
            raise UnsupportedMachineSpec("The Iris machine factory does not provide GPU allocation")
        if not isinstance(spec.source, RegistryImage):
            raise UnsupportedMachineSpec("Iris requires a registry image reference")
        return spec.source

    def matches(self, spec: MachineSpec) -> bool:
        try:
            source = self._check_spec(spec)
        except UnsupportedMachineSpec:
            return False
        return matches_execution_requirements(
            spec,
            capabilities=LINUX_PROCESS_CAPABILITIES & ~MachineCapability.PERSISTENT_PROCESS,
            image_reference=source.reference,
            backend=self.backend,
        )

    async def create(self, spec: MachineSpec) -> IrisMachine:
        machine = await asyncio.to_thread(self._submit_sync, spec, self._check_spec(spec))
        try:
            deadline = time.monotonic() + self.scheduling_timeout
            while time.monotonic() < deadline:
                try:
                    status = await asyncio.to_thread(machine.task.status)
                except ConnectError as error:
                    _raise_if_unreachable(error)
                    if error.code != Code.NOT_FOUND:
                        raise
                else:
                    if status.state == TaskState.RUNNING:
                        if spec.workdir:
                            created = await asyncio.to_thread(machine._exec_sync, ["mkdir", "-p", spec.workdir])
                            if created.exit_code:
                                raise RuntimeError(f"Failed to create Iris workdir {spec.workdir}: {created.stderr}")
                        else:
                            default = await asyncio.to_thread(machine._exec_sync, ["pwd", "-L"])
                            workdir = default.stdout.removesuffix("\n")
                            if default.exit_code or not PurePosixPath(workdir).is_absolute():
                                raise RuntimeError(f"Cannot resolve Iris image workdir: {default.stderr}")
                            machine.spec = replace(spec, workdir=workdir)
                        return machine
                    if status.state is TaskState.KILLED:
                        raise MachineCancelled(f"Iris sandbox task was killed before running: {status.error_message}")
                    if status.state not in (TaskState.PENDING, TaskState.BUILDING, TaskState.ASSIGNED):
                        raise MachineTerminated(f"Iris sandbox task failed before running: {status.error_message}")
                await asyncio.sleep(2)
            raise TimeoutError(f"Iris sandbox did not start within {self.scheduling_timeout} seconds")
        except BaseException as error:
            # A failed cancel must not hide why the sandbox never started.
            try:
                await machine.close()
            except Exception as cleanup_error:
                error.add_note(f"Sandbox cleanup failed: {cleanup_error}")
            raise

    def _endpoint(self) -> ControllerEndpoint:
        """The controller that runs the sandbox job.

        Without a cluster or controller URL, this is the controller of the Iris task the factory runs in,
        reached with that task's own token.
        """
        if self.cluster is not None or self.controller_url is not None:
            return connect_controller(cluster_name=self.cluster, controller_url=self.controller_url)
        task = get_job_info()
        if task is None or task.controller_address is None:
            raise MachineStartupRefused("Iris requires a controller URL or an active Iris job")
        return ControllerEndpoint(
            url=task.controller_address, credentials=task.credentials or ClientCredentials(), config=None
        )

    def _submit_sync(self, spec: MachineSpec, source: RegistryImage) -> IrisMachine:
        endpoint = self._endpoint()
        url, credentials = endpoint.url, endpoint.credentials
        client = None
        job = None
        try:
            client = IrisClient.remote(url, workspace=None, credentials=credentials)
            rpc = ControllerServiceClientSync(
                address=url,
                timeout_ms=RPC_PADDING_SECONDS * 1000,
                interceptors=credentials.interceptors() if credentials is not None else [],
                accept_compression=IRIS_RPC_COMPRESSIONS,
                send_compression=None,
            )
            job = client.submit(
                # Process 1 must exit on the stop signal, or a cancelled machine keeps its node
                # capacity for the whole termination grace period.
                entrypoint=Entrypoint.from_command("sh", "-c", IDLE_ENTRYPOINT),
                name=f"shellbox-{uuid.uuid4().hex}",
                environment=EnvironmentSpec(
                    setup_scripts=[],
                    env_vars={name: resolve_secret_spec(ref).value for name, ref in self.secret_env.items()},
                ),
                resources=ResourceSpec(
                    cpu=spec.cpus or 1,
                    memory=(spec.memory_mb or DEFAULT_MEMORY_MB) * 1024 * 1024,
                    disk=(spec.storage_mb or self.disk_mb) * 1024 * 1024,
                ),
                task_image=source.reference,
                container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
                egress_policy=EGRESS_POLICIES[spec.network],
                scheduling_timeout=Duration.from_seconds(self.scheduling_timeout),
                timeout=Duration.from_seconds(self.job_ttl),
                max_retries_failure=0,
                max_retries_preemption=0,
            )
            return IrisMachine(endpoint, client, rpc, job, job.task(0), spec)
        except BaseException as error:
            try:
                if job is not None:
                    job.cancel()
            finally:
                try:
                    if client is not None:
                        client.shutdown()
                finally:
                    endpoint.close()
            _raise_if_unreachable(error)
            if isinstance(error, ConnectError) and error.code == Code.ALREADY_EXISTS:
                raise MachineUnavailable("Iris sandbox name collision; retry with a fresh sandbox id") from error
            # Controller-owned text until Iris reports parent termination as a typed status.
            if (
                isinstance(error, ConnectError)
                and error.code == Code.FAILED_PRECONDITION
                and PARENT_TERMINATED.fullmatch(error.message)
            ):
                raise MachineCancelled("parent job terminated") from error
            if (
                isinstance(error, ConnectError)
                and error.code == Code.PERMISSION_DENIED
                and INACTIVE_SUBMITTER.fullmatch(error.message)
            ):
                raise MachineCancelled("parent job or task attempt is no longer active") from error
            raise
