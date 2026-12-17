# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a code reply with the shipped LeetCode check() harness: 1 when every assertion passes.

``config.json`` carries the row's ``preamble`` (the source's own runtime environment, verbatim
native prompt code), ``entry_point``, ``test_source`` and the ``starter_code`` provenance. The
grader runs the candidate's last fenced block, or the full reply if there is no fence, in a
bounded child process. The parent evaluates the source's ``check()`` and its assertions, asking
the child only for each candidate call's result, so a verdict is never produced in the process
that runs candidate code. Results cross the boundary as plain data; a result object is rebuilt
with the grader's own type, which cannot supply the candidate's equality.

A source preamble or harness that cannot load exits nonzero: it is an infrastructure error.
A candidate that cannot load, raises, exits or times out scores 0, as does any error raised
while ``check()`` evaluates a candidate result.
"""

import json
import multiprocessing
import os
import secrets
import select
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from leetcode_harness import (
    CODE_BLOCK,
    HarnessConfig,
    HarnessDefect,
    decode_value,
    encode_value,
    rebuild_value,
)

TOTAL_TIMEOUT = 300.0
"""Seconds the parent may wait for candidate results in one graded reply."""
CALL_TIMEOUT = 30.0
"""Seconds one candidate call may take before the candidate is failed."""
MAX_MESSAGE_BYTES = 8 * 1024 * 1024
READ_CHUNK_BYTES = 65536


class CandidateFailure(Exception):
    """The candidate failed to load, raised, exited or timed out; the task scores zero."""


@dataclass(frozen=True)
class Reply:
    """One validated message from the child process."""

    ok: bool
    nonce: str | None = None
    result: Any = None
    error: str | None = None


def candidate_code(answer_text: str) -> str:
    """The candidate's last fenced block, or the whole reply when it carries no fence."""
    blocks = CODE_BLOCK.findall(answer_text)
    return blocks[-1] if blocks else answer_text


def _write(descriptor: int, message: dict[str, Any]) -> None:
    pending = memoryview((json.dumps(message) + "\n").encode())
    while pending:
        pending = pending[os.write(descriptor, pending) :]


def _read(descriptor: int, deadline: float | None, buffer: list[bytes]) -> Any:
    """Read one newline-delimited JSON message from ``descriptor``.

    ``deadline`` bounds the wait for a complete line, so a partial frame cannot block the grader.
    """
    while b"\n" not in buffer[0]:
        if deadline is None:
            readable, _, _ = select.select([descriptor], [], [])
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CandidateFailure("the candidate timed out")
            readable, _, _ = select.select([descriptor], [], [], remaining)
        if not readable:
            raise CandidateFailure("the candidate timed out")
        try:
            chunk = os.read(descriptor, READ_CHUNK_BYTES)
        except OSError as error:
            raise CandidateFailure(f"the candidate process exited: {error}") from None
        if not chunk:
            raise CandidateFailure("the candidate process exited")
        buffer[0] += chunk
        if len(buffer[0]) > MAX_MESSAGE_BYTES:
            raise CandidateFailure("the candidate process sent an oversized message")
    line, _, buffer[0] = buffer[0].partition(b"\n")
    try:
        return json.loads(line)
    except ValueError:
        raise CandidateFailure("the candidate process sent a malformed message") from None


def _close_other_descriptors(*keep: int) -> None:
    """Close inherited descriptors 3 and up, except ``keep``, so candidate code holds no grader pipe."""
    bound = min(os.sysconf("SC_OPEN_MAX"), 1 << 16)
    low = 3
    for descriptor in sorted(keep):
        if descriptor > low:
            os.closerange(low, descriptor)
        low = descriptor + 1
    os.closerange(low, bound)


def run_candidate(
    config: HarnessConfig, code: str, request_read: int, request_write: int, reply_read: int, reply_write: int
) -> None:
    """Execute the candidate in this child process and answer the parent's calls.

    The child never decides the reward: it reports each call's result, and any failure it reports
    makes the parent score the task zero.
    """
    os.close(request_write)
    os.close(reply_read)
    os.dup2(2, 1)  # Only the parent writes the reward to stdout.
    _close_other_descriptors(request_read, reply_write)
    try:
        namespace: dict[str, Any] = {}
        exec(config.preamble, namespace)
        classes = {name: value for name, value in namespace.items() if isinstance(value, type)}
        exec(code, namespace)
        candidate = eval(config.entry_point, namespace)
        if not callable(candidate):
            raise TypeError("the entry point is not callable")
    except BaseException:
        traceback.print_exc()
        _write(reply_write, {"ok": False, "error": "the candidate failed to load"})
        return
    _write(reply_write, {"ok": True})
    buffer = [b""]
    while True:
        try:
            request = _read(request_read, None, buffer)
        except (OSError, CandidateFailure):
            # A malformed or oversized request ends the child; the parent decides the reward.
            return
        if not isinstance(request, dict) or request.get("op") != "call":
            return
        try:
            result = candidate(
                *rebuild_value(request["args"], classes),
                **rebuild_value(request["kwargs"], classes),
            )
            reply = {"ok": True, "nonce": request["nonce"], "result": encode_value(result)}
        except BaseException as error:
            traceback.print_exc()
            reply = {"ok": False, "nonce": request["nonce"], "error": f"{type(error).__name__}: {error}"}
        try:
            _write(reply_write, reply)
        except (BrokenPipeError, OSError):
            return


class ChildHarness:
    """The candidate's process, and the pipes the grader's requests and replies cross."""

    def __init__(self, config: HarnessConfig, code: str) -> None:
        self._request_read, self._request_write = os.pipe()
        self._reply_read, self._reply_write = os.pipe()
        self._buffer = [b""]
        self._process = multiprocessing.get_context("fork").Process(
            target=run_candidate,
            args=(config, code, self._request_read, self._request_write, self._reply_read, self._reply_write),
        )
        try:
            self._process.start()
        except BaseException:
            for descriptor in (self._request_read, self._request_write, self._reply_read, self._reply_write):
                os.close(descriptor)
            raise
        os.close(self._request_read)
        os.close(self._reply_write)

    def __enter__(self) -> "ChildHarness":
        return self

    def __exit__(self, *_exception: object) -> None:
        # The child may already be gone; the reward it answered for is already decided.
        try:
            _write(self._request_write, {"op": "stop"})
        except OSError:
            pass
        os.close(self._request_write)
        os.close(self._reply_read)
        if self._process.is_alive():
            self._process.kill()
        self._process.join()

    def request(self, message: dict[str, Any]) -> None:
        _write(self._request_write, message)

    def reply(self, deadline: float) -> Reply:
        """Read one child reply, requiring its status and each present field's type."""
        message = _read(self._reply_read, deadline, self._buffer)
        if not isinstance(message, dict) or not isinstance(message.get("ok"), bool):
            raise CandidateFailure("the candidate process sent no result")
        if "nonce" in message and not isinstance(message["nonce"], str):
            raise CandidateFailure("the candidate process sent a malformed result")
        if "error" in message and not isinstance(message["error"], str):
            raise CandidateFailure("the candidate process sent a malformed result")
        return Reply(message["ok"], message.get("nonce"), message.get("result"), message.get("error"))


class RemoteCandidate:
    """The candidate as the parent's harness sees it: each call runs in the child process."""

    def __init__(self, harness: ChildHarness, deadline: float) -> None:
        self._harness = harness
        self._deadline = deadline

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        nonce = secrets.token_hex(16)
        self._harness.request(
            {"op": "call", "nonce": nonce, "args": encode_value(list(args)), "kwargs": encode_value(kwargs)}
        )
        reply = self._harness.reply(min(self._deadline, time.monotonic() + CALL_TIMEOUT))
        if reply.nonce != nonce:
            raise CandidateFailure("the candidate process sent an unsolicited result")
        if not reply.ok:
            raise CandidateFailure(reply.error or "the candidate call failed")
        try:
            return decode_value(reply.result)
        except ValueError as error:
            raise CandidateFailure(f"the candidate result cannot be rebuilt: {error}") from None


def _source_check(config: HarnessConfig, namespace: dict[str, Any]) -> Callable[..., Any]:
    """Load the source's ``check()`` in the grader's own namespace, or fail as an infrastructure error."""
    try:
        exec(config.test_source, namespace)
        check = namespace["check"]
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        raise HarnessDefect(f"the source test harness fails to execute: {error}") from None
    if not callable(check):
        raise HarnessDefect("the source harness defines no callable check(candidate)")
    return check


def grade_reply(config: HarnessConfig, answer: str) -> int:
    """Return 1 when the source's harness accepts the candidate, and 0 on any candidate failure.

    Raises:
        HarnessDefect: The source preamble or harness definition cannot load.
    """
    deadline = time.monotonic() + TOTAL_TIMEOUT
    namespace: dict[str, Any] = {}
    try:
        exec(config.preamble, namespace)
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        raise HarnessDefect(f"the source preamble fails to execute: {error}") from None
    check = _source_check(config, namespace)
    with ChildHarness(config, candidate_code(answer)) as harness:
        try:
            if not harness.reply(deadline).ok:
                return 0
            check(RemoteCandidate(harness, deadline))
        except HarnessDefect:
            raise
        except (Exception, SystemExit):
            traceback.print_exc()
            return 0
        return 1


def main(config_path: Path = Path("/tests/config.json"), answer_path: Path = Path("/app/answer.txt")) -> None:
    """Print the reward for a reply using the packaged harness configuration."""
    config = HarnessConfig.from_json(config_path.read_text())
    answer = answer_path.read_text()
    sys.stdout.flush()
    stdout = os.dup(1)
    os.dup2(2, 1)  # Source preamble output cannot corrupt the single reward line.
    try:
        reward = grade_reply(config, answer)
    finally:
        sys.stdout.flush()
        os.dup2(stdout, 1)
        os.close(stdout)
    print(reward)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
