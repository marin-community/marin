# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Forked grading results, failures and deadline kills."""

import os
import signal
import subprocess
import threading
import time

import pytest
from verifyit.execution.fork_server import DeadlineExceeded, ForkFailure, call_forked
from verifyit.grade import InvalidTask
from verifyit.test_support import grading_with_child


@pytest.fixture
def receipt(tmp_path):
    path = tmp_path / "child.pid"
    try:
        yield path
    finally:
        if path.exists():
            try:
                os.kill(int(path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def assert_stopped(pid: int) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if not state or state.startswith("Z"):
            return
        threading.Event().wait(0.01)
    raise AssertionError(f"grading descendant {pid} survived")


def test_forked_call_returns_the_result(receipt):
    assert call_forked(grading_with_child, str(receipt), "success", timeout=5, preload=()) == {"score": 0.5}


@pytest.mark.parametrize(
    "behavior, error",
    [("invalid", InvalidTask), ("crash", ForkFailure), ("unserializable", ForkFailure)],
)
def test_forked_call_reports_failures(receipt, behavior, error):
    with pytest.raises(error):
        call_forked(grading_with_child, str(receipt), behavior, timeout=5, preload=())


def test_forked_call_past_its_deadline_kills_the_child_and_its_descendants(receipt):
    started = time.monotonic()
    with pytest.raises(DeadlineExceeded):
        call_forked(grading_with_child, str(receipt), "timeout", timeout=1, preload=())
    assert time.monotonic() - started < 5
    assert_stopped(int(receipt.read_text()))
