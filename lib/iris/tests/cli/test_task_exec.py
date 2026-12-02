# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from iris.cli.task import task_exec
from iris.rpc import controller_pb2
from pyqwest import SyncClient
from rigging.timing import Duration


@pytest.mark.parametrize(
    ("timeout_seconds", "command_timeout", "response_delay"),
    [(None, 60, 65), (300, 300, 305), (0, 0, 65), (-1, -1, 905)],
)
def test_task_exec_waits_for_command_result(monkeypatch, timeout_seconds, command_timeout, response_delay):
    received_timeouts = []

    def post(_self, *, headers, content, timeout, **_):
        request = controller_pb2.Controller.ExecInContainerRequest.FromString(content)
        received_timeouts.append(request.timeout_seconds)
        transport_timeout = Duration.from_seconds(timeout)
        wire_timeout = Duration.from_ms(int(headers["Connect-Timeout-Ms"]))
        if min(transport_timeout, wire_timeout) <= Duration.from_seconds(response_delay):
            raise TimeoutError
        response = controller_pb2.Controller.ExecInContainerResponse(
            stdout="probe output\n", stderr="probe diagnostic\n", exit_code=7
        )
        return SimpleNamespace(
            status=200, headers={"content-type": "application/proto"}, content=response.SerializeToString()
        )

    monkeypatch.setattr(SyncClient, "post", post)
    args = ["/user/job/0"]
    if timeout_seconds is not None:
        args += ["--timeout", str(timeout_seconds)]
    result = CliRunner().invoke(
        task_exec,
        [*args, "--", "echo", "probe"],
        obj={"controller_url": "http://controller.invalid"},
    )

    assert result.exit_code == 7, result.exception
    assert result.stdout == "probe output\n"
    assert result.stderr == "probe diagnostic\n"
    assert received_timeouts == [command_timeout]
