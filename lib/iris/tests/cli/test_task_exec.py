# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from iris.cli.task import task_exec
from iris.rpc import controller_pb2
from pyqwest import SyncClient


@pytest.mark.parametrize("timeout_seconds", [None, 300])
def test_task_exec_waits_for_command_result(monkeypatch, timeout_seconds):
    command_timeout = 60 if timeout_seconds is None else timeout_seconds
    received_timeouts = []

    def post(_self, *, url, headers, content, timeout):
        request = controller_pb2.Controller.ExecInContainerRequest.FromString(content)
        received_timeouts.append(request.timeout_seconds)
        # A command uses its full budget and takes a few more seconds to return through the controller.
        if min(timeout, int(headers["Connect-Timeout-Ms"]) / 1000) <= command_timeout + 5:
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
