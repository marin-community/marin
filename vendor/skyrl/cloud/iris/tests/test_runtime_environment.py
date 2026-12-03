# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess

import pytest

from cloud.iris.runtime_environment import LOCAL_SANDBOX_TOOLS, local_sandbox_preflight_script

DRIVER_STARTED = "driver-started"


@pytest.mark.parametrize("missing", [None, *LOCAL_SANDBOX_TOOLS])
def test_local_preflight_rejects_incomplete_image_before_the_driver(tmp_path, missing):
    for tool in LOCAL_SANDBOX_TOOLS:
        if tool != missing:
            executable = tmp_path / tool
            executable.write_text("#!/bin/sh\nexit 0\n")
            executable.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-c", local_sandbox_preflight_script() + f"printf {DRIVER_STARTED}"],
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    if missing is None:
        assert result.returncode == 0
        assert result.stdout == DRIVER_STARTED
    else:
        assert result.returncode == 1
        assert DRIVER_STARTED not in result.stdout
