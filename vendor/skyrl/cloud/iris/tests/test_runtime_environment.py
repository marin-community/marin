# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess

import pytest

from cloud.iris.runtime_environment import local_sandbox_preflight_script


@pytest.mark.parametrize("missing", [None, "bwrap", "skopeo", "umoci"])
def test_local_preflight_rejects_incomplete_image_before_the_driver(tmp_path, missing):
    for tool in ("bwrap", "skopeo", "umoci"):
        if tool != missing:
            executable = tmp_path / tool
            executable.write_text("#!/bin/sh\nexit 0\n")
            executable.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-c", local_sandbox_preflight_script() + "printf driver-started"],
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    if missing is None:
        assert result.returncode == 0
        assert result.stdout == "driver-started"
    else:
        assert result.returncode == 1
        assert "driver-started" not in result.stdout
        assert f"missing {missing} in the task image" in result.stderr
