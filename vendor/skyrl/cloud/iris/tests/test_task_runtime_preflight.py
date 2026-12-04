# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cloud.iris import task_runtime
from cloud.iris.task_runtime import LOCAL_SANDBOX_TOOLS
from cloud.iris.tests.launch_config_fixtures import raw_launch_config


@pytest.mark.parametrize("missing_tool", LOCAL_SANDBOX_TOOLS)
def test_node_startup_reports_missing_local_sandbox_tool(tmp_path, monkeypatch, missing_tool):
    document = raw_launch_config()
    document["run"]["export_hf"] = False
    document["skyrl"]["environment"] = {"task_sessions": {"local": {}}}
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    document["inputs"]["model"] = {"uri": str(model_dir), "identity": "local-model", "local_path": str(model_dir)}
    config_path = tmp_path / "launch.yaml"
    OmegaConf.save(OmegaConf.create(document), config_path)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in LOCAL_SANDBOX_TOOLS:
        if tool != missing_tool:
            executable = bin_dir / tool
            executable.write_text("#!/bin/sh\nexit 0\n")
            executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr(sys, "argv", ["task_runtime.py", "--config", str(config_path), "--environment-prepared"])

    run_subprocess = task_runtime.subprocess.run

    def fail_if_ray_starts(command, **kwargs):
        if Path(command[0]).name == "ray" and command[1] == "start":
            pytest.fail("The node attempted to start Ray with an incomplete LOCAL sandbox toolchain")
        return run_subprocess(command, **kwargs)

    monkeypatch.setattr(task_runtime.subprocess, "run", fail_if_ray_starts)
    with pytest.raises(SystemExit, match=missing_tool):
        task_runtime.main()
