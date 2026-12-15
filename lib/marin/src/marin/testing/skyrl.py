# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess

from marin.rl.skyrl import skyrl_cpu_command, skyrl_project_root


def run_skyrl_cpu_module(module: str, *arguments: str, timeout: int = 90) -> None:
    root = skyrl_project_root()
    subprocess.run(
        skyrl_cpu_command("python", "-m", module, *arguments, project_root=root),
        cwd=root,
        env=os.environ | {"PYTHONPATH": "skyrl-train:skyrl-gym"},
        check=True,
        timeout=timeout,
    )
