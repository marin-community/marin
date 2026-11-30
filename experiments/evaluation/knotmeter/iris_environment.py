# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris environment for the frozen AgentX workload."""

from collections.abc import Sequence
from pathlib import Path

from iris.cluster.setup_scripts import cuda_toolchain_setup_script, default_setup_script, wants_gpu_extra
from iris.cluster.types import EnvironmentSpec


def agentx_environment(*, extras: Sequence[str] = ()) -> EnvironmentSpec:
    """Provision the Marin workspace and AgentX venv for an Iris job."""
    scripts = [default_setup_script(extras=extras, python_version="3.12")]
    if wants_gpu_extra(extras):
        scripts.append(cuda_toolchain_setup_script())
    scripts.append(Path(__file__).with_name("setup-agentx.sh").read_text())
    return EnvironmentSpec(extras=extras, setup_scripts=scripts)
