# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit an SFT launcher command as a detached Iris CPU coordinator.

The coordinator re-runs the same launcher command without ``--detach``, so its step runner submits
the training and export children and waits for them on the cluster instead of on the launching
machine.
"""

import os
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

from fray.iris_backend import FrayIrisClient
from fray.types import Entrypoint, JobRequest, ResourceConfig, create_environment
from iris.cli.connect import open_iris_client
from levanter.infra.cli_helpers import get_git_commit
from marin.execution.remote import sanitize_job_name
from rigging.config_discovery import find_project_root

DETACH_FLAG = "--detach"
IRIS_HUB_CLUSTER_CONFIG = "lib/iris/config/marin.yaml"
COORDINATOR_CPU = 4
COORDINATOR_MEMORY = "16GB"
COORDINATOR_DISK = "64GB"
# Storage root, Hugging Face access and W&B settings the training and export children read.
FORWARDED_ENV = ("MARIN_PREFIX", "HF_TOKEN", "WANDB_API_KEY", "WANDB_ENTITY")


def _workspace() -> Path:
    workspace = find_project_root()
    if workspace is None:
        raise ValueError("--detach must run inside the Marin workspace")
    return workspace


def coordinator_request(module: str, argv: Sequence[str], *, cluster: str, name: str) -> JobRequest:
    """Build the coordinator job that re-runs ``python -m module argv`` on ``cluster`` without ``--detach``."""
    env = {key: os.environ[key] for key in FORWARDED_ENV if key in os.environ}
    # The Iris bundle carries no Git metadata; exports record this commit as their source revision.
    env["GIT_COMMIT"] = os.environ.get("GIT_COMMIT") or get_git_commit()
    return JobRequest(
        name=sanitize_job_name(f"sft-{name}-coordinator-{uuid.uuid4().hex[:8]}"),
        entrypoint=Entrypoint.from_binary("python", ["-m", module, *(arg for arg in argv if arg != DETACH_FLAG)]),
        resources=ResourceConfig.with_cpu(
            cpu=COORDINATOR_CPU, ram=COORDINATOR_MEMORY, disk=COORDINATOR_DISK, target_cluster=cluster
        ),
        environment=create_environment(workspace=str(_workspace()), env_vars=env, extras=["cpu"]),
    )


def submit_detached(*, cluster: str, name: str) -> str:
    """Submit the running launcher command as a coordinator on ``cluster`` and return its Iris job ID."""
    spec = sys.modules["__main__"].__spec__
    if spec is None or spec.name is None:
        raise ValueError("--detach requires running the launcher with python -m")
    request = coordinator_request(spec.name, sys.argv[1:], cluster=cluster, name=name)
    workspace = _workspace()
    with open_iris_client(config_file=workspace / IRIS_HUB_CLUSTER_CONFIG, workspace=workspace) as client:
        handle = FrayIrisClient.from_iris_client(client).submit(request, adopt_existing=False)
    return handle.job_id
