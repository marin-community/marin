#!/usr/bin/env python3
"""In-region single-task control diagnosis for Kimina on declarative Daytona."""

from __future__ import annotations

import asyncio
import json
import os
import time

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import NetworkPolicy
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.models import Controls

from experiments.post_training.atlas_v2.adapters.main_converter import TaskCompendiumControlExecutor
from experiments.post_training.atlas_v2.models import (
    ControlMode,
    TASKCOMPENDIUM_SPEC_KEY,
    TaskSpec,
    sha256_json,
)
from experiments.post_training.atlas_v2.stages.env_profiling import (
    ResourcePoint,
    SandboxRole,
    SandboxSizing,
    stamp_sandbox_sizing,
)
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN
from rigging.secrets import get_secret

REPO = "open-athena/seed155-project-numina-kimina-prover-promptset"
REVISION = "ffe8c036cd6a831c3787d0816ba844ab75fe6f17"


def main() -> None:
    path = hf_hub_download(repo_id=REPO, repo_type="dataset", filename="tasks.parquet", revision=REVISION)
    rows = next(pq.ParquetFile(path).iter_batches(batch_size=1)).to_pylist()
    document = rows[0][TASK_SPEC_COLUMN]
    tc = TaskCompendiumSpec.model_validate_json(document)
    task = TaskSpec(
        task_id=tc.id,
        prompt="",
        grader_type="unit_test",
        grader_config={TASKCOMPENDIUM_SPEC_KEY: tc.model_dump(mode="json")},
        intended_use="train",
        metadata={"source_id": "project-numina:Kimina-Prover-Promptset"},
    )
    sizing = SandboxSizing(
        resources=ResourcePoint(cpus=4, memory_mb=8192, storage_mb=10240),
        network=NetworkPolicy.DENY,
        offline_after_setup=False,
        startup_timeout=600.0,
        turn_timeout=600.0,
    )
    task = stamp_sandbox_sizing(task, {SandboxRole.AGENT: sizing, SandboxRole.GRADER: sizing})
    key = get_secret(ACCOUNT_KEY_ENVS[Account.DATA]) or os.environ.get(ACCOUNT_KEY_ENVS[Account.DATA], "")
    from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory

    daytona_factory = DaytonaMachineFactory(
        client_factory=DaytonaConnection(api_key=key).client_factory(),
        image_build=DaytonaImageBuild.DECLARATIVE,
    )

    def context() -> ShellboxContext:
        return ShellboxContext((ShellSimMachineFactory(), LocalMachineFactory(), daytona_factory))

    executor = TaskCompendiumControlExecutor(
        controls_by_source=None,
        open_machines=context,
        judge_connection=None,
    )
    started = time.monotonic()
    result = executor.run_controls(
        tasks=[task],
        env_output={},
        backend="daytona",
        control_mode=ControlMode.NOOP_ONLY,
        max_concurrency=1,
    )
    print("DIAG_ELAPSED", round(time.monotonic() - started, 1), flush=True)
    print("DIAG_RESULT", json.dumps(result.summary(), default=str, sort_keys=True)[:6000], flush=True)


if __name__ == "__main__":
    main()
