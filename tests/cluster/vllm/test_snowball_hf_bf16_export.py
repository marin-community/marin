# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the Snowball BF16 export and verify its persisted digest.

PYTEST_DONT_REWRITE: serialized remote functions must not depend on pytest.

Run from the repository root:
    uv run pytest tests/cluster/vllm/test_snowball_hf_bf16_export.py \
      -m cluster -o addopts= --import-mode=importlib -vv -s
"""

import hashlib
import tempfile
import uuid
from pathlib import Path

import pytest
from fray.types import Entrypoint, JobRequest, ResourceConfig, create_environment
from iris.client.client import IrisClient
from iris.rpc import job_pb2
from levanter.tokenizers import load_tokenizer
from marin.testing.inference.snowball import SNOWBALL
from marin.testing.inference.snowball_checkpoint import decode_vendored_config, read_executor_info

from experiments.june_tpu_67b_a2b.moe.export_hf_bf16 import export_checkpoint_to_hf_bf16
from tests.cluster.conftest import MARIN_GPU_CLUSTER

PENDING_TIMEOUT = 5 * 60.0
RUNTIME_TIMEOUT = 30 * 60.0
pytestmark = [pytest.mark.cluster, pytest.mark.slow, pytest.mark.timeout(PENDING_TIMEOUT + RUNTIME_TIMEOUT + 60)]


def _tree_sha256(export_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(path for path in export_dir.rglob("*") if path.is_file()):
        digest.update(path.relative_to(export_dir).as_posix().encode())
        digest.update(b"\0")
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def assert_checkpoint_reproduces_bf16_export() -> None:
    executor_info = read_executor_info()
    vendored_config = decode_vendored_config(executor_info)
    tokenizer = load_tokenizer(executor_info["config"]["data"]["tokenizer"])

    with tempfile.TemporaryDirectory(prefix="snowball-bf16-export-") as export_dir_str:
        export_dir = export_checkpoint_to_hf_bf16(
            checkpoint_path=SNOWBALL.checkpoint_path,
            output_dir=export_dir_str,
            vendored_config=vendored_config,
            tokenizer=tokenizer,
        )
        actual_sha256 = _tree_sha256(export_dir)
        assert actual_sha256 == SNOWBALL.export_sha256, actual_sha256


def test_snowball_checkpoint_reproduces_persisted_vllm_bf16_export(marin_gpu_client: IrisClient, run_test_job) -> None:
    run_test_job(
        marin_gpu_client,
        JobRequest(
            name=f"snowball-bf16-export-{uuid.uuid4().hex[:8]}",
            entrypoint=Entrypoint.from_callable(assert_checkpoint_reproduces_bf16_export),
            resources=ResourceConfig.with_gpu(
                "H100", count=8, cpu=64, ram="512g", disk="256g", target_cluster=MARIN_GPU_CLUSTER
            ),
            environment=create_environment(extras=["gpu"], sync_packages=["marin-core", "marin-levanter"]),
            # These e2es are manually triggered and highly interactive, so they use production priority.
            # Routine or automated workloads should not copy this priority.
            priority=job_pb2.PRIORITY_BAND_PRODUCTION,
        ),
        pending_timeout=PENDING_TIMEOUT,
        runtime_timeout=RUNTIME_TIMEOUT,
    )
