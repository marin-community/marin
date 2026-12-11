# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the pinned GLM judge inside an already allocated RNO2A GPU job."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from fray.types import GpuConfig, ResourceConfig, create_environment
from iris.env_resources import TaskResources
from marin.inference.config import (
    IrisConfig,
    ObjectStoreLoadMode,
    ServedModelConfig,
    ServingGeometry,
    VllmEngineConfig,
    VllmLauncherType,
    VllmSource,
)
from marin.inference.iris import IrisServiceConfig, run_iris_service
from rigging.filesystem.buckets import filesystem_for

from experiments.post_training.loop_rubric_judge.judge import MODEL

MODEL_REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
MODEL_ROOT = "s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/models/GLM-5.3-Flash/" + MODEL_REVISION
ENDPOINT = "/serve/loop-rubric-judge-glm"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-parallel-size", type=int, required=True)
    args = parser.parse_args()
    geometry = ServingGeometry(
        tensor_parallel_size=8, data_parallel_size=args.data_parallel_size, pipeline_parallel_size=1, gpus_per_task=8
    )
    fs, key = filesystem_for(MODEL_ROOT + "/STAGING_COMPLETE.json")
    receipt = json.loads(fs.cat(key))
    if (
        receipt["revision"] != MODEL_REVISION
        or len([row for row in receipt["files"] if row["path"].endswith(".safetensors")]) != 62
    ):
        raise ValueError("the regional GLM staging receipt is incomplete")
    task_resources = TaskResources.from_environment()
    service = IrisServiceConfig(
        model=ServedModelConfig(
            weights=MODEL_ROOT,
            api_model=MODEL,
            tokenizer=MODEL,
            tokenizer_revision=MODEL_REVISION,
            tensor_parallel_size=8,
            max_model_len=262_144,
            object_store_load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
        ),
        engine=VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.UPSTREAM,
            version="0.34.0",
            startup_timeout_seconds=3600,
            max_num_batched_tokens=8192,
            max_num_seqs=16,
            extra_args=(
                "--tokenizer-mode",
                "glm5_next",
                "--kv-cache-dtype",
                "fp8",
                "--reasoning-parser",
                "glm47",
                "--tool-call-parser",
                "glm47",
                "--enable-auto-tool-choice",
                "--limit-mm-per-prompt",
                '{"image":0,"video":0}',
                "--gpu-memory-utilization",
                "0.9",
            ),
        ),
        iris=IrisConfig(
            worker_resources=ResourceConfig(
                cpu=task_resources.cpu_cores,
                ram=f"{task_resources.memory_bytes}B",
                disk="1TB",
                device=GpuConfig(variant="H100", count=8),
                replicas=geometry.task_count,
            ),
            serving_geometry=geometry,
            worker_environment=create_environment(),
            cache_ttl_days=0,
        ),
        endpoint_name=ENDPOINT,
        timeout_hours=48,
        port_name=None,
        controller_proxy_timeout_seconds=1800,
    )
    with TemporaryDirectory(prefix="loop-rubric-judge-") as directory:
        local_weights = str(Path(directory) / "model")
        fs, key = filesystem_for(MODEL_ROOT)
        fs.get(key, local_weights, recursive=True, batch_size=16)
        run_iris_service(replace(service, model=replace(service.model, weights=local_weights)))


if __name__ == "__main__":
    main()
