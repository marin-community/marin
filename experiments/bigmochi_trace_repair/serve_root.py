# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve DeepSeek V4.1 Flash from the repo model catalog for the trace-repair pipeline.

Launch as an Iris root job on the serving cluster. The job loads the selected model catalog YAML
and holds the endpoint open until cancelled. Pipeline jobs read its connection record from
regional object storage.
"""

import argparse
import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path

from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import is_job_finished
from iris.rpc.proto_display import priority_band_value
from levanter.model_cache import CacheMode
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.model_preparation import resolve_model_path
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

MODEL_YAML = Path("experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml")
SERVING_CLUSTER = "cw-rno2a"
CAPABILITY_ORIGIN = "https://iris.oa.dev"
SERVING_PREFIX = "s3://marin-rno2a/marin/experiments/bigmochi-trace-repair/serving"
READY_TIMEOUT_SECONDS = 4 * 60 * 60
CACHE_PREFIX_VARIABLE = "MARIN_TEMP_PREFIX"


def endpoint_record(
    base_url: str, model: str, endpoint_name: str, tensor_parallel_size: int, instances: int
) -> dict[str, object]:
    return {
        "base_url": base_url,
        "model": model,
        "endpoint_name": endpoint_name,
        "tensor_parallel_size": tensor_parallel_size,
        "instances": instances,
        "cluster": SERVING_CLUSTER,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[serve-root] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=int, default=2)
    parser.add_argument("--model-config", type=Path, default=MODEL_YAML)
    parser.add_argument("--stage-job")
    parser.add_argument("--name", default="endpoint")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    args = parser.parse_args()
    configure_coreweave_s3()
    model = load_model_config(args.model_config)
    accelerator = AcceleratorChoice(
        platform=Platform.GPU,
        gpu_type="H100",
        gpu_count=8,
        target_cluster=SERVING_CLUSTER,
    )
    cache_prefix = os.environ.get(CACHE_PREFIX_VARIABLE)
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars={CACHE_PREFIX_VARIABLE: cache_prefix} if cache_prefix else {},
        priority=priority_band_value(args.priority),
        instances=args.instances,
        capability_origin=CAPABILITY_ORIGIN,
    )
    inference = replace(
        inference,
        iris=replace(inference.iris, endpoint_ready_timeout_seconds=READY_TIMEOUT_SECONDS),
    )
    if args.stage_job:
        if cache_prefix is None:
            raise ValueError(f"{CACHE_PREFIX_VARIABLE} is required when waiting for a staging job")
        client = iris_ctx().client
        if client is None:
            raise RuntimeError("waiting for a stage job requires an Iris worker")
        job = JobName.from_wire(args.stage_job)
        prefix = cache_prefix.rstrip("/") + "/"
        logger.info("waiting for the regional cache before allocating accelerators")
        while not resolve_model_path(
            model.location, inference.iris.cache_ttl_days, model.revision, cache_mode=CacheMode.READ_ONLY
        ).startswith(prefix):
            if is_job_finished(client.job_state(job)):
                raise RuntimeError("the staging job ended without a complete regional model cache")
            time.sleep(20)
    with remote_inference(inference) as session:
        endpoint = session.model.endpoint
        record = endpoint_record(
            base_url=endpoint.base_url,
            model=endpoint.model,
            endpoint_name=session.endpoint_name,
            tensor_parallel_size=session.tensor_parallel_size,
            instances=args.instances,
        )
        StoragePath(f"{SERVING_PREFIX}/{args.name}.json").write_text(json.dumps(record, indent=2) + "\n")
        logger.info("endpoint ready: model=%s tasks=%d", endpoint.model, session.tensor_parallel_size)
        while True:
            session.check_alive()
            time.sleep(60)


if __name__ == "__main__":
    main()
