# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the teacher from the repo model catalog as this lane's own endpoint.

Launch as an Iris root job on the serving cluster. The configuration comes from
``experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml`` (weights staged to
local disk, compilation and CUDA graphs on), and the endpoint record is written under this lane's
prefix so the rollout jobs can find it. The job holds the endpoint open until it is cancelled.
"""

import argparse
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.mathtir_teacher_rollouts import common

logger = logging.getLogger(__name__)

MODEL_YAML = Path("experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml")
SERVING_CLUSTER = "cw-rno2a"
CAPABILITY_ORIGIN = "https://iris.oa.dev"
READY_TIMEOUT_SECONDS = 4 * 60 * 60


def endpoint_record(base_url: str, model: str, endpoint_name: str, instances: int) -> dict[str, object]:
    return {
        "base_url": base_url,
        "model": model,
        "endpoint_name": endpoint_name,
        "instances": instances,
        "cluster": SERVING_CLUSTER,
        "served_from": "experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml",
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[serve-root] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=int, default=2)
    parser.add_argument("--name", default="endpoint")
    args = parser.parse_args()
    configure_coreweave_s3()
    accelerator = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=8, target_cluster=SERVING_CLUSTER)
    inference = inference_config_for_model(
        load_model_config(MODEL_YAML),
        accelerator,
        env_vars={},
        priority=priority_band_value("interactive"),
        instances=args.instances,
        capability_origin=CAPABILITY_ORIGIN,
    )
    inference = replace(inference, iris=replace(inference.iris, endpoint_ready_timeout_seconds=READY_TIMEOUT_SECONDS))
    with remote_inference(inference) as session:
        record = endpoint_record(
            session.model.endpoint.base_url,
            session.model.endpoint.model,
            session.endpoint_name,
            args.instances,
        )
        StoragePath(f"{common.OUTPUT}/serving/{args.name}.json").write_text(json.dumps(record, indent=2) + "\n")
        logger.info("endpoint ready: model=%s instances=%d", session.model.endpoint.model, args.instances)
        while True:
            session.check_alive()
            time.sleep(60)


if __name__ == "__main__":
    main()
