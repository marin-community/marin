"""Serve one catalog model from its ModelConfig and run the next-action chat sweep against it (scratch).

Runs as an Iris job from a checkout of origin/chris/eval-policy-2026-11-30 (with scratch_nap copied in), because the
GB200 models' serve configs need that branch's serving code (two-node pipeline parallelism, vLLM nightly, parser
plugins, inline chat templates) and it has no serve-only command. The job starts the model through the same
`inference_config_for_model` -> `remote_inference` path the eval launcher uses, samples, and exits, which stops the
server. A preempted run is resumed by submitting again with the CSVs already written passed to --exclude.

Usage (inside an Iris job): python -m scratch_nap.serve_and_sample --model-config <yaml> --gpu GB200x4 \
    --target-cluster cw-us-east-08a --priority interactive --label api_glm --requests s3://... --out s3://... \
    --template-kwargs '{"reasoning_effort": "low"}' [--tag .a] [--exclude s3://...csv ...]
"""

import argparse
import asyncio
from pathlib import Path

from iris.rpc.proto_display import priority_band_value
from marin.evaluation.eval_env import EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3

from scratch_nap import sample_api


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--gpu", required=True, help="e.g. GB200x4")
    parser.add_argument("--target-cluster", required=True)
    parser.add_argument("--priority", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--template-kwargs", default="")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--extra-tokens", type=int, default=0)
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    configure_coreweave_s3()
    gpu_type, gpu_count = args.gpu.split("x")
    model = load_model_config(Path(args.model_config))
    accelerator = AcceleratorChoice(platform=Platform.GPU, gpu_type=gpu_type, gpu_count=int(gpu_count),
                                    target_cluster=args.target_cluster)
    config = inference_config_for_model(model, accelerator, env_vars=env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS),
                                        priority=priority_band_value(args.priority))
    print(f"{args.label}: serving {model.location} on {args.gpu} x {config.iris.worker_resources.replicas}", flush=True)
    with remote_inference(config) as session:
        session.wait_until_ready()
        endpoint = session.model.endpoint
        print(f"{args.label}: endpoint ready, model {endpoint.model}", flush=True)
        args.urls = endpoint.base_url.rstrip("/").removesuffix("/v1")
        asyncio.run(sample_api.run(args))


if __name__ == "__main__":
    main()
