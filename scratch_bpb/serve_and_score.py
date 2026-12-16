# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve one catalog model from its ModelConfig and score AgenticBPB against it (scratch).

Runs as an Iris job. The model starts through the eval launcher's ``inference_config_for_model`` ->
``remote_inference`` path with its catalog serve settings, plus ``--max-logprobs=-1`` so the scorer's alignment check
can read any token's logprob at a generated position. The server is reached directly (no request broker): one window's
prompt logprobs are a response of several megabytes. Sessions are tokenized with the model's own tokenizer; the
server's context exceeds the harness's 65,536-token window, so every window is one prompt. The job exits when scoring
finishes, which stops the server; a preempted run resumes from the scorer's partial file.

Usage (inside an Iris job): python -m scratch_bpb.serve_and_score --model-config <yaml> --gpu H100x2 \
    --target-cluster cw-rno2a --priority production --label ext_qwen --sessions s3://... --out s3://... [--limit 8]
"""

import argparse
import asyncio
import dataclasses
import logging
from pathlib import Path

from iris.rpc.proto_display import priority_band_value
from marin.evaluation.eval_env import EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3

from scratch_bpb import score_vllm

HF_SECRET_REF = "secret/tasks/users/me/hf"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--gpu", required=True, help="e.g. GB200x4")
    parser.add_argument("--target-cluster", required=True)
    parser.add_argument("--priority", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--sessions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--bos-token", default="", help="see score_vllm --bos-token")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()

    model = load_model_config(Path(args.model_config))
    serve = dataclasses.replace(model.serve, vllm_extra_args=(*model.serve.vllm_extra_args, "--max-logprobs=-1"))
    model = dataclasses.replace(model, serve=serve)
    gpu_type, gpu_count = args.gpu.split("x")
    accelerator = AcceleratorChoice(
        platform=Platform.GPU, gpu_type=gpu_type, gpu_count=int(gpu_count), target_cluster=args.target_cluster
    )
    config = inference_config_for_model(
        model,
        accelerator,
        env_vars=env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS),
        priority=priority_band_value(args.priority),
        secret_refs=(HF_SECRET_REF,),
    )
    config = dataclasses.replace(config, broker=None)
    tokenizer = model.tokenizer or model.location
    revision = model.effective_tokenizer_revision
    args.tokenizer = tokenizer if "://" in tokenizer or not revision else f"{tokenizer}@{revision}"
    args.context = args.served_context = model.serve.max_model_len
    print(f"{args.label}: serving {model.location} on {args.gpu}, tokenizer {args.tokenizer}", flush=True)
    with remote_inference(config) as session:
        session.wait_until_ready()
        endpoint = session.model.endpoint
        print(f"{args.label}: endpoint ready, model {endpoint.model}", flush=True)
        args.urls = endpoint.base_url.rstrip("/").removesuffix("/v1")
        asyncio.run(score_vllm.score(args))


if __name__ == "__main__":
    main()
