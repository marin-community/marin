# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure native Mochi installs in a dedicated 16+16 GPU SkyRL Ray job."""

import asyncio
import json
import math
import time
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from dataclasses import asdict

import ray
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from rigging.filesystem.storage_path import StoragePath
from skyrl_train.entrypoints.main_base import create_ray_wrapped_inference_engines_from_config
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.tokenizer import tokenizer_from_config
from skyrl_train.weight_sync.expert_block.driver import ExpertBlockSync

from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID
from experiments.post_training.mochi_levanter.replay_online import CONTEXT_LENGTH
from experiments.post_training.mochi_levanter.sync_benchmark_process import GPUS_PER_HOST, LearnerHost
from experiments.post_training.mochi_levanter.validation import RECEIVERS, validate_publication

_DECODE_LENGTH = 4
Capture = Callable[[InferenceEngineClient, int], Awaitable[dict]]


class NativePolicy:
    """Expose one Ray result per GPU to the stock SkyRL expert-block driver."""

    def __init__(self, hosts: list):
        self.hosts = hosts
        self.compare_export = False

    def initialize_requests(self, *, startup: int, timeout: int, **options) -> list:
        """Reserve every full host before placing individual vLLM ranks."""
        addresses = ray.get([host.coordinator_address.remote() for host in self.hosts], timeout=startup)
        if len({address.split(":")[0] for address in addresses}) != len(self.hosts):
            raise RuntimeError(f"Expected distinct learner hosts, got {addresses}")
        return self.request(
            "initialize",
            {
                "coordinator_address": addresses[0],
                "world_size": len(self.hosts) * GPUS_PER_HOST,
                "timeout_seconds": timeout,
                **options,
            },
        )

    def request(self, method: str, payload: dict) -> list:
        if not self.hosts:
            raise RuntimeError("No native policy hosts are running")
        refs = []
        for index, host in enumerate(self.hosts):
            options = dict(payload, first_rank=index * GPUS_PER_HOST) if method == "initialize" else payload
            refs.extend(host.request.options(num_returns=GPUS_PER_HOST).remote(method, options))
        return refs

    def async_run_ray_method(self, dispatch: str, rpc: str, *args) -> list:
        if dispatch == "pass_through" and rpc == "barrier_all":
            return self.request("barrier", {})
        if dispatch != "pass_through" or rpc != "expert_block_rpc":
            raise ValueError(f"Unexpected native RPC {dispatch}/{rpc}")
        method, *arguments = args
        if method == "verify" and self.compare_export:
            method = "compare_loaded"
        return self.request("publication", {"method": method, "args": arguments})


async def _decode(client: InferenceEngineClient, policy_step: int, **sampling) -> list:
    prompt = client.tokenizer.encode("1 + 1 = 2\n2 + 2 =", add_special_tokens=False)
    # Call every DP engine directly. A retry on a healthy peer could conceal a stale rank.
    rows = await asyncio.gather(
        *(
            engine.generate(
                {
                    "prompt_token_ids": [prompt],
                    "sampling_params": {
                        "max_tokens": _DECODE_LENGTH,
                        "ignore_eos": True,
                        **sampling,
                    },
                }
            )
            for engine in client.engines
        )
    )
    for rank, row in enumerate(rows):
        if len(row["response_ids"][0]) != _DECODE_LENGTH or row.get("response_policy_steps") != [
            [policy_step] * _DECODE_LENGTH
        ]:
            raise RuntimeError(f"DP rank {rank} did not serve every token under step {policy_step}")
    return rows


async def _canary(client: InferenceEngineClient, policy_step: int, expected: int | None) -> dict:
    # SkyRL's behavior logprobs require non-greedy sampling. Check both distributions.
    greedy = await _decode(client, policy_step, temperature=0.0)
    sampled = await _decode(client, policy_step, temperature=1.0, logprobs=0, seed=42)
    outputs = []
    for rank, (row, sample) in enumerate(zip(greedy, sampled, strict=True)):
        (tokens,) = row["response_ids"]
        (logprobs,) = sample["response_logprobs"]
        if len(logprobs) != _DECODE_LENGTH or not all(map(math.isfinite, logprobs)):
            raise RuntimeError(f"Invalid sample logprobs on DP rank {rank}: {logprobs}")
        if expected is None:
            expected = tokens[0]
        if tokens[0] != expected:
            raise RuntimeError(f"DP rank {rank} sampled {tokens[0]}, expected {expected} under step {policy_step}")
        outputs.append({"greedy": tokens, "tokens": sample["response_ids"][0], "logprobs": logprobs})
    return {"policy_step": policy_step, "first_token": expected, "outputs": outputs}


async def install_and_resume(client: InferenceEngineClient, sync: ExpertBlockSync, version: int) -> dict:
    """Publish a completed version and open the next SkyRL sampling step after exact verification."""
    started = time.perf_counter()
    await client.pause_generation()
    timing = await sync.sync(version)
    replay = await sync.verify(version)
    await client.resume_generation(policy_step=version + 1)
    return {"version": version, **asdict(timing), **replay, "pause_seconds": time.perf_counter() - started}


async def _measure(
    policy: NativePolicy,
    client: InferenceEngineClient,
    timeout_seconds: int,
    capture: Capture | None,
    record: Callable[[dict], None],
) -> dict:
    sync = ExpertBlockSync(policy_model=policy, inference_engine_client=client, timeout_seconds=timeout_seconds)
    try:
        async with asyncio.timeout(timeout_seconds):
            receiver_runtimes = [row for rows in await client.expert_block_rpc("loaded_nccl") for row in rows]
            if len(receiver_runtimes) != RECEIVERS or len({row["device"] for row in receiver_runtimes}) != RECEIVERS:
                raise RuntimeError("Missing NCCL runtime reports from vLLM workers")
            logger.info("Mochi vLLM NCCL runtimes: {}", receiver_runtimes)
            preparation = await sync.prepare()
            assert sync.schedule is not None
            receiver_bytes = dict(sync.schedule.receiver_bytes)
            await client.pause_generation()
            # Check the independently streamed checkpoint before overwriting a single parameter.
            policy.compare_export = True
            preflight = await sync.verify(0)
            policy.compare_export = False
            await client.resume_generation(policy_step=1)
        logger.info("Mochi preflight matched all loaded export bytes: {}", preflight)

        async with asyncio.timeout(timeout_seconds):
            initial = await install_and_resume(client, sync, 0)
        logger.info("Mochi v0 install verified: {}", initial)
        result = {
            "export_id": MOCHI_EXPORT_ID,
            "receiver_nccl": receiver_runtimes,
            "preparation_seconds": preparation,
            "export_comparison_seconds": preflight["verify_seconds"],
            "receiver_bytes": receiver_bytes,
            "root_bytes": dict(sync.root_bytes),
            "installs": [initial],
        }
        if capture is not None:
            # Full-length generation has its own job budget, independent of the NCCL timeout.
            result["capture"] = await capture(client, 1)
        else:
            async with asyncio.timeout(timeout_seconds):
                initial["canary"] = await _canary(client, 1, expected=None)
                source = initial["canary"]["first_token"]
                expected = next(
                    token for token in client.tokenizer.encode("78xyz", add_special_tokens=False) if token != source
                )
                advanced = await asyncio.gather(*policy.request("advance", {"source": source, "target": expected}))
                if advanced != [1] * RECEIVERS:
                    raise RuntimeError(f"Native ranks disagree on the canary version: {advanced}")
                updated = await install_and_resume(client, sync, 1)
                logger.info("Mochi v1 install verified: {}", updated)
                updated["canary"] = await _canary(client, 2, expected)
                logger.info("Mochi v1 install and changed canary passed in {:.3f}s", updated["pause_seconds"])
                result["installs"].append(updated)
        record(result)
        return result
    finally:
        try:
            async with asyncio.timeout(timeout_seconds):
                await sync.close()
        finally:
            await asyncio.wait_for(client.teardown(), timeout=timeout_seconds)


def run_sync_benchmark(
    cfg: DictConfig, *, learner_python: str, measurements: StoragePath, capture: Capture | None = None
) -> dict:
    """Run in an initialized, dedicated SkyRL Ray job with staged config and native GPU environment."""
    validate_publication(cfg)
    if not ray.is_initialized():
        raise RuntimeError("Connect the SkyRL driver to the allocated Ray cluster before benchmarking")
    tokenizer = tokenizer_from_config(cfg)
    selector = dict(OmegaConf.select(cfg, "runtime.placement.policy", default={}))
    timeout = int(cfg.generator.engine_init_timeout_seconds)
    startup = int(cfg.trainer.distributed.placement_group_timeout_seconds)
    actor = ray.remote(num_gpus=GPUS_PER_HOST, num_cpus=GPUS_PER_HOST, max_restarts=0, max_task_retries=0)(LearnerHost)
    started = time.perf_counter()
    with ExitStack() as cleanup:
        hosts = []
        for _ in range(RECEIVERS // GPUS_PER_HOST):
            host = actor.options(label_selector=selector).remote(learner_python, timeout_seconds=timeout)
            cleanup.callback(ray.kill, host)
            hosts.append(host)
        policy = NativePolicy(hosts)
        initialization = policy.initialize_requests(startup=startup, timeout=timeout)
        engines = create_ray_wrapped_inference_engines_from_config(cfg, colocate_pg=None, evaluation_profiles={})
        for engine in engines:
            cleanup.callback(ray.kill, engine.inference_engine_actor)
        ranks = ray.get(initialization, timeout=timeout)
        if sorted(row["participant"] for row in ranks) != list(range(RECEIVERS)):
            raise RuntimeError("Incomplete native sender group")
        if len(engines) != RECEIVERS or any(engine.max_model_len != CONTEXT_LENGTH for engine in engines):
            raise RuntimeError("Incomplete inference group or wrong effective model context")
        devices = {row["device"] for row in ranks}
        devices.update(placement.worker.gpu_uuid for engine in engines for placement in engine.worker_placements)
        if len(devices) != 2 * RECEIVERS:
            raise RuntimeError("Expected disjoint native and inference devices")
        startup_seconds = time.perf_counter() - started
        logger.info("Mochi native senders and compiled engines ready in {:.2f}s", startup_seconds)
        client = InferenceEngineClient(engines, tokenizer, cfg)
        metadata = {"startup_seconds": startup_seconds, "ranks": ranks, "context": CONTEXT_LENGTH}

        def record(result: dict) -> None:
            # Preserve completed measurements even if communicator teardown fails.
            measurements.write_text(json.dumps({**metadata, **result}, allow_nan=False))

        result = asyncio.run(
            _measure(policy, client, int(cfg.generator.expert_block_sync.timeout_seconds), capture, record)
        )
        ray.get(policy.request("shutdown", {}), timeout=startup)
        return {**metadata, **result}
