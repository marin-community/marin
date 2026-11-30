# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Bounded in-region trainer or rollout measurements for the Mochi sampling-scale arms."""

import argparse
import asyncio
import copy
import gc
import hashlib
import json
import pickle
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pynvml
import ray
from cloud.iris.rl_config_translation import TaskLocalSkyRLValues, apply_task_local_values
from cloud.iris.rl_data import resolve_rl_train_data_with_sources
from cloud.iris.task_runtime import bind_policy_tokenizer_metadata, prepare_policy_model, prepare_policy_tokenizer
from omegaconf import OmegaConf, open_dict
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join
from skyrl_train.io import io
from skyrl_train.utils.fd_monitor import read_cgroup_memory
from skyrl_train.utils.utils import initialize_ray
from skyrl_train.workers.worker import PPORayActorGroup

from experiments.post_training.long_loop.trainer_memory_probe import applied_update_metrics
from experiments.post_training.long_loop.trainer_memory_probe_config import compiled_config

MODULE = "experiments.post_training.long_loop.sampling_scale_probe"
REPORT_LIMIT = 1024 * 1024


def write_report(root, name, value):
    raw = json.dumps(value, default=str).encode()
    if len(raw) > REPORT_LIMIT:
        raise ValueError(f"Oversized probe report: {name}")
    io.write_bytes_atomic(prefix_join(root, name), raw)


def case_config(record, root):
    cfg = compiled_config(SimpleNamespace(**record, variant="baseline", output_prefix=root))
    with open_dict(cfg):
        cfg.trainer.max_steps = 50
        cfg.trainer.seed = 20261020
        cfg.trainer.native_telemetry_root = None
        cfg.trainer.dump_data_batch = False
        cfg.trainer.dump_eval_results = False
        cfg.trainer.callbacks = []
        cfg.generator.trajectory_retention.enabled = False
    return cfg


@ray.remote(num_cpus=0.1)
class ResourceSampler:
    """Sample allocated cluster nodes only for this bounded probe's lifetime."""

    def __init__(self):
        pynvml.nvmlInit()
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.peaks = {}
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        while not self.done.is_set():
            sample = read_cgroup_memory()
            with self.lock:
                if sample is not None:
                    self.peaks["host_current_peak_bytes"] = max(
                        self.peaks.get("host_current_peak_bytes", 0), sample.current_bytes
                    )
                    self.peaks["host_limit_bytes"] = sample.limit_bytes
                for handle in self.handles:
                    uid = pynvml.nvmlDeviceGetUUID(handle)
                    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    self.peaks[uid] = max(self.peaks.get(uid, 0), memory.used)
            self.done.wait(1)

    def reset(self):
        with self.lock:
            previous, self.peaks = self.peaks, {}
        return previous

    def result(self):
        with self.lock:
            return {"node_id": ray.get_runtime_context().get_node_id(), **self.peaks}

    def close(self):
        self.done.set()
        self.thread.join(3)
        return self.result()


def node_samplers():
    return [
        ResourceSampler.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)
        ).remote()
        for node in ray.nodes()
        if node["Alive"]
    ]


def expanded_batch(batch, factor):
    """Repeat retained inputs for footprint/timing; these are not new independent rollouts."""
    if batch.batch_size != 512:
        raise ValueError("The frozen comparison batch must contain512 trajectories")
    result = batch.repeat(factor * factor)
    result.metadata = copy.deepcopy(batch.metadata)
    result.metadata.update(global_step=0, pad_size=0)
    return result


def stage_rollout_model(cfg):
    """Stage and bind the declared checkpoint/tokenizer with the production runtime."""
    model = cfg.trainer.policy.model
    args = SimpleNamespace(
        model_source_uri=model.source_uri,
        model_source_identity=model.source_identity,
        runtime_profile="megatron",
        rollout_model_loading=cfg.generator.model_loading,
        policy_tokenizer=model.tokenizer_path,
        policy_tokenizer_revision=model.tokenizer_revision,
    )
    prepared = prepare_policy_model(args)
    tokenizer = prepare_policy_tokenizer(args)
    assert prepared is not None and tokenizer is not None
    bound = bind_policy_tokenizer_metadata(
        prepared,
        tokenizer,
        tokenizer_source=args.policy_tokenizer,
        tokenizer_revision=args.policy_tokenizer_revision,
    )
    return bound.local_path, tokenizer.local_path


def rollout_data_config(cfg):
    """Resolve staged task locators through the same projection as the native driver."""
    train = resolve_rl_train_data_with_sources(OmegaConf.to_container(cfg.data.train_data, resolve=True), kind="parquet")
    validation = resolve_rl_train_data_with_sources(
        OmegaConf.to_container(cfg.data.val_data, resolve=True), kind="parquet"
    )
    return apply_task_local_values(
        cfg,
        TaskLocalSkyRLValues(
            train_data=tuple(train.paths), validation_data=tuple(validation.paths), terminal_bench_data=()
        ),
    )


def trainer(args, cases, samplers):
    # Optional CUDA/Megatron extensions are imported only inside the GPU driver.
    from experiments.post_training.long_loop.sampling_scale_probe_worker import ScaleWorker  # noqa: PLC0415

    cfg = case_config(cases["1"], args.output_prefix)
    placement = cfg.trainer.placement
    actors = PPORayActorGroup(
        cfg,
        placement.policy_num_nodes,
        placement.policy_num_gpus_per_node,
        ray.remote(num_gpus=1)(ScaleWorker),
        num_gpus_per_actor=1,
        colocate_all=False,
        sequence_parallel_size=1,
        actor_env_vars={"NCCL_BUFFSIZE": str(cfg.trainer.policy.nccl_buffer_size_bytes)},
    )
    identities = ray.get(actors.async_init_model(cfg.trainer.policy.model.path, num_training_steps=50))
    if len({row["gpu_uuid"] for row in identities}) != 96:
        raise ValueError("Probe must own96 distinct physical GPUs")
    fs, path = filesystem_for(args.batch_uri)
    raw = fs.cat(path)
    batch_hash = hashlib.sha256(raw).hexdigest()
    original = pickle.loads(raw)
    del raw
    timings = []
    for scale in (1, 2, 4):
        current = case_config(cases[str(scale)], prefix_join(args.output_prefix, f"scale{scale}"))
        ray.get(actors.async_run_ray_method("pass_through", "configure_scale", scale, current.trainer.export_path))
        ray.get([sampler.reset.remote() for sampler in samplers])
        preparation = time.monotonic()
        batch = expanded_batch(original, scale)
        preparation_seconds = time.monotonic() - preparation
        for iteration in range(2):
            if iteration:
                ray.get([sampler.reset.remote() for sampler in samplers])
            batch.metadata["global_step"] = iteration + 1
            started = time.monotonic()
            outputs = ray.get(actors.async_run_ray_method("mesh", "ppo_train", batch))
            measurements = [output.metadata["scale_measurement"] for output in outputs]
            timings.append(
                {
                    "scale": scale,
                    "trajectories": batch.batch_size,
                    "iteration": iteration,
                    "optimizer_previously_warmed": scale > 1 or iteration > 0,
                    "batch_expansion_seconds": preparation_seconds,
                    "seconds": time.monotonic() - started,
                    "rank_measurements": measurements,
                    "native_updates": applied_update_metrics(outputs),
                    "nodes": ray.get([sampler.result.remote() for sampler in samplers]),
                }
            )
            write_report(args.output_prefix, "timings.json", {"batch_sha256": batch_hash, "timings": timings})
        del batch
        gc.collect()
    # The activation guard is followed by a full-resident-input guard. Run after timings
    # so an OOM preserves all completed timing measurements. No checkpoint is written.
    qualified = {}
    for scale in (1, 2, 4):
        ray.get(
            actors.async_run_ray_method(
                "pass_through", "configure_scale", scale, prefix_join(args.output_prefix, f"scale{scale}")
            )
        )
        results = ray.get(actors.async_run_ray_method("pass_through", "profile_full_minibatch"))
        qualified[str(scale)] = all(row["passed"] for row in results)
        write_report(args.output_prefix, f"scale{scale}-full-minibatch.json", results)
        if not all(row["passed"] for row in results):
            write_report(
                args.output_prefix, f"scale{scale}-not-qualified.json", {"passed": False, "reason": "resident-input OOM"}
            )
    write_report(
        args.output_prefix,
        "receipt.json",
        {"passed": all(qualified.values()), "qualified_by_scale": qualified, "timings": timings},
    )


async def rollout(args, cases, samplers):
    from skyrl_train.entrypoints.main_base import BasePPOExp  # noqa: PLC0415 - GPU runtime
    from skyrl_train.rollouts.context import TrainingContext  # noqa: PLC0415 - GPU runtime

    class RolloutExperiment(BasePPOExp):
        def get_policy_pg(self, timeout=None):
            return None

    cfg = case_config(cases["1"], args.output_prefix)
    staged = ray.get(
        [
            ray.remote(num_cpus=1)(stage_rollout_model)
            .options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False))
            .remote(cfg)
            for node in ray.nodes()
            if node["Alive"]
        ]
    )
    if len(set(staged)) != 1:
        raise ValueError("Rollout nodes disagree on staged checkpoint/tokenizer paths")
    with open_dict(cfg):
        cfg.trainer.policy.model.path, cfg.trainer.policy.model.tokenizer_path = staged[0]
        cfg.trainer.policy.model.tokenizer_revision = None
    cfg = rollout_data_config(cfg)
    experiment = RolloutExperiment(cfg)
    engines = experiment.create_inference_engine_client()
    reports = []
    for scale in (1, 2, 4):
        current = case_config(cases[str(scale)], prefix_join(args.output_prefix, f"scale{scale}"))
        current.trainer.policy.model = copy.deepcopy(cfg.trainer.policy.model)
        workers = experiment.get_trajectory_runner(current, experiment.tokenizer, engines)
        context = TrainingContext.from_config(current, experiment.train_dataset, workers)
        await workers.startup()
        context.start()
        await context.publish(0)
        ray.get([sampler.reset.remote() for sampler in samplers])
        started = time.monotonic()

        async def admitted(_groups):
            return None

        try:
            groups, metadata = await context.next_batch(stall_timeout=7200, on_admitted=admitted)
            trajectories = sum(len(group.trajectory_batch["response_ids"]) for group in groups)
            if len(groups) != 64 * scale or trajectories != 512 * scale * scale:
                raise ValueError(f"Incomplete scale{scale} collector batch: {len(groups)}/{trajectories}")
            reports.append(
                {
                    "scale": scale,
                    "prompts": len(groups),
                    "trajectories": trajectories,
                    "memory_scope": "one admitted batch, not a full steady-state prefetch census",
                    "configured_prefetch_capacity_trajectories": (
                        context.config.max_untrained_groups * current.generator.n_samples_per_prompt
                    ),
                    "seconds": time.monotonic() - started,
                    "metrics": metadata.metrics,
                    "nodes": ray.get([sampler.result.remote() for sampler in samplers]),
                }
            )
            write_report(args.output_prefix, "rollout-timings.json", reports)
            del groups
        finally:
            await context.close()
            await workers.shutdown()
    write_report(args.output_prefix, "receipt.json", {"passed": True, "rollout_batches": reports})


def driver(args):
    fs, path = filesystem_for(args.cases_uri)
    raw = fs.cat(path)
    if hashlib.sha256(raw).hexdigest() != args.cases_sha256:
        raise ValueError("Scale-case inventory SHA mismatch")
    cases = json.loads(raw)
    cfg = case_config(cases["1"], args.output_prefix)
    initialize_ray(cfg)
    samplers = node_samplers()
    try:
        if args.kind == "trainer":
            trainer(args, cases, samplers)
        else:
            asyncio.run(rollout(args, cases, samplers))
    except Exception:
        write_report(args.output_prefix, "failure.json", {"traceback": traceback.format_exc()[-16000:]})
        raise
    finally:
        ray.get([sampler.close.remote() for sampler in samplers])
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--kind", choices=("trainer", "rollout"), required=True)
    parser.add_argument("--config-uri", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--cases-uri", required=True)
    parser.add_argument("--cases-sha256", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--batch-uri", required=True)
    args = parser.parse_args()
    if args.driver:
        driver(args)
        return
    from cloud.iris.launch_config import load_launch_config  # noqa: PLC0415 - native runtime
    from cloud.iris.task_runtime import materialize_data_sources  # noqa: PLC0415 - native runtime

    from experiments.post_training.long_loop.snowball_ray_replica_probe import run_ray_probe_task  # noqa: PLC0415

    fs, path = filesystem_for(args.config_uri)
    source = Path("/tmp/sampling-probe-launch.yaml")
    source.write_bytes(fs.cat(path))
    launch = load_launch_config(source)
    if args.kind == "rollout":
        materialize_data_sources(
            json.dumps(
                OmegaConf.to_container(launch.inputs.train_data, resolve=True)
                + OmegaConf.to_container(launch.inputs.validation_data, resolve=True)
            )
        )
    cfg = case_config(
        {
            "config_uri": args.config_uri,
            "config_sha256": args.config_sha256,
            "max_sequence_length": 131072,
            "max_response_length": 98304,
            "replay_manifest_uri": launch.skyrl.trainer.policy.megatron_config.memory_profile.replay_manifest_uri,
            "replay_manifest_sha256": launch.skyrl.trainer.policy.megatron_config.memory_profile.replay_manifest_sha256,
        },
        args.output_prefix,
    )
    count = 24 if args.kind == "trainer" else 20
    run_ray_probe_task(
        args,
        cfg,
        num_tasks=count,
        gpus_per_task=4,
        driver_module=MODULE,
        driver_arguments=(
            "--kind",
            args.kind,
            "--cases-uri",
            args.cases_uri,
            "--cases-sha256",
            args.cases_sha256,
            "--batch-uri",
            args.batch_uri,
        ),
    )


if __name__ == "__main__":
    main()
