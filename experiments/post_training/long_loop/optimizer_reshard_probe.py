# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert native Mochi state through MCore and prove its round-trip next update."""

import argparse
import hashlib
import json
import os
import pickle
import time
import traceback

import ray
from omegaconf import open_dict
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join
from rigging.filesystem.transfer import copy
from skyrl_train.config.driver_validation import validate_cfg
from skyrl_train.io import io
from skyrl_train.utils.utils import initialize_ray
from skyrl_train.workers.worker import PPORayActorGroup

from experiments.post_training.long_loop.trainer_memory_probe import applied_update_metrics
from experiments.post_training.long_loop.trainer_memory_probe_config import compiled_config

MODULE = "experiments.post_training.long_loop.optimizer_reshard_probe"
HASH_BLOCK_BYTES = 16 * 1024 * 1024
DATA_STATE_FILES = ("data.pt", "trainer_state.pt")


def object_sha256(uri: str) -> str:
    fs, path = filesystem_for(uri)
    digest = hashlib.sha256()
    with fs.open(path, "rb") as source:
        while block := source.read(HASH_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def preserved_data_state(source: str, target: str, *, publish: bool) -> dict[str, str]:
    """Preserve full rollout/dataloader and trainer state as bytes in the same region."""
    if source.rstrip("/") == target.rstrip("/"):
        raise ValueError("Reshard output must differ from the source checkpoint")
    hashes = {}
    for name in DATA_STATE_FILES:
        source_uri, target_uri = prefix_join(source, name), prefix_join(target, name)
        expected = object_sha256(source_uri)
        if publish:
            copy(source_uri, target_uri, no_clobber=True)
        if object_sha256(target_uri) != expected:
            raise ValueError(f"Reshard changed checkpoint data state: {name}")
        hashes[name] = expected
    return hashes


def probe_config(args):
    cfg = compiled_config(
        argparse.Namespace(
            **vars(args),
            variant="baseline",
            max_sequence_length=131072,
            max_response_length=98304,
        )
    )
    converted = args.phase == "convert"
    with open_dict(cfg):
        cfg.trainer.placement.policy_num_nodes = 24 if converted else 16
        cfg.trainer.placement.ref_num_nodes = cfg.trainer.placement.policy_num_nodes
        cfg.trainer.policy.megatron_config.pipeline_model_parallel_size = 24 if converted else 16
        # The PP16 reference is a bounded one-batch diagnostic on the original
        # geometry, not an approved future production training layout.
        cfg.trainer.policy.megatron_config.memory_profile.enabled = converted
        if converted:
            cfg.trainer.policy.megatron_config.transformer_config_kwargs.grug_checkpoint_cpu_offload = True
    validate_cfg(cfg, check_runtime_resources=False)
    return cfg


def driver(args, worker_type):
    cfg = probe_config(args)
    if object_sha256(prefix_join(args.source_checkpoint, "policy/common.pt")) != args.source_common_sha256:
        raise ValueError("Native checkpoint common-state SHA changed")
    receipt_uri = prefix_join(args.output_prefix, "receipt.json")
    if io.exists(receipt_uri):
        raise ValueError("A reshard receipt already exists; reconcile before retrying")
    if args.phase == "roundtrip":
        conversion = json.loads(io.read_bytes(args.conversion_receipt))
        if not conversion["passed"] or conversion["converted_checkpoint"] != args.converted_checkpoint:
            raise ValueError("Round-trip requires the matching sealed conversion receipt")
        if conversion["source_common_sha256"] != args.source_common_sha256:
            raise ValueError("Conversion used a different native checkpoint")
    report = {
        "phase": args.phase,
        "source_checkpoint": args.source_checkpoint,
        "source_common_sha256": args.source_common_sha256,
        "converted_checkpoint": args.converted_checkpoint,
        "source": os.environ["GIT_COMMIT"],
        "step": args.step,
        "stage": "initializing",
        "passed": False,
    }

    def publish_progress(stage):
        report["stage"] = stage
        io.write_bytes_atomic(prefix_join(args.output_prefix, "progress.json"), json.dumps(report).encode())

    initialize_ray(cfg)
    try:
        placement = cfg.trainer.placement
        actors = PPORayActorGroup(
            cfg,
            placement.policy_num_nodes,
            placement.policy_num_gpus_per_node,
            ray.remote(num_gpus=1)(worker_type),
            num_gpus_per_actor=1,
            colocate_all=False,
            sequence_parallel_size=1,
            actor_env_vars={"NCCL_BUFFSIZE": str(cfg.trainer.policy.nccl_buffer_size_bytes)},
        )
        identities = ray.get(
            actors.async_init_model(cfg.trainer.policy.model.path, num_training_steps=cfg.trainer.max_steps)
        )
        if len({row["gpu_uuid"] for row in identities}) != len(identities):
            raise ValueError("Reshard actors share a physical GPU")

        def call(method, *values, **kwargs):
            return ray.get(actors.async_run_ray_method("pass_through", method, *values, **kwargs))

        def compare_phase(stage, snapshot):
            results = call("compare_snapshot", snapshot)
            report[stage] = results
            publish_progress(stage)
            failed = [result["rank"] for result in results if not result["exact"]]
            if failed:
                raise ValueError(f"{stage} exact equality failed on ranks {failed}")

        call("load_checkpoint", prefix_join(args.source_checkpoint, "policy"), load_training_state=True)
        call("snapshot_state", "original", args.step)
        report.update(policy_ranks=len(identities), identities=identities)
        publish_progress("original_loaded")
        if args.phase == "convert":
            if io.exists(prefix_join(args.converted_checkpoint, "policy")):
                raise ValueError("Converted checkpoint already exists; never overwrite a previous attempt")
            report["memory"] = call("profile_train_memory")
            compare_phase("guard_restored_state", "original")
            report["writes"] = call("save_resharded_checkpoint", prefix_join(args.converted_checkpoint, "policy"))
            report["data_state_sha256"] = preserved_data_state(
                args.source_checkpoint,
                args.converted_checkpoint,
                publish=True,
            )
        elif args.phase == "roundtrip":
            report["data_state_sha256"] = preserved_data_state(
                args.source_checkpoint,
                args.converted_checkpoint,
                publish=False,
            )

        def frozen_update():
            # Deserialize a fresh regional copy for every replay: no mutated
            # driver batch or dispatch metadata may leak between the updates.
            fs, path = filesystem_for(args.batch_uri)
            raw = fs.cat(path)
            digest = hashlib.sha256(raw).hexdigest()
            if "batch_sha256" in report and digest != report["batch_sha256"]:
                raise ValueError("Retained batch changed between replays")
            if args.phase == "roundtrip" and digest != conversion["batch_sha256"]:
                raise ValueError("Round-trip must use the identical frozen batch")
            report["batch_sha256"] = digest
            batch = pickle.loads(raw)
            del raw
            batch.metadata = {**batch.metadata, "global_step": args.step + 1}
            started = time.monotonic()
            outputs = ray.get(actors.async_run_ray_method("mesh", "ppo_train", batch))
            return applied_update_metrics(outputs), time.monotonic() - started

        report["next_update"], report["update_seconds"] = frozen_update()
        publish_progress("reference_update_completed")
        call("snapshot_state", "reference_next", args.step + 1)
        if args.phase in ("roundtrip", "repeat"):
            checkpoint = args.source_checkpoint if args.phase == "repeat" else args.converted_checkpoint
            call("load_checkpoint", prefix_join(checkpoint, "policy"), load_training_state=True)
            compare_phase(args.phase + "_before_update", "original")
            report[args.phase + "_update"], report[args.phase + "_update_seconds"] = frozen_update()
            publish_progress(args.phase + "_update_completed")
            compare_phase(args.phase + "_after_update", "reference_next")
        report["passed"] = True
        publish_progress("completed")
        io.write_bytes_atomic(receipt_uri, json.dumps(report).encode())
        print(json.dumps({"passed": True, "phase": args.phase, "ranks": report["policy_ranks"]}), flush=True)
    except Exception:
        io.write_bytes_atomic(
            prefix_join(args.output_prefix, "failure.json"),
            json.dumps({"traceback": traceback.format_exc(), "report": report}).encode(),
        )
        raise
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", action="store_true")
    for name in (
        "config-uri",
        "config-sha256",
        "output-prefix",
        "batch-uri",
        "source-checkpoint",
        "source-common-sha256",
        "replay-manifest-uri",
        "replay-manifest-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--phase", required=True, choices=("convert", "roundtrip", "repeat"))
    parser.add_argument("--converted-checkpoint")
    parser.add_argument("--conversion-receipt")
    args = parser.parse_args()
    if args.phase != "repeat" and args.converted_checkpoint is None:
        parser.error("--converted-checkpoint is required for conversion and round-trip")
    if args.driver:
        from experiments.post_training.long_loop.optimizer_reshard_worker import (  # noqa: PLC0415 - CUDA runtime
            ReshardWorker,
        )

        driver(args, ReshardWorker)
        return
    from experiments.post_training.long_loop.snowball_ray_replica_probe import (  # noqa: PLC0415 - GPU launcher
        run_ray_probe_task,
    )

    cfg = probe_config(args)
    arguments = tuple(
        item
        for name in (
            "batch-uri",
            "source-checkpoint",
            "source-common-sha256",
            "replay-manifest-uri",
            "replay-manifest-sha256",
            "step",
            "phase",
        )
        for item in ("--" + name, str(getattr(args, name.replace("-", "_"))))
    )
    if args.converted_checkpoint is not None:
        arguments += ("--converted-checkpoint", args.converted_checkpoint)
    if args.conversion_receipt is not None:
        arguments += ("--conversion-receipt", args.conversion_receipt)
    run_ray_probe_task(
        args,
        cfg,
        num_tasks=cfg.trainer.placement.policy_num_nodes,
        gpus_per_task=cfg.trainer.placement.policy_num_gpus_per_node,
        driver_module=MODULE,
        driver_arguments=arguments,
    )


if __name__ == "__main__":
    main()
