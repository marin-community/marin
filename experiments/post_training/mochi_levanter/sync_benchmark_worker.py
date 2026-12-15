# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU native worker for the half-rack publication benchmark."""

import time
from importlib.metadata import version

import equinox as eqx
import jax
import torch
from jax.sharding import PartitionSpec, reshard
from skyrl_train.weight_sync.expert_block.nccl_runtime import nccl_runtime

from experiments.grug.moe_hero_ep.model import Transformer
from experiments.post_training.mochi_levanter.initialization import configure_hero_runtime, initialize_mesh, load_mochi
from experiments.post_training.mochi_levanter.sync_benchmark_process import serve
from experiments.post_training.mochi_levanter.transfer import HeroSender


def publish(sender: HeroSender, payload: dict, *, model: Transformer, version: int) -> dict:
    """Dispatch one SkyRL expert-block RPC against a completed learner version."""
    args = payload["args"]
    match payload["method"]:
        case "inventory":
            (report,) = sender.inventory()
        case "trainer_init":
            (report,) = sender.trainer_init(*args)
        case "send_weights":
            (report,) = sender.send_weights(*args, model=model, version=version)
        case "compare_loaded":
            (report,) = sender.compare_loaded(*args, model=model, version=version)
        case "verify":
            (report,) = sender.verify(*args, model=model, version=version)
        case "shutdown":
            (report,) = sender.shutdown()
        case method:
            raise ValueError(f"Unknown publication method {method}")
    return report


def swap_output_tokens(model: Transformer, source: int, target: int) -> Transformer:
    """Make greedy decoding of the canary change predictably while leaving hidden states intact."""
    if source == target or min(source, target) < 0 or max(source, target) >= model.config.vocab_size:
        raise ValueError(f"Invalid LM-head swap {source} -> {target}")
    # The size-one model axis is explicit. Index the vocabulary locally on each hidden shard.
    spec = model.output_proj.sharding.spec
    weight = reshard(model.output_proj, PartitionSpec(spec[0], None))
    swapped = weight.at[:, source].set(weight[:, target]).at[:, target].set(weight[:, source])
    return eqx.tree_at(lambda m: m.output_proj, model, reshard(swapped, spec).block_until_ready())


class BenchmarkWorker:
    def __init__(self):
        self.version = 0
        self.sender: HeroSender | None = None
        self.model: Transformer | None = None

    def initialize(self, *, coordinator_address: str, rank: int, world_size: int, timeout_seconds: int) -> dict:
        started = time.perf_counter()
        configure_hero_runtime()
        jax.distributed.initialize(
            coordinator_address=coordinator_address,
            num_processes=world_size,
            process_id=rank,
            local_device_ids=[0],
            initialization_timeout=timeout_seconds,
        )
        mesh = initialize_mesh(world_size)
        if jax.local_device_count() != 1 or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected a single visible GPU for each native rank")
        runtime = nccl_runtime(expected_version=version("nvidia-nccl-cu13"))
        self.model = load_mochi(mesh)
        self.sender = HeroSender(self.model, mesh)
        return {
            "rank": rank,
            "participant": self.sender.rank,
            "load_seconds": time.perf_counter() - started,
            "nccl": runtime,
            "torch_build_nccl": torch.cuda.nccl.version(),
            "device": str(torch.cuda.get_device_properties(0).uuid),
        }

    def __call__(self, method: str, payload: dict):
        if method == "initialize":
            return self.initialize(**payload)
        if method == "shutdown":
            if self.sender is not None:
                self.sender.shutdown()
                self.sender = None
                self.model = None
            if jax.distributed.is_initialized():
                jax.distributed.shutdown()
            return None
        if self.sender is None or self.model is None:
            raise RuntimeError("Initialize the worker before requesting publication")
        if method == "publication":
            return publish(self.sender, payload, model=self.model, version=self.version)
        if method == "advance" and self.version == 0 and self.sender.sent_version == 0:
            with jax.set_mesh(self.sender.mesh):
                self.model = swap_output_tokens(self.model, **payload)
            self.version = 1
            return self.version
        raise ValueError(f"Unexpected worker method {method} at version {self.version}")


if __name__ == "__main__":
    serve(BenchmarkWorker())
