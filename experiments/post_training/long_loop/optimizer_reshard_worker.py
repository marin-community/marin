# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Native full-state workers for the Mochi PP16 to PP24 qualification."""

import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
from skyrl_train.workers.megatron.megatron_worker import MegatronPolicyWorkerBase

from experiments.post_training.long_loop.optimizer_reshard_state import checkpoint_state_report


class ReshardWorker(MegatronPolicyWorkerBase):
    def init_model(self, model_path, num_training_steps):
        super().init_model(model_path, num_training_steps)
        self.snapshot_directory = tempfile.TemporaryDirectory(prefix="optimizer-reshard-")
        return {"rank": self._rank, "gpu_uuid": str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)}

    def checkpoint_state(self) -> dict:
        return {
            "models": [module.state_dict() for module in self.actor_module],
            "optimizer": self.optimizer.state_dict(),
            "masters": [parameter.detach() for parameter in self.optimizer.get_parameters()],
            "scheduler": self.scheduler.state_dict(),
            "rng": self.strategy.get_rng_state(),
            "megatron_rng_tracker": get_cuda_rng_tracker().get_states(),
        }

    def snapshot_state(self, name: str, step: int) -> dict:
        state = self.checkpoint_state()
        if state["scheduler"]["num_steps"] != step:
            raise ValueError(f"Expected scheduler step {step} on rank {self._rank}")
        torch.save(state, Path(self.snapshot_directory.name) / f"{name}.pt")
        return {"rank": self._rank, "step": step}

    def compare_snapshot(self, name: str) -> dict:
        # These rank-private files were written by snapshot_state in this same process.
        original = torch.load(
            Path(self.snapshot_directory.name) / f"{name}.pt", mmap=True, map_location="cpu", weights_only=False
        )
        result = checkpoint_state_report(self.checkpoint_state(), original)
        return {"rank": self._rank, "exact": result.exact, **asdict(result)}

    def save_resharded_checkpoint(self, destination: str) -> dict:
        # MuonH uses named full-matrix state, not DistributedOptimizer's DP-local
        # buffers. Still write through the maintained MCore serializer and qualify
        # the actual cross-PP restore rather than changing checkpoint metadata.
        self.save_checkpoint(destination, self.tokenizer)
        return {"rank": self._rank, "saved": True}
