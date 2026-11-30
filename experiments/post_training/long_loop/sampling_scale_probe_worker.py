# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Native policy workers measuring scaled inputs without publishing training state."""

import json
import math
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import open_dict
from rigging.filesystem.storage_path import prefix_join
from skyrl_train.io import io
from skyrl_train.training_batch import gradient_accumulation_steps
from skyrl_train.utils.fd_monitor import read_cgroup_memory
from skyrl_train.workers.megatron.megatron_worker import MegatronPolicyWorkerBase


class ScaleWorker(MegatronPolicyWorkerBase):
    def init_model(self, *args, **kwargs):
        super().init_model(*args, **kwargs)
        self.probe_control = dist.new_group(backend="gloo")
        return {"rank": self._rank, "gpu_uuid": str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)}

    def configure_scale(self, scale, output):
        with open_dict(self.cfg):
            self.cfg.trainer.train_batch_size = 64 * scale
            self.cfg.trainer.policy_mini_batch_size = 64 * scale
            self.cfg.generator.n_samples_per_prompt = 8 * scale
            self.cfg.trainer.export_path = output
        self._normalize_mini_batch_size()

    def ppo_train(self, batch):
        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        try:
            result = super().ppo_train(batch)
            torch.cuda.synchronize(device)
            free, total = torch.cuda.mem_get_info(device)
            sample = read_cgroup_memory()
            result.metadata["scale_measurement"] = {
                "rank": self._rank,
                "seconds": time.monotonic() - started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "device_total_bytes": total,
                "free_at_end_bytes": free,
                "host_current_bytes": sample.current_bytes if sample is not None else None,
                "host_cumulative_peak_bytes": (
                    int((sample.path / "memory.peak").read_text()) if sample is not None else None
                ),
            }
            io.write_bytes_atomic(
                prefix_join(
                    self.cfg.trainer.export_path,
                    f"update{batch.metadata['global_step']}-rank{self._rank}.json",
                ),
                json.dumps(result.metadata["scale_measurement"]).encode(),
            )
            return result
        except Exception:
            self._failure("real-batch")
            raise

    def _failure(self, phase):
        report = {
            "rank": self._rank,
            "phase": phase,
            "traceback": traceback.format_exc()[-8192:],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        raw = json.dumps(report).encode()
        io.write_bytes_atomic(prefix_join(self.cfg.trainer.export_path, f"rank{self._rank}-{phase}-failure.json"), raw)
        (Path.cwd() / f"scale-rank{self._rank}-failure.json").write_bytes(raw)

    def profile_full_minibatch(self):
        """Hold distinct native-input-sized buffers beside all legal-max activation cases.

        The existing guard aliases one input over PP slots. Native ppo_train keeps
        all microbatch inputs resident. This reservation adds the other inputs;
        it neither substitutes for the real-update timing nor changes the arm.
        """
        cfg = self.cfg.trainer.policy.megatron_config.memory_profile
        tokens, response = cfg.max_sequence_length, cfg.max_response_length
        batch = self.cfg.trainer.micro_train_batch_size_per_gpu
        count = gradient_accumulation_steps(self.policy_mini_batch_size_per_gpu, batch)
        replay = self.model.router_replay
        fields = [
            ((batch, tokens), torch.long),  # sequences
            ((batch, tokens), torch.long),  # positions
            ((batch, tokens), torch.bool),
            *((((batch, response), torch.float32),) * 5),  # old, advantage, loss, rollout, TIS weights
            ((batch, response), torch.int8),
            ((batch, response, replay.num_moe_layers_total, replay.topk), torch.int16),
        ]
        bytes_per_input = sum(torch.empty((), dtype=dtype).element_size() * math.prod(shape) for shape, dtype in fields)
        held = []
        failed = False
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(count - 1):
                held.extend(torch.empty(shape, dtype=dtype, device="cuda") for shape, dtype in fields)
        except torch.OutOfMemoryError:
            failed = True
        flag = torch.tensor(int(failed), dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.probe_control)
        reservation = {
            "rank": self._rank,
            "microbatches": count,
            "bytes_per_input": bytes_per_input,
            "requested_extra_input_bytes": (count - 1) * bytes_per_input,
            "reservation_oom_any_rank": bool(flag.item()),
            "reservation_oom_this_rank": failed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "scope": "includes TIS weights; full48-layer int16 replay payload, distinct resident buffers",
        }
        io.write_bytes_atomic(
            prefix_join(self.cfg.trainer.export_path, f"resident-input-rank{self._rank}.json"),
            json.dumps(reservation).encode(),
        )
        try:
            if flag.item():
                return {**reservation, "passed": False}
            report = super().profile_train_memory()
            return {**reservation, "passed": True, "activation_cases": report}
        except Exception:
            self._failure("full-minibatch-sizing")
            raise
        finally:
            del held
            torch.cuda.empty_cache()
