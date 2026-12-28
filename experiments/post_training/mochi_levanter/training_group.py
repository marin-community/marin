# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SkyRL driver-side policy group for the Mochi PPO learner."""

import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager

import numpy as np
import ray
from omegaconf import DictConfig
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from experiments.post_training.mochi_levanter.learner_process import GPUS_PER_HOST, LearnerHost, LearnerOptions
from experiments.post_training.mochi_levanter.optimizer import learner_optimizer
from experiments.post_training.mochi_levanter.replay_online import TRAINING_CONTEXT_SIZE, OnlineBatch, split_online

_WORKER = "experiments.post_training.mochi_levanter.training_worker"


def ordered_actions(ranks: Sequence[tuple[np.ndarray, ...]]) -> np.ndarray:
    """Invert split_online's [microbatch, EP, CP] assignment, including idle context shards."""
    return np.concatenate([shard for microbatch in zip(*ranks, strict=True) for shard in microbatch])


class RejectedUpdate(RuntimeError):
    """A learner update with a nonfinite loss or gradient, with the per-action outputs that describe it.

    The policy group tears down all learner actors before propagating this error to the driver.
    """

    def __init__(self, metrics: dict[str, float], actions: np.ndarray, nonfinite_loss: np.ndarray | None):
        super().__init__(f"Invalid PPO update at step {metrics['step']}: {metrics}")
        self.metrics = metrics
        self.actions = actions
        self.nonfinite_loss = nonfinite_loss


def collected_update(rows: Sequence[dict]) -> tuple[dict[str, float], np.ndarray]:
    """Return the global metrics and each action's score in admission order, or raise RejectedUpdate."""
    metrics = rows[0]["metrics"]
    actions = ordered_actions([row["action_log_probs"] for row in rows])
    if not np.isfinite(list(metrics.values())).all():
        flagged = metrics["nonfinite_loss_tokens"] > 0
        raise RejectedUpdate(
            metrics, actions, ordered_actions([row["nonfinite_loss"] for row in rows]) if flagged else None
        )
    return metrics, actions


class LevanterPolicyGroup:
    """Own the learner actors inside SkyRL's dedicated policy placement group.

    Each actor owns four consecutive ranks. A context group can span several
    actors, all of which receive the same token IDs and distinct response slices.
    """

    def __init__(
        self,
        cfg: DictConfig,
        policy_pg: PlacementGroup,
        *,
        learner_python: str,
        total_steps: int,
        provenance: dict[str, str],
    ):
        self.hosts = []
        self.host_count = cfg.trainer.placement.policy_num_nodes
        self.world_size = self.host_count * GPUS_PER_HOST
        if (
            policy_pg is None
            or len(policy_pg.bundle_specs) != self.host_count
            or any(
                spec.get("GPU") != GPUS_PER_HOST or spec.get("CPU") != GPUS_PER_HOST for spec in policy_pg.bundle_specs
            )
        ):
            raise ValueError(f"Mochi requires {self.host_count} separate four-GPU, four-CPU policy bundles")
        self.policy_pg = policy_pg
        self.learner_python = learner_python
        self.timeout = int(cfg.trainer.distributed.worker_collective_timeout_seconds)
        self.startup_timeout = int(cfg.trainer.distributed.placement_group_timeout_seconds)
        self.sequence_length = int(cfg.generator.engine_init_kwargs.max_model_len)
        self.verify_continuation = cfg.trainer.verify_levanter_continuation
        self.options = LearnerOptions(
            temperature=float(cfg.generator.sampling_params.temperature),
            total_steps=total_steps,
            optimizer=learner_optimizer(cfg.trainer.policy.optimizer_config),
            provenance=provenance,
            policy_train_spans=bool(cfg.trainer.policy_train_spans),
        )
        self.step: int | None = None
        self._cleanup = ExitStack()

    def initialize_requests(self) -> list:
        """Verify host placement and start all ranks with the same coordinator."""
        addresses = ray.get([host.coordinator_address.remote() for host in self.hosts], timeout=self.startup_timeout)
        if len({address.split(":")[0] for address in addresses}) != len(self.hosts):
            raise RuntimeError(f"Expected distinct learner hosts, got {addresses}")
        return self.request(
            "initialize",
            {
                "coordinator_address": addresses[0],
                "world_size": len(self.hosts) * GPUS_PER_HOST,
                "timeout_seconds": self.timeout,
                "options": self.options,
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
        return self.request("publication", {"method": method, "args": arguments})

    @contextmanager
    def _collective(self) -> Iterator[None]:
        # A failed dispatch or collective can leave the other hosts in a partially donated update.
        try:
            yield
        except BaseException:
            self.kill_actors()
            raise

    def initialize(self) -> None:
        """Start all native ranks from the SFT export before the trainer checks for a checkpoint."""
        if self.hosts:
            raise RuntimeError("Native policy group already started")
        actor = ray.remote(num_gpus=GPUS_PER_HOST, num_cpus=GPUS_PER_HOST, max_restarts=0, max_task_retries=0)(
            LearnerHost
        )
        with self._collective():
            for index in range(self.host_count):
                scheduling = PlacementGroupSchedulingStrategy(
                    placement_group=self.policy_pg, placement_group_bundle_index=index
                )
                host = actor.options(scheduling_strategy=scheduling).remote(
                    self.learner_python, timeout_seconds=self.timeout, runtime_module=_WORKER
                )
                self._cleanup.callback(ray.kill, host, no_restart=True)
                self.hosts.append(host)
            reports = self._reports(self.initialize_requests(), expected_step=0)
            if [row["participant"] for row in reports] != list(range(self.world_size)):
                raise RuntimeError("Native rank order does not match the expert/context mesh")
            if len({row["device"] for row in reports}) != self.world_size:
                raise RuntimeError("Native ranks must use distinct GPUs")
            self.step = int(reports[0]["step"])

    def _reports(self, refs: list, *, expected_step: int | None) -> list[dict]:
        """Require a complete, ordered set of acknowledgements before exposing a new version."""
        rows = ray.get(refs, timeout=self.timeout)
        if [row["rank"] for row in rows] != list(range(self.world_size)):
            raise RuntimeError("Incomplete learner rank acknowledgements")
        steps = {row["step"] for row in rows}
        if len(steps) != 1 or (expected_step is not None and steps != {expected_step}):
            raise RuntimeError(f"Learner acknowledged steps {steps}, expected {expected_step}")
        return rows

    def train_batch(self, batch: OnlineBatch, step: int) -> tuple[dict[str, float], np.ndarray]:
        """Return global metrics and one FP32 log probability per trainable action in admission order."""
        if self.step is None or step != self.step + 1:
            raise ValueError(f"Unexpected update {step} after step {self.step}")
        started = time.perf_counter()
        shards = split_online(
            batch,
            host_count=self.host_count,
            gpus_per_host=GPUS_PER_HOST,
            context_size=TRAINING_CONTEXT_SIZE,
            sequence_length=self.sequence_length,
        )
        partition_seconds = time.perf_counter() - started
        with self._collective():
            refs = []
            for host, shard in zip(self.hosts, shards, strict=True):
                request = host.request.options(num_returns=GPUS_PER_HOST)
                refs.extend(request.remote("train_batch", {"step": step, "shards": shard}))
            metrics, actions = collected_update(self._reports(refs, expected_step=step))
            self.step = step
            elapsed = time.perf_counter() - started
            return {
                **metrics,
                "policy_lr": self.options.optimizer.learning_rate,
                "adam_lr": self.options.optimizer.adam_lr,
                "partition_seconds": partition_seconds,
                "learner_wall_seconds": elapsed,
                "wall_tokens_per_second": metrics["nonpadding"] / elapsed,
                "wall_trained_tokens_per_second": metrics["trained_tokens"] / elapsed,
            }, actions

    def save(self, path: str) -> str:
        """Return the concrete checkpoint directory after every rank has finished writing."""
        with self._collective():
            rows = self._reports(
                self.request("save", {"path": path, "verify_continuation": self.verify_continuation}),
                expected_step=self.step,
            )
            (checkpoint,) = {row["path"] for row in rows}
            return checkpoint

    def restore(self, path: str) -> int:
        """Replace the learner and return the checkpoint's completed update count."""
        with self._collective():
            rows = self._reports(self.request("restore", {"path": path}), expected_step=None)
            self.step = int(rows[0]["step"])
            return self.step

    def shutdown(self) -> None:
        """Drain and stop the learner ranks without releasing SkyRL's placement group."""
        if self.hosts:
            try:
                ray.get(self.request("shutdown", {}), timeout=self.startup_timeout)
            finally:
                self.kill_actors()

    def kill_actors(self) -> None:
        """Force teardown of every owned actor, including after a partial startup."""
        self.hosts.clear()
        self.step = None
        self._cleanup.close()
