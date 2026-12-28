# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One native learner rank for the Mochi PPO policy group."""

import logging
import time
from dataclasses import dataclass

import draccus
import jax
import numpy as np
import torch
from jax.experimental.multihost_utils import process_allgather
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.utils.multihost import barrier_sync
from skyrl_train.telemetry import WORKER_ROLE, process_telemetry
from skyrl_train.timing_observability import PhaseBreakdown

from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import GrugTrainState
from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID
from experiments.post_training.mochi_levanter.hero_optimizer import hero_optimizer
from experiments.post_training.mochi_levanter.initialization import (
    MOCHI_MODEL,
    configure_hero_runtime,
    initialize_mesh,
    load_mochi,
    verify_expert_transport,
)
from experiments.post_training.mochi_levanter.learner import (
    _BATCH_AXES,
    LearnerConfig,
    Objective,
    initialize_learner,
    make_update,
)
from experiments.post_training.mochi_levanter.learner_process import TRAINING_GPUS, LearnerOptions, UpdateReport, serve
from experiments.post_training.mochi_levanter.objective import PolicyConfig
from experiments.post_training.mochi_levanter.recovery import ContinuationCheck, restore_learner, save_learner
from experiments.post_training.mochi_levanter.replay import PackedBatch, pack_rank
from experiments.post_training.mochi_levanter.training_observability import ppo_timing, record_ppo_memory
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
        case "verify":
            (report,) = sender.verify(*args, model=model, version=version)
        case "shutdown":
            (report,) = sender.shutdown()
        case method:
            raise ValueError(f"Unknown publication method {method}")
    return report


def _put_rank(batch: PackedBatch, mesh: Mesh) -> PackedBatch:
    count, rows, width = batch.tokens.shape
    if not count or rows != 1 or width % mesh.shape["context"] or mesh.local_mesh.size != 1:
        raise ValueError("Expected one local row per microbatch with even context shards on one GPU")

    def place(array):
        # A full row of IDs supplies next-token labels across CP boundaries. Large
        # route and top-k channels stay on the local context shard throughout.
        axis = None if array is batch.tokens else "context"
        shape = (count, mesh.shape["expert"], width, *array.shape[3:])
        sharding = NamedSharding(mesh, P(None, _BATCH_AXES, axis, *([None] * (array.ndim - 3))))
        return jax.make_array_from_process_local_data(sharding, array, global_shape=shape)

    return jax.tree.map(place, batch)


@dataclass(frozen=True)
class _TokenCounts:
    tokens: int
    trained_tokens: int
    longest_document: int


def _global_token_counts(batch: PackedBatch) -> _TokenCounts:
    counts = process_allgather(
        np.array(
            [
                np.count_nonzero(batch.segment_ids >= 0),
                batch.position_ids.max() + 1,
                np.count_nonzero(batch.loss_mask > 0),
                np.count_nonzero(~np.isfinite(batch.loss_mask) | (batch.loss_mask < 0)),
            ],
            dtype=np.int32,
        )
    )
    if not counts[:, 2].any() or counts[:, 3].any():
        raise ValueError("The global batch needs finite nonnegative loss weights and a positive denominator")
    return _TokenCounts(
        tokens=int(counts[:, 0].sum()),
        trained_tokens=int(counts[:, 2].sum()),
        longest_document=int(counts[:, 1].max()),
    )


def _record_device_memory(step: int, memory: dict[str, int]) -> None:
    try:
        device_memory = torch.cuda.mem_get_info(0)
    except RuntimeError:
        logging.warning("CUDA free memory unavailable on learner rank %d", jax.process_index(), exc_info=True)
        device_memory = None
    record_ppo_memory(
        rank=jax.process_index(),
        step=step,
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        stats=memory,
        device_memory=device_memory,
    )


def _update_report(
    state: GrugTrainState,
    metrics: dict,
    batch: PackedBatch,
    *,
    compile_time: float,
    elapsed: float,
    recovery_time: float | None,
    counts: _TokenCounts,
    memory: dict[str, int],
) -> dict[str, float]:
    peak = memory["peak_bytes_in_use"] / 1024**3
    stats = process_allgather(np.asarray([compile_time, elapsed, peak, recovery_time or 0.0], np.float32))
    compile_seconds, update_seconds, peak_gib, recovery_seconds = map(float, stats.max(axis=0))
    report = {
        "step": int(state.step),
        "loss": float(metrics["loss"]),
        "grad_norm": float(metrics["grad_norm"]),
        "policy_entropy": float(metrics["policy_entropy"]),
        "replayed_tokens": int(metrics["replayed_tokens"]),
        "dropped": int(np.asarray(metrics["dropped"]).sum(dtype=np.int64)),
        "loss_tokens": int(metrics["loss_tokens"]),
        "nonfinite_loss_tokens": int(metrics["nonfinite_loss_tokens"]),
        "nonfinite_grad": int(metrics["nonfinite_grad"]),
        "nonpadding": counts.tokens,
        "trained_tokens": counts.trained_tokens,
        "longest_document": counts.longest_document,
        "microbatches": int(batch.tokens.shape[0]),
        "peak_gib": peak_gib,
        "compile_seconds": compile_seconds,
        "update_seconds": update_seconds,
        "tokens_per_second": counts.tokens / update_seconds,
        "trained_tokens_per_second": counts.trained_tokens / update_seconds,
    }
    if recovery_time is not None:
        report.update(continuation_verified=1, recovery_seconds=recovery_seconds)
    if report["loss_tokens"] != counts.trained_tokens:
        raise RuntimeError(f"Native PPO action count differs from the host count: {report}")
    # Constant rewards can give every RLOO action zero advantage. The policy group rejects
    # nonfinite losses and gradients after it gathers every rank's flags.
    if report["dropped"] or report["grad_norm"] < 0:
        raise RuntimeError(f"Invalid PPO update at step {report['step']}: {report}")
    return report


def _scored(values: jax.Array, batch: PackedBatch) -> tuple[np.ndarray, ...]:
    return tuple(row[mask > 0] for row, mask in zip(np.asarray(values), batch.loss_mask, strict=True))


def _train_step(
    state: GrugTrainState,
    batch: PackedBatch,
    *,
    update,
    mesh: Mesh,
    timeout: int,
    continuation: ContinuationCheck | None,
    timing: PhaseBreakdown,
) -> tuple[GrugTrainState, UpdateReport]:
    with timing.span("levanter_stage"):
        staged = jax.block_until_ready(_put_rank(batch, mesh))
    counts = _global_token_counts(batch)
    with timing.span("levanter_compile"):
        started = time.perf_counter()
        compiled = update.lower(state, staged).compile()
        compile_time = time.perf_counter() - started

    def local_update(state, inputs):
        updated, metrics = compiled(state, inputs)
        # This process owns a single context shard. Compare that same shard on
        # continuation and never materialize the global score tensor on host.
        metrics["action_log_probs"] = metrics["action_log_probs"].addressable_data(0)
        metrics["nonfinite_loss"] = metrics["nonfinite_loss"].addressable_data(0)
        return updated, metrics

    barrier_sync(timeout=timeout)
    with timing.span("levanter_update"):
        started = time.perf_counter()
        state, metrics = jax.block_until_ready(local_update(state, staged))
        elapsed = time.perf_counter() - started
    recovery_time = None
    if continuation is not None:
        with timing.span("levanter_recovery"):
            started = time.perf_counter()
            state, metrics = continuation.verify(state, metrics, batch=staged, update=local_update)
            recovery_time = time.perf_counter() - started
    memory = jax.local_devices()[0].memory_stats()
    report = _update_report(
        state,
        metrics,
        staged,
        compile_time=compile_time,
        elapsed=elapsed,
        recovery_time=recovery_time,
        counts=counts,
        memory=memory,
    )
    result = UpdateReport(
        rank=jax.process_index(),
        step=int(state.step),
        metrics=report,
        action_log_probs=_scored(metrics["action_log_probs"], batch),
        # Copy per-token loss flags to the host only for an update that has a nonfinite loss token.
        nonfinite_loss=_scored(metrics["nonfinite_loss"], batch) if report["nonfinite_loss_tokens"] else None,
    )
    if timing.enabled:
        _record_device_memory(report["step"], memory)
    return state, result


class TrainingWorker:
    """Keep one authoritative, donated learner state for updates and publication."""

    def __init__(self):
        self.state: GrugTrainState | None = None
        self.sender: HeroSender | None = None
        self.continuation: ContinuationCheck | None = None

    def initialize(
        self,
        *,
        coordinator_address: str,
        rank: int,
        world_size: int,
        timeout_seconds: int,
        options: LearnerOptions,
    ) -> dict:
        if self.state is not None or world_size not in TRAINING_GPUS:
            raise ValueError(f"Expected a fresh Mochi learner on one of {TRAINING_GPUS} GPUs")
        self.timeout = timeout_seconds
        self.policy_train_spans = options.policy_train_spans
        self.config = LearnerConfig(
            objective=Objective.PPO,
            policy=PolicyConfig(temperature=options.temperature),
            optimizer=hero_optimizer(options.optimizer),
            total_steps=options.total_steps,
            # Hero stages the entire optimizer state, including Muon momentum.
            offload_optimizer=options.optimizer.offload_momentum,
        )
        self.provenance = {
            **options.provenance,
            "export": MOCHI_EXPORT_ID,
            "learner": digest(draccus.encode(self.config)),
        }
        configure_hero_runtime()
        jax.distributed.initialize(
            coordinator_address=coordinator_address,
            num_processes=world_size,
            process_id=rank,
            local_device_ids=[0],
            initialization_timeout=timeout_seconds,
        )
        mesh = initialize_mesh(world_size)
        if (
            jax.local_device_count() != 1
            or torch.cuda.device_count() != 1
            or mesh.devices.flat[rank] != jax.local_devices()[0]
        ):
            raise RuntimeError("The learner rank must match its sole visible GPU in the compact Hero mesh")
        with jax.set_mesh(mesh):
            verify_expert_transport(mesh)
            self.state = jax.block_until_ready(initialize_learner(load_mochi(mesh), self.config))
            self.update = make_update(self.config, monitor=True)
            self.sender = HeroSender(self.state.params, mesh)
        return {
            "rank": rank,
            "step": int(self.state.step),
            "participant": self.sender.rank,
            "device": str(torch.cuda.get_device_properties(0).uuid),
        }

    def _shutdown(self) -> None:
        if self.sender is not None:
            self.sender.shutdown()
            self.sender = None
            self.state = None
        if jax.distributed.is_initialized():
            jax.distributed.shutdown()

    def _save(self, path: str, *, verify_continuation: bool) -> dict:
        assert self.sender is not None and self.state is not None
        step = int(self.state.step)
        checkpoint = save_learner(path, self.state, provenance=self.provenance)
        if verify_continuation and step < self.config.total_steps:
            self.continuation = ContinuationCheck(checkpoint, self.config, self.provenance)
        return {"rank": self.sender.rank, "step": step, "path": checkpoint}

    def _restore(self, path: str) -> dict:
        assert self.sender is not None and self.state is not None
        # Release the previous optimizer and model before allocating replacements.
        jax.tree.map(lambda x: x.delete(), self.state)
        self.state = None
        self.sender.sent_version = None
        self.continuation = None
        self.state = restore_learner(
            path, self.sender.mesh, self.config, provenance=self.provenance, model_config=MOCHI_MODEL
        )
        return {"rank": self.sender.rank, "step": int(self.state.step)}

    def _train_batch(self, payload: dict) -> UpdateReport:
        assert self.sender is not None and self.state is not None
        mesh = self.sender.mesh
        rank = self.sender.rank
        step = int(self.state.step)
        with ppo_timing(rank=rank, step=payload["step"], enabled=self.policy_train_spans) as timing:
            if payload["step"] != step + 1 or step >= self.config.total_steps:
                raise ValueError(f"Unexpected PPO request {payload['step']} after learner step {step}")
            context = mesh.shape["context"]
            with timing.span("levanter_pack"):
                batch = pack_rank(payload["batch"], model=MOCHI_MODEL, context_rank=rank % context, context_size=context)
            self.state, report = _train_step(
                self.state,
                batch,
                update=self.update,
                mesh=mesh,
                timeout=self.timeout,
                continuation=self.continuation,
                timing=timing,
            )
            self.continuation = None
            return report

    def __call__(self, method: str, payload: dict):
        if method == "initialize":
            return self.initialize(**payload)
        if method == "shutdown":
            return self._shutdown()
        if self.state is None or self.sender is None:
            raise RuntimeError("Initialize the learner before sending requests")
        with jax.set_mesh(self.sender.mesh):
            match method:
                case "barrier":
                    jax.block_until_ready(self.state)
                    barrier_sync(timeout=self.timeout)
                    return None
                case "publication":
                    return publish(self.sender, payload, model=self.state.params, version=int(self.state.step))
                case "save":
                    return self._save(payload["path"], verify_continuation=payload["verify_continuation"])
                case "restore":
                    return self._restore(payload["path"])
                case "train_batch":
                    return self._train_batch(payload)
        raise ValueError(f"Unexpected learner request {method}")


if __name__ == "__main__":
    logging.basicConfig()
    logging.getLogger("experiments.post_training.mochi_levanter.recovery").setLevel(logging.INFO)
    with process_telemetry(WORKER_ROLE):
        serve(TrainingWorker())
