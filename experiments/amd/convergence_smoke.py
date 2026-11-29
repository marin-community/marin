# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real-data convergence smoke gate for AMD MI355X Grug MoE trainers.

Trains a small June-family MoE (default: d768, 8 layers, 256 experts top-4, 6:1 GQA) on a real flat Levanter cache
for a bounded step count and fails non-zero if training does not converge below the configured loss ceiling or if
router z-loss runs away.

Works with the upstream June trainer by default, or any trainer module exposing ``GrugRunConfig``,
``GrugTrainerConfig``, and ``_run_grug_local`` via ``--trainer``::

    python -m experiments.amd.convergence_smoke \\
        --data-root /work/.../snowball_v2_subset20 \\
        --trainer experiments.june_tpu_67b_a2b.moe.train \\
        --steps 110 --max-min-loss 6.5 --max-router-z-loss 500
"""

import argparse
import dataclasses
import importlib
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jmp
from fray.cluster import ResourceConfig
from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.distributed import DistributedConfig
from levanter.tracker.json_logger import JsonLoggerConfig
from levanter.tracker.tracker import NoopTracker, Tracker, TrackerConfig
from levanter.trainer import TrainerConfig
from rigging.log_setup import configure_logging

from experiments.june_tpu_67b_a2b.moe.heuristic_muonh import MoeMuonHHeuristic
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig
from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

DEFAULT_TRAINER = "experiments.june_tpu_67b_a2b.moe.train"
DEFAULT_TRAIN_CACHE = "snowball_phase0"
DEFAULT_HIDDEN_DIM = 768
DEFAULT_SEQ_LEN = 8192
DEFAULT_SLIDING_WINDOW = 2048
DEFAULT_BATCH_SIZE = 64
DEFAULT_STEPS = 110
DEFAULT_HORIZON_STEPS = 2000
DEFAULT_MIN_LR_RATIO = 0.05
DEFAULT_EXPERT_AXIS = 8
DEFAULT_POOLED_TRANSPORT_CAPACITY_FACTOR = 1.1
DEFAULT_MOE_IMPLEMENTATION = "ring_filtered"
DEFAULT_MAX_MIN_LOSS = 6.5
DEFAULT_MAX_ROUTER_Z_LOSS = 500.0
DEFAULT_FINAL_WINDOW = 10


class ConvergenceFailure(RuntimeError):
    """Raised when a smoke run fails its convergence or stability thresholds."""


@dataclass(frozen=True)
class ConvergenceGate:
    """Thresholds a convergence smoke run must satisfy."""

    min_steps: int
    max_min_loss: float
    max_final_loss: float | None = None
    final_window: int = DEFAULT_FINAL_WINDOW
    max_router_z_loss: float | None = None

    def __post_init__(self) -> None:
        if self.min_steps <= 0:
            raise ValueError(f"min_steps must be positive, got {self.min_steps}")
        if self.final_window <= 0:
            raise ValueError(f"final_window must be positive, got {self.final_window}")
        if not math.isfinite(self.max_min_loss):
            raise ValueError(f"max_min_loss must be finite, got {self.max_min_loss}")
        if self.max_final_loss is not None and not math.isfinite(self.max_final_loss):
            raise ValueError(f"max_final_loss must be finite, got {self.max_final_loss}")
        if self.max_router_z_loss is not None and not math.isfinite(self.max_router_z_loss):
            raise ValueError(f"max_router_z_loss must be finite, got {self.max_router_z_loss}")


@dataclass(frozen=True)
class ConvergenceSummary:
    """Aggregated convergence metrics from a smoke run."""

    steps_logged: int
    min_loss: float
    min_loss_step: int
    final_window_loss: float
    max_router_z_loss: float | None
    max_router_z_loss_step: int | None


def evaluate_convergence(
    losses: Sequence[tuple[int, float]],
    router_z_losses: Sequence[tuple[int, float]],
    gate: ConvergenceGate,
) -> tuple[ConvergenceSummary, list[str]]:
    """Summarize logged loss and router z-loss histories and list any gate violations."""
    failures: list[str] = []
    if not losses:
        return (
            ConvergenceSummary(
                steps_logged=0,
                min_loss=math.nan,
                min_loss_step=-1,
                final_window_loss=math.nan,
                max_router_z_loss=None,
                max_router_z_loss_step=None,
            ),
            [f"no training loss logged (required at least {gate.min_steps} steps)"],
        )

    ordered_losses = sorted(losses, key=lambda item: item[0])
    non_finite_loss = [(step, val) for step, val in ordered_losses if not math.isfinite(val)]
    if non_finite_loss:
        first_step, first_val = non_finite_loss[0]
        failures.append(f"non-finite train/loss={first_val} at step {first_step} ({len(non_finite_loss)} total)")

    finite_losses = [(step, val) for step, val in ordered_losses if math.isfinite(val)]
    if len(finite_losses) < gate.min_steps:
        failures.append(f"logged only {len(finite_losses)} finite loss steps (required >= {gate.min_steps})")

    if finite_losses:
        min_loss_step, min_loss = min(finite_losses, key=lambda item: item[1])
        tail = finite_losses[-gate.final_window :]
        final_window_loss = sum(val for _, val in tail) / len(tail)
        if min_loss > gate.max_min_loss:
            failures.append(
                f"min train/loss={min_loss:.4f} (step {min_loss_step}) exceeded max_min_loss={gate.max_min_loss:.4f}"
            )
        if gate.max_final_loss is not None and final_window_loss > gate.max_final_loss:
            failures.append(
                f"trailing {len(tail)}-step mean train/loss={final_window_loss:.4f} "
                f"exceeded max_final_loss={gate.max_final_loss:.4f}"
            )
    else:
        min_loss_step, min_loss, final_window_loss = -1, math.nan, math.nan

    max_z: float | None = None
    max_z_step: int | None = None
    if router_z_losses:
        ordered_z = sorted(router_z_losses, key=lambda item: item[0])
        non_finite_z = [(step, val) for step, val in ordered_z if not math.isfinite(val)]
        if non_finite_z:
            first_step, first_val = non_finite_z[0]
            failures.append(f"non-finite router_z_loss={first_val} at step {first_step}")
        finite_z = [(step, val) for step, val in ordered_z if math.isfinite(val)]
        if finite_z:
            max_z_step, max_z = max(finite_z, key=lambda item: item[1])
            if gate.max_router_z_loss is not None and max_z > gate.max_router_z_loss:
                failures.append(
                    f"max router_z_loss={max_z:.2f} (step {max_z_step}) "
                    f"exceeded max_router_z_loss={gate.max_router_z_loss:.2f}"
                )

    summary = ConvergenceSummary(
        steps_logged=len(finite_losses),
        min_loss=min_loss,
        min_loss_step=min_loss_step,
        final_window_loss=final_window_loss,
        max_router_z_loss=max_z,
        max_router_z_loss_step=max_z_step,
    )
    return summary, failures


def assert_convergence(
    losses: Sequence[tuple[int, float]],
    router_z_losses: Sequence[tuple[int, float]],
    gate: ConvergenceGate,
) -> ConvergenceSummary:
    """Return the convergence summary or raise :class:`ConvergenceFailure` on any violation."""
    summary, failures = evaluate_convergence(losses, router_z_losses, gate)
    if failures:
        raise ConvergenceFailure("; ".join(failures))
    return summary


class MetricRecorder:
    """Collects per-step scalar training losses and router z-losses from a tracker."""

    def __init__(self) -> None:
        self.losses: list[tuple[int, float]] = []
        self.router_z_losses: list[tuple[int, float]] = []

    def record(self, metrics: Mapping[str, Any], step: int | None) -> None:
        if step is None:
            return
        if "train/loss" in metrics:
            self.losses.append((int(step), float(metrics["train/loss"])))
        if "train/router/router_z_loss" in metrics:
            self.router_z_losses.append((int(step), float(metrics["train/router/router_z_loss"])))


class RecordingTracker(Tracker):
    name: str = "convergence_smoke_recorder"

    def __init__(self, recorder: MetricRecorder):
        self._recorder = recorder

    def log_hyperparameters(self, hparams: dict[str, Any]) -> None:
        del hparams

    def log(self, metrics: Mapping[str, Any], *, step: int | None, commit: bool | None = None) -> None:
        del commit
        self._recorder.record(metrics, step)

    def log_summary(self, metrics: dict[str, Any]) -> None:
        del metrics

    def log_artifact(self, artifact_path, *, name: str | None = None, type: str | None = None) -> None:
        del artifact_path, name, type

    def finish(self) -> None:
        pass


@dataclass
class RecordingTrackerConfig(TrackerConfig):
    recorder: MetricRecorder

    def init(self, run_id: str | None) -> Tracker:
        del run_id
        if jax.process_index() != 0:
            return NoopTracker()
        return RecordingTracker(self.recorder)


def build_model_config(
    *,
    hidden_dim: int,
    seq_len: int,
    sliding_window: int,
    attention_implementation: str | None,
    moe_implementation: str,
    pooled_transport_capacity_factor: float,
) -> GrugModelConfig:
    heuristic = MoeMuonHHeuristic(min_lr_ratio=DEFAULT_MIN_LR_RATIO)
    base = heuristic.build_model_config(hidden_dim, seq_len=seq_len)
    return dataclasses.replace(
        base,
        disable_pko=True,
        disable_long_rope=True,
        sliding_window=sliding_window,
        use_array_stacked_blocks=True,
        attention_implementation=attention_implementation,
        moe_implementation=moe_implementation,
        pooled_transport_capacity_factor=pooled_transport_capacity_factor,
    )


def build_optimizer_config(
    *,
    hidden_dim: int,
    seq_len: int,
    batch_size: int,
    horizon_steps: int,
    lr_scale: float,
) -> GrugMoeMuonHConfig:
    heuristic = MoeMuonHHeuristic(min_lr_ratio=DEFAULT_MIN_LR_RATIO)
    base = heuristic.build_muonh_config(batch_size, float(horizon_steps * batch_size * seq_len), hidden_dim, seq_len)
    return dataclasses.replace(
        base,
        schedule_num_train_steps_override=horizon_steps,
        learning_rate=base.learning_rate * lr_scale,
        adam_lr=base.adam_lr * lr_scale,
    )


def build_data_config(data_root: str, train_cache: str) -> LmDataConfig:
    component = DatasetComponent(
        source=None,
        cache_dir=os.path.join(data_root, train_cache),
        format=TextLmDatasetFormat(),
        tags=[train_cache],
        flat_cache=True,
    )
    return LmDataConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        components={train_cache: component},
        train_weights=[(0, {train_cache: 1.0})],
        shuffle=True,
        auto_build_caches=False,
    )


def run_smoke(args: argparse.Namespace) -> ConvergenceSummary | None:
    if args.gpus_per_node is not None:
        DistributedConfig(local_device_ids=list(range(args.gpus_per_node))).initialize()
    trainer_module = importlib.import_module(args.trainer)
    recorder = MetricRecorder()
    trainer = TrainerConfig(
        id=args.run_id,
        seed=args.seed,
        train_batch_size=args.batch_size,
        num_train_steps=args.steps,
        mp=jmp.get_policy(f"params=float32,compute={args.compute_dtype},output={args.compute_dtype}"),
        tracker=(JsonLoggerConfig(), RecordingTrackerConfig(recorder)),
        log_dir=args.log_dir,
        use_explicit_mesh_axes=True,
        require_accelerator=not args.allow_cpu,
        allow_nondivisible_batch_size=False,
        distributed=DistributedConfig(initialize_jax_distributed=args.gpus_per_node is None),
    )
    config = trainer_module.GrugRunConfig(
        model=build_model_config(
            hidden_dim=args.hidden_dim,
            seq_len=args.seq_len,
            sliding_window=args.sliding_window,
            attention_implementation=args.attention,
            moe_implementation=args.moe_impl,
            pooled_transport_capacity_factor=args.pooled_transport_capacity_factor,
        ),
        data=build_data_config(args.data_root, args.train_cache),
        resources=ResourceConfig(),
        optimizer=build_optimizer_config(
            hidden_dim=args.hidden_dim,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            horizon_steps=args.horizon_steps,
            lr_scale=args.lr_scale,
        ),
        trainer=trainer_module.GrugTrainerConfig(
            trainer=trainer,
            data_seed=args.data_seed,
            expert_axis_size=args.expert_axis,
            replica_axis_size=args.replica_axis,
            save_checkpoints=False,
            diagnose_numerics=True,
        ),
        eval=None,
    )
    trainer_module._run_grug_local(config)
    if jax.process_index() != 0:
        return None
    gate = ConvergenceGate(
        min_steps=args.min_steps or args.steps,
        max_min_loss=args.max_min_loss,
        max_final_loss=args.max_final_loss,
        final_window=args.final_window,
        max_router_z_loss=args.max_router_z_loss,
    )
    summary = assert_convergence(recorder.losses, recorder.router_z_losses, gate)
    logger.info(
        "convergence smoke PASSED: steps=%d min_loss=%.4f (step %d) final_window=%.4f max_router_z_loss=%s",
        summary.steps_logged,
        summary.min_loss,
        summary.min_loss_step,
        summary.final_window_loss,
        f"{summary.max_router_z_loss:.2f} (step {summary.max_router_z_loss_step})"
        if summary.max_router_z_loss is not None
        else "n/a",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, help="Directory or prefix holding the flat training cache.")
    parser.add_argument("--train-cache", default=DEFAULT_TRAIN_CACHE)
    parser.add_argument("--trainer", default=DEFAULT_TRAINER, help="Dotted module path of the Grug trainer to gate.")
    parser.add_argument("--run-id", default="amd-convergence-smoke")
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--sliding-window", type=int, default=DEFAULT_SLIDING_WINDOW)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--horizon-steps", type=int, default=DEFAULT_HORIZON_STEPS)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--compute-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--expert-axis", type=int, default=DEFAULT_EXPERT_AXIS)
    parser.add_argument("--replica-axis", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=None, help="Bind local device IDs 0..N-1 for Slurm.")
    parser.add_argument("--attention", default=None, help="Attention implementation (None uses backend default).")
    parser.add_argument("--moe-impl", default=DEFAULT_MOE_IMPLEMENTATION)
    parser.add_argument("--pooled-transport-capacity-factor", type=float, default=DEFAULT_POOLED_TRANSPORT_CAPACITY_FACTOR)
    parser.add_argument("--max-min-loss", type=float, default=DEFAULT_MAX_MIN_LOSS)
    parser.add_argument("--max-final-loss", type=float, default=None)
    parser.add_argument("--final-window", type=int, default=DEFAULT_FINAL_WINDOW)
    parser.add_argument("--max-router-z-loss", type=float, default=DEFAULT_MAX_ROUTER_Z_LOSS)
    parser.add_argument("--min-steps", type=int, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--log-dir", default="logs")
    return parser


def main() -> None:
    configure_logging(logging.INFO)
    run_smoke(build_parser().parse_args())


if __name__ == "__main__":
    main()
