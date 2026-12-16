# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Multi-hour soak run of the June 67B-A2B model on MI355X: the production shape at 8,192 tokens per sequence on
real data, with checkpoints, evals and W&B, to find failures that only appear over hours.

Each device does the work of a 64-GPU run at June's 4,096-sequence batch: ``SEQUENCES_PER_DEVICE`` = 64 sequences per
step, by default as 8 microbatches of 8, with ZeRO-1, so on 2 x 8 GPUs a step is 1,024 sequences. The learning
rate warms up and decays over ``--horizon-steps``, so the run spends most of its time near the peak rather than in
June's 100B-token warmup.

Launch one process per node from the repository root, after ``jax.distributed`` can find the Slurm job::

    srun --ntasks-per-node=1 python -m experiments.amd.june_67b_a2b.soak --run-id ID --steps N --horizon-steps N \\
        --checkpoint-minutes M --milestone-every N --eval-every N --caches-json FILE --validation-root DIR --output-root DIR
"""

import argparse
import dataclasses
import logging
import os
from datetime import timedelta
from pathlib import Path

import jax
import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfileOptionsConfig, ProfilerConfig, XprofUploadConfig
from levanter.callbacks.watch import WatchConfig
from levanter.distributed import DistributedConfig
from levanter.tensorstore_serialization import TensorStoreWriteConfig
from levanter.tracker.json_logger import JsonLoggerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b.checkpoint_policy import snowball_checkpointer
from experiments.amd.june_67b_a2b.launch_env import check_launch_env
from experiments.amd.june_67b_a2b.run_config import POOLED_TRANSPORT_CAPACITY_FACTOR, preset
from experiments.amd.june_67b_a2b.snowball_data import snowball_data_config
from experiments.amd.june_67b_a2b.train import GrugRunConfig, GrugTrainerConfig, _run_grug_local
from experiments.june_tpu_67b_a2b.moe.heuristic_muonh import MoeMuonHHeuristic
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig
from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig
from experiments.june_tpu_67b_a2b.moe.synthetic_benchmark import SNOWBALL_HIDDEN_DIM
from experiments.june_tpu_67b_a2b.moe.train import GrugEvalConfig

logger = logging.getLogger(__name__)

SEQ_LEN = 8192
ATTENTION = "gpu_pallas_triton_flash"
GPUS_PER_NODE = 8
EXPERT_AXIS = 8
SEQUENCES_PER_DEVICE = 64
SEED = 0
MIN_LR_RATIO = 0.05
STEP_TIMEOUT = 600.0
KEEP_LAST_TEMPORARY_CHECKPOINTS = 3
# Host memory a save may stage per process; with 300 GiB a 67B save blocks training for about 1.5 min, not 11.
MAX_STAGED_HOST_BYTES = 300 * 1024**3
# With that budget each process commits every chunk separately; both processes wait on one OCDBT manifest lock.
LOCK_ACQUIRE_TIMEOUT = "10m"

WANDB_PROJECT = "marin_moe"
WANDB_GROUP = "amd-snowball-soak"

_HEURISTIC = MoeMuonHHeuristic(min_lr_ratio=MIN_LR_RATIO)
# June 67B phase A's beta2 and Adam epsilon.
JUNE_BETA2 = 0.95
JUNE_EPSILON = 5.30e-15


def batch_size(nodes: int) -> int:
    return nodes * GPUS_PER_NODE * SEQUENCES_PER_DEVICE


def build_model(capacity_factor: float, transport_capacity_factor: float) -> tuple[GrugModelConfig, str]:
    """June's production model at SEQ_LEN and its mixed-precision policy, at the given expert capacities."""
    model, mp = preset("full", SEQ_LEN)
    return (
        dataclasses.replace(
            model,
            attention_implementation=ATTENTION,
            capacity_factor=capacity_factor,
            pooled_transport_capacity_factor=transport_capacity_factor,
        ),
        mp,
    )


def build_optimizer(batch: int, horizon_steps: int) -> GrugMoeMuonHConfig:
    base = _HEURISTIC.build_muonh_config(batch, float(horizon_steps * batch * SEQ_LEN), SNOWBALL_HIDDEN_DIM, SEQ_LEN)
    return dataclasses.replace(base, schedule_num_train_steps_override=horizon_steps)


def june_optimizer(args: argparse.Namespace) -> GrugMoeMuonHConfig:
    """June phase A's MuonH (beta2 0.95, epsilon 5.30e-15, no clipping, RMSNorm scales to Adam) at the given peak
    LRs, warming up over ``--warmup-steps`` and decaying linearly to 5% over ``--horizon-steps``."""
    base = build_optimizer(args.batch_size or batch_size(args.nodes), args.horizon_steps)
    return dataclasses.replace(
        base,
        learning_rate=args.muonh_lr,
        adam_lr=args.adam_lr,
        warmup=args.warmup_steps,
        beta2=JUNE_BETA2,
        epsilon=JUNE_EPSILON,
        max_grad_norm=None,
        rmsnorm_to_adam=True,
    )


def soak_config(args: argparse.Namespace) -> GrugRunConfig:
    batch = args.batch_size or batch_size(args.nodes)
    checkpoint_dir = os.path.join(args.output_root, args.run_id)
    model, mp = build_model(args.capacity_factor, args.transport_capacity_factor)
    trainer = TrainerConfig(
        id=args.run_id,
        seed=SEED,
        train_batch_size=batch,
        num_train_steps=args.steps,
        mp=jmp.get_policy(mp),
        tracker=(
            WandbConfig(
                project=WANDB_PROJECT,
                group=WANDB_GROUP,
                name=args.run_id,
                tags=["moe", "mi355x", "vultr", "soak", f"d{SNOWBALL_HIDDEN_DIM}"],
            ),
            JsonLoggerConfig(),
        ),
        log_dir=Path(args.log_dir),
        profiler=ProfilerConfig(
            enabled=args.profile_steps > 0,
            start_step=args.profile_start,
            num_steps=args.profile_steps,
            upload=XprofUploadConfig(enabled=False),
            # HLO protos let trace tools attribute kernels to HLO ops.
            profile_options=ProfileOptionsConfig(enable_hlo_proto=True, python_tracer_level=0),
        ),
        # Gradient and parameter norms need memory the 67B step does not have at 8 microbatches of 8 per device.
        watch=WatchConfig(interval=0),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        distributed=DistributedConfig(initialize_jax_distributed=False),
        checkpointer=dataclasses.replace(
            snowball_checkpointer(
                checkpoint_dir,
                save_interval=timedelta(minutes=args.checkpoint_minutes),
                keep_last_temporary=KEEP_LAST_TEMPORARY_CHECKPOINTS,
                milestone_every=args.milestone_every,
            ),
            write=TensorStoreWriteConfig(
                max_staged_host_bytes=MAX_STAGED_HOST_BYTES, lock_acquire_timeout=LOCK_ACQUIRE_TIMEOUT
            ),
        ),
    )
    return GrugRunConfig(
        model=model,
        data=snowball_data_config(
            caches_json=args.caches_json, validation_root=args.validation_root, cooldown_upweight=1.0
        ),
        resources=ResourceConfig(),
        optimizer=build_optimizer(batch, args.horizon_steps) if args.muonh_lr is None else june_optimizer(args),
        trainer=GrugTrainerConfig(
            trainer=trainer,
            expert_axis_size=EXPERT_AXIS,
            replica_axis_size=args.nodes,
            microbatches=args.microbatches,
            zero1=True,
            z_loss_weight=args.z_loss_weight,
            diagnose_numerics=True,
            step_timeout=STEP_TIMEOUT,
            save_checkpoints=not args.benchmark,
            log_group_norms=args.log_group_norms,
        ),
        eval=(
            None
            if args.benchmark
            else GrugEvalConfig(
                eval_batch_size=args.eval_batch_size,
                steps_per_eval=args.eval_every,
                max_eval_batches=args.max_eval_batches,
                eval_current=True,
                eval_ema=False,
            )
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--horizon-steps", type=int, required=True, help="Steps of the warmup-and-decay schedule.")
    parser.add_argument("--checkpoint-minutes", type=float, required=True, help="Minutes between temporary saves.")
    parser.add_argument("--milestone-every", type=int, required=True, help="Steps between permanent checkpoints.")
    parser.add_argument("--eval-every", type=int, required=True)
    parser.add_argument("--caches-json", required=True, help="Source-to-store map written by build_caches.py.")
    parser.add_argument("--validation-root", required=True)
    parser.add_argument("--output-root", required=True, help="Checkpoints go to <output-root>/<run id>.")
    parser.add_argument("--nodes", type=int, default=2, help="One replica per node.")
    parser.add_argument("--batch-size", type=int, help="Global batch in sequences (default: 64 per GPU).")
    parser.add_argument("--microbatches", type=int, default=8, help="Microbatches per step (16 halves the activations).")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-eval-batches", type=int, default=4)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--profile-steps", type=int, default=0, help="Profile this many steps (0 disables).")
    parser.add_argument("--profile-start", type=int, default=10, help="First profiled step.")
    parser.add_argument("--z-loss-weight", type=float, default=0.0, help="Weight of the logit z-loss (June used 1e-4).")
    parser.add_argument(
        "--capacity-factor", type=float, default=1.0, help="Expert-shard capacity, a multiple of Tlocal * K assignments."
    )
    parser.add_argument(
        "--transport-capacity-factor",
        type=float,
        default=POOLED_TRANSPORT_CAPACITY_FACTOR,
        help="Per-destination send capacity, a multiple of the expected hit rows.",
    )
    parser.add_argument("--benchmark", action="store_true", help="No checkpoint saves and no evals, for step timing.")
    parser.add_argument("--muonh-lr", type=float, help="June's optimizer at this MuonH/AdamH peak (see june_optimizer).")
    parser.add_argument("--adam-lr", type=float, help="Adam peak LR, with --muonh-lr.")
    parser.add_argument("--warmup-steps", type=int, help="Warmup steps, with --muonh-lr.")
    parser.add_argument("--log-group-norms", action="store_true", help="Log norms/ metrics per optimizer group.")
    args = parser.parse_args()
    if args.muonh_lr is not None and (args.adam_lr is None or args.warmup_steps is None):
        parser.error("--muonh-lr needs --adam-lr and --warmup-steps")

    configure_logging(logging.INFO)
    # Before any JAX call that starts the backend; without explicit ids JAX gives each process one GPU.
    DistributedConfig(local_device_ids=list(range(GPUS_PER_NODE))).initialize()
    check_launch_env(jax.process_count())
    config = soak_config(args)
    logger.info(
        "soak run %s batch %d optimizer %s", args.run_id, config.trainer.trainer.train_batch_size, config.optimizer
    )
    _run_grug_local(config)


if __name__ == "__main__":
    main()
