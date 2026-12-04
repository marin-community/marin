# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Training-step benchmark of the June 67B-A2B MoE model on MI355X nodes, on synthetic tokens.

Runs the soak run's model, optimiser and parallel layout (``experiments.amd.june_67b_a2b.soak``): sequences of 8,192
tokens, 64 sequences per GPU per step as 16 microbatches of 4, expert parallelism over the 8 GPUs of a node, one
replica per node, ZeRO-1. Every sequence is fresh uniform-random tokens, so no dataset is needed. Nothing is saved
and nothing is evaluated.

At the end process 0 logs the median of ``throughput/duration`` over steps ``FIRST_TIMED_STEP`` to the second-to-last
(the last step's duration is not a full step), the model TFLOP/s and MFU at that median, and each device's peak
memory. Every step's metrics are also in the JSON log under ``<log-dir>/<run-id>``.

Launch one process per node from the repository root (see ``benchmark.sbatch``)::

    srun --ntasks-per-node=1 python -m experiments.amd.june_67b_a2b.amd_benchmark.benchmark --steps 15
"""

import argparse
import logging
from pathlib import Path

import jax
import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks._metrics import log_throughput_summary
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import DirectDatasetComponent, LmDataConfig
from levanter.distributed import DistributedConfig
from levanter.tracker.json_logger import JsonLoggerConfig
from levanter.trainer import TrainerConfig
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b.launch_env import check_launch_env
from experiments.amd.june_67b_a2b.run_config import POOLED_TRANSPORT_CAPACITY_FACTOR, StepTimes
from experiments.amd.june_67b_a2b.soak import (
    GPUS_PER_NODE,
    SEED,
    SEQ_LEN,
    STEP_TIMEOUT,
    batch_size,
    build_model,
    build_optimizer,
)
from experiments.amd.june_67b_a2b.train import GrugRunConfig, GrugTrainerConfig, _run_grug_local
from experiments.june_tpu_67b_a2b.moe.synthetic_benchmark import report_memory, synthetic_examples
from experiments.june_tpu_67b_a2b.moe.train import _compute_flops

logger = logging.getLogger(__name__)

MICROBATCHES = 16
EXPERT_AXIS = 8
CAPACITY_FACTOR = 1.0
# Steps of the learning-rate schedule. It sets the learning rate only, not the work done per step.
HORIZON_STEPS = 5600
# Steps 0-2 include compilation, autotuning and warm-up; the reported median starts here.
FIRST_TIMED_STEP = 3
# The data mixture indexes examples in blocks of at most this many sequences.
MAX_SEQUENCES = 2**16 - 1


def benchmark_config(args: argparse.Namespace, nodes: int) -> GrugRunConfig:
    batch = batch_size(nodes)
    if args.steps * batch > MAX_SEQUENCES:
        raise ValueError(f"{args.steps} steps of {batch} sequences exceed {MAX_SEQUENCES} synthetic sequences")
    model, mp = build_model(CAPACITY_FACTOR, POOLED_TRANSPORT_CAPACITY_FACTOR)
    examples = synthetic_examples(args.steps * batch, SEQ_LEN, model.vocab_size)
    data = LmDataConfig(
        components={"synthetic": DirectDatasetComponent(datasets={"train": ListAsyncDataset(examples)})},
        tokenizer="passthrough",
        vocab_size=model.vocab_size,
        mixture_block_size=len(examples),
    )
    trainer = TrainerConfig(
        id=args.run_id,
        seed=SEED,
        train_batch_size=batch,
        num_train_steps=args.steps,
        mp=jmp.get_policy(mp),
        tracker=JsonLoggerConfig(),
        log_dir=Path(args.log_dir),
        watch=WatchConfig(interval=0),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        distributed=DistributedConfig(initialize_jax_distributed=False),
        checkpointer=CheckpointerConfig(base_path=str(Path(args.log_dir) / args.run_id / "checkpoints")),
        load_checkpoint=False,
        log_jaxprs=False,
        log_xla_hlo=False,
    )
    return GrugRunConfig(
        model=model,
        data=data,
        resources=ResourceConfig(),
        optimizer=build_optimizer(batch, HORIZON_STEPS),
        trainer=GrugTrainerConfig(
            trainer=trainer,
            expert_axis_size=EXPERT_AXIS,
            replica_axis_size=nodes,
            microbatches=MICROBATCHES,
            zero1=True,
            diagnose_numerics=True,
            step_timeout=STEP_TIMEOUT,
            save_checkpoints=False,
        ),
        eval=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--run-id", default="june67b-mi355x-benchmark")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()
    if args.steps <= FIRST_TIMED_STEP + 1:
        raise ValueError(
            f"--steps must exceed {FIRST_TIMED_STEP + 1}: steps {FIRST_TIMED_STEP} to the second-to-last are timed"
        )

    configure_logging(logging.INFO)
    # Before any JAX call that starts the backend; without explicit ids JAX gives each process one GPU.
    DistributedConfig(local_device_ids=list(range(GPUS_PER_NODE))).initialize()
    check_launch_env(jax.process_count())
    config = benchmark_config(args, nodes=jax.process_count())
    model, batch = config.model, config.trainer.trainer.train_batch_size
    flops_per_example, _ = _compute_flops(model_config=model)
    logger.info(
        "benchmark %s: %d nodes, batch %d x %d tokens, %d microbatches, model FLOPs per sequence %.4e",
        args.run_id,
        jax.process_count(),
        batch,
        SEQ_LEN,
        MICROBATCHES,
        flops_per_example,
    )

    step_times = StepTimes()
    tracker_log = logging.getLogger(JsonLoggerConfig.logger_name)
    tracker_log.addHandler(step_times)
    try:
        _run_grug_local(config)
    finally:
        tracker_log.removeHandler(step_times)
    # The last step logs a duration of about 0.1 s, not a full step, so the median ends before it.
    last_timed_step = args.steps - 2
    timed = {step: d for step, d in step_times.durations.items() if FIRST_TIMED_STEP <= step <= last_timed_step}
    if timed:
        log_throughput_summary(
            list(timed.values()),
            batch,
            SEQ_LEN,
            flops_per_example,
            first_step=min(timed),
            last_step=max(timed),
        )
    report_memory()


if __name__ == "__main__":
    main()
