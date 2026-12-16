# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The three phases of June's 67B-A2B snowball pretraining run, on MI355X nodes of 8 GPUs, with June's values:

* ``A``: steps 0-15,000 at 4,096 x 8,192 tokens, warming up over 3,000 steps of a 300,000-step linear decay.
* ``B``: steps 15,000-39,000 at 8,192 x 8,192 tokens from phase A's step-15,000 checkpoint, ramping the learning
  rate from 0.00359 to 0.005078 over 100 steps, then decaying linearly towards step 157,500.
* ``C``: steps 39,000-42,150 at 1,024 x 65,536 tokens from phase B's step-39,000 checkpoint, with the YaRN attention
  temperature ``qk_mult`` 1.3 x (0.1 ln 8 + 1), decaying linearly from 0.00427 to 0.000264.

Each phase reads the per-source mixture of ``snowball_data.py``. A restarted phase resumes from the newest checkpoint
under ``<output-root>/<run id>``; ``--initialize-from`` is read only when that directory has none. Each GPU trains
``sequences_per_microbatch`` sequences per microbatch (4 of 8,192 tokens, or 1 of 65,536) and ZeRO-1 needs at least
2 microbatches, so the node count must divide 64.

``--hidden-dim`` below June's 2,560 runs ``scaled_phases`` instead: the same three phases over 45 steps on a model of
that width, with its learning rates from the same heuristic, to check a cluster end to end in minutes.

Launch one process per node from the repository root, after ``jax.distributed`` can find the Slurm job::

    srun --ntasks-per-node=1 python -m experiments.amd.june_67b_a2b.snowball --phase A --run-id ID --nodes N \\
        --caches-json FILE --validation-root DIR --output-root DIR --capacity-factor 2.0 \\
        --transport-capacity-factor 2.0
"""

import argparse
import dataclasses
import logging
import math
import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import jax
import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.watch import WatchConfig
from levanter.data.text.datasets import LmDataConfig
from levanter.distributed import DistributedConfig
from levanter.schedule import ScheduleStep
from levanter.tensorstore_serialization import TensorStoreWriteConfig
from levanter.tracker import TrackerConfig
from levanter.tracker.json_logger import JsonLoggerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b.checkpoint_policy import KEEP_LAST_TEMPORARY, snowball_checkpointer
from experiments.amd.june_67b_a2b.launch_env import check_launch_env
from experiments.amd.june_67b_a2b.run_config import preset
from experiments.amd.june_67b_a2b.snowball_data import snowball_data_config
from experiments.amd.june_67b_a2b.soak import ATTENTION, LOCK_ACQUIRE_TIMEOUT, MAX_STAGED_HOST_BYTES
from experiments.amd.june_67b_a2b.train import GrugRunConfig, GrugTrainerConfig, _run_grug_local
from experiments.june_tpu_67b_a2b.moe.heuristic_muonh import MoeMuonHHeuristic
from experiments.june_tpu_67b_a2b.moe.launch_2x_bs import GrugMoeMuonHResumeConfig
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig
from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig
from experiments.june_tpu_67b_a2b.moe.synthetic_benchmark import SNOWBALL_HIDDEN_DIM
from experiments.june_tpu_67b_a2b.moe.train import GrugEvalConfig

logger = logging.getLogger(__name__)

GPUS_PER_NODE = 8
SEED = 0
MIXED_PRECISION = "params=float32,compute=bfloat16,output=bfloat16"
Z_LOSS_WEIGHT = 1e-4
MIN_LR_RATIO = 0.05
ADAM_LR_RATIO = 3.0 / 13.0
STEP_TIMEOUT = 600.0
# June evaluated 1,024 sequences of each validation set every eval.
EVAL_SEQUENCES = 1024

SEQ_LEN = 8192
COOLDOWN_SEQ_LEN = 65_536
QK_MULT = 1.3
COOLDOWN_QK_MULT = QK_MULT * (0.1 * math.log(COOLDOWN_SEQ_LEN / SEQ_LEN) + 1.0)

WANDB_PROJECT = "marin_moe"
WANDB_GROUP = "amd-snowball"

_HEURISTIC = MoeMuonHHeuristic(min_lr_ratio=MIN_LR_RATIO)


@dataclass(frozen=True)
class Phase:
    """One phase of the run: its steps, shape, optimizer and evaluation and checkpoint cadence."""

    name: str
    start_step: int
    end_step: int
    batch_size: int
    seq_len: int
    sequences_per_microbatch: int
    """Sequences per GPU in one microbatch."""
    optimizer: GrugMoeMuonHConfig
    milestone_every: int
    eval_every: int
    qk_mult: float
    source_batch_size: int | None
    """The batch size of the steps before ``start_step``, when it differs, so the data loader resumes in place."""
    cooldown: bool
    """Whether the mixture up-weights the high-quality sources by ``--cooldown-upweight``."""


def _june_muonh(batch_size: int, num_steps: int, seq_len: int) -> GrugMoeMuonHConfig:
    base = _HEURISTIC.build_muonh_config(
        batch_size, float(num_steps * batch_size * seq_len), SNOWBALL_HIDDEN_DIM, seq_len
    )
    return dataclasses.replace(base, rmsnorm_to_adam=True)


def pretrain_optimizer() -> GrugMoeMuonHConfig:
    """Peak 0.0037325 (Adam 0.00086135), epsilon 5.30e-15, 1% warmup of a 300,000-step schedule."""
    return dataclasses.replace(_june_muonh(4096, 300_000, SEQ_LEN), schedule_num_train_steps_override=300_000)


def doubled_optimizer() -> GrugMoeMuonHResumeConfig:
    """Peak 0.005281 (Adam 0.0012187), epsilon 3.84e-15: 0.00359 at step 15,000, 0.005078 at 15,100, then decay."""
    base = dataclasses.replace(
        _june_muonh(8192, 157_500, SEQ_LEN), learning_rate=0.005281, adam_lr=0.005281 * ADAM_LR_RATIO
    )
    return GrugMoeMuonHResumeConfig(
        **dataclasses.asdict(base),
        resume_step=15_000,
        ramp_end_step=15_100,
        end_step=157_500,
        lr_at_resume=0.003590,
        lr_at_ramp_end=0.005078,
    )


def cooldown_optimizer() -> GrugMoeMuonHResumeConfig:
    """Epsilon 1.99e-15; 0.00427 at step 39,000 decaying linearly to 5% of phase B's peak 0.005281 at 42,150."""
    base = dataclasses.replace(
        _june_muonh(1024, 42_150, COOLDOWN_SEQ_LEN),
        learning_rate=0.005281,
        adam_lr=0.005281 * ADAM_LR_RATIO,
        min_lr_ratio=MIN_LR_RATIO,
    )
    return GrugMoeMuonHResumeConfig(
        **dataclasses.asdict(base),
        resume_step=39_000,
        ramp_end_step=39_001,
        end_step=42_150,
        lr_at_resume=0.004270,
        lr_at_ramp_end=0.004270,
    )


PHASES = {
    "A": Phase(
        name="A",
        start_step=0,
        end_step=15_000,
        batch_size=4096,
        seq_len=SEQ_LEN,
        sequences_per_microbatch=4,
        optimizer=pretrain_optimizer(),
        milestone_every=3_000,
        eval_every=3_000,
        qk_mult=QK_MULT,
        source_batch_size=None,
        cooldown=False,
    ),
    "B": Phase(
        name="B",
        start_step=15_000,
        end_step=39_000,
        batch_size=8192,
        seq_len=SEQ_LEN,
        sequences_per_microbatch=4,
        optimizer=doubled_optimizer(),
        milestone_every=3_000,
        eval_every=3_000,
        qk_mult=QK_MULT,
        source_batch_size=4096,
        cooldown=False,
    ),
    "C": Phase(
        name="C",
        start_step=39_000,
        end_step=42_150,
        batch_size=1024,
        seq_len=COOLDOWN_SEQ_LEN,
        sequences_per_microbatch=1,
        optimizer=cooldown_optimizer(),
        milestone_every=500,
        eval_every=500,
        qk_mult=COOLDOWN_QK_MULT,
        # June's cooldown kept one batch size from step 0, so its data loader starts at sequence 39,000 x 1,024.
        source_batch_size=None,
        cooldown=True,
    ),
}


# The scaled-down run: A for 30 steps at rehearsal.py's 128 x 8,192 tokens, B for 10 at twice the batch, C for 5 at
# B's tokens per step in sequences of 65,536. Its learning rates are rehearsal.py's: the heuristic's for an 80,000-step
# horizon at 128 x 8,192 tokens, with June's beta2.
SCALED_BATCH = 128
SCALED_A_END = 30
SCALED_B_END = 40
SCALED_C_END = 45
SCALED_LR_HORIZON = 80_000
JUNE_BETA2 = 0.95


def _scaled_muonh(hidden_dim: int, batch_size: int, seq_len: int) -> GrugMoeMuonHConfig:
    horizon_tokens = float(SCALED_LR_HORIZON * SCALED_BATCH * SEQ_LEN)
    base = _HEURISTIC.build_muonh_config(batch_size, horizon_tokens, hidden_dim, seq_len)
    return dataclasses.replace(
        base, beta2=JUNE_BETA2, rmsnorm_to_adam=True, schedule_num_train_steps_override=SCALED_LR_HORIZON
    )


def scaled_phases(hidden_dim: int) -> dict[str, Phase]:
    """Phases A, B and C over ``SCALED_C_END`` steps on a ``hidden_dim`` model, with the heuristic's learning rates
    for its width and batch, joined as June's are: B ramps from A's rate to its own over 2 steps, and C decays
    linearly from B's rate to 5% of B's peak."""
    pretrain = _scaled_muonh(hidden_dim, SCALED_BATCH, SEQ_LEN)
    doubled = _scaled_muonh(hidden_dim, 2 * SCALED_BATCH, SEQ_LEN)
    cooldown_batch = 2 * SCALED_BATCH * SEQ_LEN // COOLDOWN_SEQ_LEN
    cooldown = dataclasses.replace(
        _scaled_muonh(hidden_dim, cooldown_batch, COOLDOWN_SEQ_LEN),
        learning_rate=doubled.learning_rate,
        adam_lr=doubled.adam_lr,
    )

    def doubled_lr(step: int) -> float:
        return float(doubled.lr_scheduler(SCALED_LR_HORIZON)(step))

    return {
        "A": dataclasses.replace(
            PHASES["A"],
            end_step=SCALED_A_END,
            batch_size=SCALED_BATCH,
            optimizer=pretrain,
            milestone_every=SCALED_A_END,
            eval_every=SCALED_A_END,
        ),
        "B": dataclasses.replace(
            PHASES["B"],
            start_step=SCALED_A_END,
            end_step=SCALED_B_END,
            batch_size=2 * SCALED_BATCH,
            source_batch_size=SCALED_BATCH,
            optimizer=GrugMoeMuonHResumeConfig(
                **dataclasses.asdict(doubled),
                resume_step=SCALED_A_END,
                ramp_end_step=SCALED_A_END + 2,
                end_step=SCALED_LR_HORIZON,
                lr_at_resume=float(pretrain.lr_scheduler(SCALED_LR_HORIZON)(SCALED_A_END)),
                lr_at_ramp_end=doubled_lr(SCALED_A_END + 2),
            ),
            milestone_every=SCALED_B_END - SCALED_A_END,
            eval_every=SCALED_B_END - SCALED_A_END,
        ),
        # No eval in C: 1,024 sequences of 65,536 tokens per validation set would outlast its 5 steps.
        "C": dataclasses.replace(
            PHASES["C"],
            start_step=SCALED_B_END,
            end_step=SCALED_C_END,
            batch_size=cooldown_batch,
            optimizer=GrugMoeMuonHResumeConfig(
                **dataclasses.asdict(cooldown),
                resume_step=SCALED_B_END,
                ramp_end_step=SCALED_B_END + 1,
                end_step=SCALED_C_END,
                lr_at_resume=doubled_lr(SCALED_B_END),
                lr_at_ramp_end=doubled_lr(SCALED_B_END),
            ),
            milestone_every=SCALED_C_END - SCALED_B_END,
            eval_every=SCALED_LR_HORIZON,
        ),
    }


def microbatches(phase: Phase, num_devices: int) -> int:
    """Microbatches per step for ``num_devices`` GPUs at the phase's ``sequences_per_microbatch``; at least 2, as
    ZeRO-1 needs."""
    per_microbatch = num_devices * phase.sequences_per_microbatch
    if phase.batch_size % per_microbatch or phase.batch_size < 2 * per_microbatch:
        raise ValueError(
            f"phase {phase.name}: batch {phase.batch_size} does not split into at least 2 microbatches of "
            f"{phase.sequences_per_microbatch} sequences on each of {num_devices} GPUs"
        )
    return phase.batch_size // per_microbatch


def phase_model(
    phase: Phase, *, hidden_dim: int, capacity_factor: float, transport_capacity_factor: float
) -> GrugModelConfig:
    """June's model at ``phase.seq_len``, with the heuristic's shape for ``hidden_dim``."""
    model, _ = preset("full", phase.seq_len)
    shape = _HEURISTIC.build_model_config(hidden_dim, seq_len=phase.seq_len)
    return dataclasses.replace(
        model,
        hidden_dim=shape.hidden_dim,
        intermediate_dim=shape.intermediate_dim,
        shared_expert_intermediate_dim=shape.shared_expert_intermediate_dim,
        num_layers=shape.num_layers,
        num_heads=shape.num_heads,
        num_kv_heads=shape.num_kv_heads,
        initializer_std=shape.initializer_std,
        attention_implementation=ATTENTION,
        qk_mult=phase.qk_mult,
        capacity_factor=capacity_factor,
        pooled_transport_capacity_factor=transport_capacity_factor,
    )


def phase_run_config(
    phase: Phase,
    *,
    model: GrugModelConfig,
    data: LmDataConfig,
    run_id: str,
    checkpoint_dir: str,
    nodes: int,
    gpus_per_node: int,
    initialize_from: str | None,
    checkpoint_minutes: float,
    tracker: TrackerConfig | tuple[TrackerConfig, ...],
    log_dir: Path,
) -> GrugRunConfig:
    """The trainer config for ``phase`` on ``nodes`` x ``gpus_per_node`` GPUs, one expert-parallel group per node."""
    if phase.start_step > 0 and initialize_from is None:
        raise ValueError(f"phase {phase.name} starts at step {phase.start_step} and needs initialize_from")
    num_devices = nodes * gpus_per_node
    train_batch_size: int | list[ScheduleStep] = phase.batch_size
    if phase.source_batch_size is not None:
        train_batch_size = [
            ScheduleStep(start=0, value=phase.source_batch_size),
            ScheduleStep(start=phase.start_step, value=phase.batch_size),
        ]
    eval_batch_size = num_devices * phase.sequences_per_microbatch
    trainer = TrainerConfig(
        id=run_id,
        seed=SEED,
        train_batch_size=train_batch_size,
        num_train_steps=phase.end_step,
        mp=jmp.get_policy(MIXED_PRECISION),
        tracker=tracker,
        log_dir=log_dir,
        watch=WatchConfig(interval=0),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        distributed=DistributedConfig(initialize_jax_distributed=False),
        checkpointer=dataclasses.replace(
            snowball_checkpointer(
                checkpoint_dir,
                save_interval=timedelta(minutes=checkpoint_minutes),
                keep_last_temporary=KEEP_LAST_TEMPORARY,
                milestone_every=phase.milestone_every,
            ),
            write=TensorStoreWriteConfig(
                max_staged_host_bytes=MAX_STAGED_HOST_BYTES, lock_acquire_timeout=LOCK_ACQUIRE_TIMEOUT
            ),
        ),
        # Search only this run's checkpoint directory; when it is empty, start from initialize_from.
        load_checkpoint=None,
        load_checkpoint_path=None,
        initialize_from=initialize_from,
    )
    return GrugRunConfig(
        model=model,
        data=data,
        resources=ResourceConfig(),
        optimizer=phase.optimizer,
        trainer=GrugTrainerConfig(
            trainer=trainer,
            expert_axis_size=gpus_per_node,
            replica_axis_size=nodes,
            microbatches=microbatches(phase, num_devices),
            zero1=True,
            z_loss_weight=Z_LOSS_WEIGHT,
            diagnose_numerics=True,
            step_timeout=STEP_TIMEOUT,
        ),
        eval=GrugEvalConfig(
            eval_batch_size=eval_batch_size,
            steps_per_eval=phase.eval_every,
            max_eval_batches=math.ceil(EVAL_SEQUENCES / eval_batch_size),
            eval_current=True,
            eval_ema=False,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=list(PHASES), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--nodes", type=int, required=True, help="Nodes of GPUS_PER_NODE GPUs; must divide 64.")
    parser.add_argument("--caches-json", required=True, help="Source-to-store map written by build_caches.py.")
    parser.add_argument("--validation-root", required=True, help="Directory holding the VALIDATION_SETS caches.")
    parser.add_argument("--output-root", required=True, help="Checkpoints go to <output-root>/<run id>.")
    parser.add_argument("--initialize-from", help="Checkpoint to start phase B or C from, e.g. .../step-15000.")
    parser.add_argument("--capacity-factor", type=float, required=True, help="Expert capacity factor.")
    parser.add_argument("--transport-capacity-factor", type=float, required=True, help="Pooled transport capacity.")
    parser.add_argument(
        "--cooldown-upweight",
        type=float,
        default=1.0,
        help="Phase C weight multiplier for the high-quality sources in COOLDOWN_UPWEIGHT_PREFIXES.",
    )
    parser.add_argument("--checkpoint-minutes", type=float, default=60.0, help="Minutes between temporary saves.")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=SNOWBALL_HIDDEN_DIM,
        help="Model width; below June's 2,560 the phases are scaled_phases(hidden_dim).",
    )
    args = parser.parse_args()

    configure_logging(logging.INFO)
    # Before any JAX call that starts the backend; without explicit ids JAX gives each process one GPU.
    DistributedConfig(local_device_ids=list(range(GPUS_PER_NODE))).initialize()
    check_launch_env(jax.process_count())
    if jax.process_count() != args.nodes:
        raise ValueError(f"--nodes {args.nodes} but {jax.process_count()} processes")
    phases = PHASES if args.hidden_dim == SNOWBALL_HIDDEN_DIM else scaled_phases(args.hidden_dim)
    phase = phases[args.phase]
    config = phase_run_config(
        phase,
        model=phase_model(
            phase,
            hidden_dim=args.hidden_dim,
            capacity_factor=args.capacity_factor,
            transport_capacity_factor=args.transport_capacity_factor,
        ),
        data=snowball_data_config(
            caches_json=args.caches_json,
            validation_root=args.validation_root,
            cooldown_upweight=args.cooldown_upweight if phase.cooldown else 1.0,
        ),
        run_id=args.run_id,
        checkpoint_dir=os.path.join(args.output_root, args.run_id),
        nodes=args.nodes,
        gpus_per_node=GPUS_PER_NODE,
        initialize_from=args.initialize_from,
        checkpoint_minutes=args.checkpoint_minutes,
        tracker=(
            WandbConfig(
                project=WANDB_PROJECT, group=WANDB_GROUP, name=args.run_id, tags=["moe", "snowball", phase.name]
            ),
            JsonLoggerConfig(),
        ),
        log_dir=args.log_dir,
    )
    logger.info("phase %s run %s optimizer %s", phase.name, args.run_id, config.optimizer)
    _run_grug_local(config)


if __name__ == "__main__":
    main()
