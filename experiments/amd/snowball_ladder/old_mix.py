# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Old-mix Snowball ladder on MI355X: the June-prep d512, d768 and d1024 runs from #6449, rebuilt for Slurm.

Each rung reproduces one finished TPU run in W&B ``marin-community/marin_moe`` with the June trainer
(``experiments/june_tpu_67b_a2b/moe/``): the same model shape, MuonH heuristic settings, global batch, steps,
two-phase mixture-3 schedule, seed, eval and checkpoint rule. Only these differ from the TPU runs:

* Hardware and parallelism. Each node runs expert parallelism over its 8 GPUs and holds a full model replica;
  gradients are all-reduced across nodes. The TPU runs had no grug expert axis (``ep2`` in their names set only
  Levanter's unused mesh), so every expert was local and no token was ever dropped. ``ring_filtered`` drops
  tokens that overflow its sender pool or receiver capacity; watch ``train/router/*dropped*`` against the TPU.
* Kernels: ``ring_filtered`` MoE transport and ``gpu_pallas_triton_flash`` attention, as in #9812.
* Data. The TPU runs sampled mixture-3 from the 200 cell caches of ``store_8ac06c74`` with simulated epoching.
  Here the same mixture comes pre-sampled as two flat caches, ``snowball_phase0`` and ``snowball_phase1``, built
  by ``experiments/grug/snowball_ladder/sample_mix.py --recipe snowball`` (#11848) and read with a full
  permutation shuffle. The phase switch is at the TPU run's step. The batches are not the same sequences.
* Trainer: the MI355X June trainer (``experiments/amd/june_67b_a2b/train.py``), which skips steps with damaged
  input buffers, stops on non-finite parameters and times out hung steps. Checkpoints follow
  ``snowball_checkpointer``: temporaries every 30 min plus permanent milestones, one of them at the phase switch.

Launch one process per node, from the repository root, with ``vultr/launch_env.sh`` sourced (``old_mix.sbatch``
does both)::

    srun --ntasks-per-node=1 python -m experiments.amd.snowball_ladder.old_mix --rung d512 \\
        --data-root /work/openathena-ihodes/shared/snowball_ladder/snowball_v1 \\
        --validation-root /work/openathena-ihodes/shared/snowball_ladder/validation \\
        --output-root /work/openathena-ihodes/shared/snowball_ladder/runs

``--validation-root`` holds the 23 Paloma and Uncheatable Eval caches the TPU runs scored, at the relative
paths in ``VALIDATION_SETS``; ``VALIDATION_SOURCES`` lists the GCS caches to copy there.
"""

import argparse
import dataclasses
import logging
import math
import os
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum

import jax
import jmp
from fray.cluster import ResourceConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.distributed import DistributedConfig
from levanter.grug.attention import GrugAttentionImplementation
from levanter.tensorstore_serialization import TensorStoreWriteConfig
from levanter.tracker.json_logger import JsonLoggerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b.checkpoint_policy import KEEP_LAST_TEMPORARY, snowball_checkpointer
from experiments.amd.june_67b_a2b.launch_env import check_launch_env
from experiments.amd.june_67b_a2b.train import GrugRunConfig, GrugTrainerConfig, _run_grug_local
from experiments.june_tpu_67b_a2b.moe.heuristic_muonh import MoeMuonHHeuristic
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig
from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig
from experiments.june_tpu_67b_a2b.moe.train import GrugEvalConfig
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

SEQ_LEN = 8192
SLIDING_WINDOW = 2048
MIN_LR_RATIO = 0.05
SEED = 0
MIXED_PRECISION = "params=float32,compute=bfloat16,output=bfloat16"

GPUS_PER_NODE = 8
EXPERT_AXIS = 8
MOE_IMPLEMENTATION = "ring_filtered"
POOLED_TRANSPORT_CAPACITY_FACTOR = 1.1
ATTENTION: GrugAttentionImplementation = "gpu_pallas_triton_flash"

PHASE_0_CACHE = "snowball_phase0"
PHASE_1_CACHE = "snowball_phase1"
# Mixture-3 switches to phase 1 at 80% of training, snapped to a whole mixture block (#6449).
MIXTURE_BLOCK_SIZE = 49_152
PHASE_1_START_FRACTION = 0.8

WANDB_PROJECT = "marin_moe"
WANDB_GROUP = "amd-old-mix-ladder"
RUN_ID_PREFIX = "amd_mi355x_old_mix"
CHECKPOINT_SAVE_INTERVAL = timedelta(minutes=30)
STEPS_PER_EVAL = 1000
# Permanent checkpoints per run besides the phase switch, on eval steps.
MILESTONES_PER_RUN = 10
# Both processes of a two-node save wait on one OCDBT manifest lock file on NFS.
LOCK_ACQUIRE_TIMEOUT = "10m"
STEP_TIMEOUT = 600.0

# The held-out sets the TPU runs evaluated, keyed by their W&B tag, with the tokenized caches they read.
VALIDATION_SOURCES: dict[str, str] = {
    "paloma/4chan": "gs://marin-us-central2/tokenized/paloma/4chan-9017f1",
    "paloma/c4_100_domains": "gs://marin-us-central2/tokenized/paloma/c4_100_domains-6e382b",
    "paloma/c4_en": "gs://marin-us-central2/tokenized/paloma/c4_en-c2eba6",
    "paloma/dolma-v1_5": "gs://marin-us-central2/tokenized/paloma/dolma-v1_5-124514",
    "paloma/dolma_100_programing_languages": (
        "gs://marin-us-central2/tokenized/paloma/dolma_100_programing_languages-ec92d1"
    ),
    "paloma/dolma_100_subreddits": "gs://marin-us-central2/tokenized/paloma/dolma_100_subreddits-a2cfe9",
    "paloma/falcon-refinedweb": "gs://marin-us-central2/tokenized/paloma/falcon-refinedweb-7d6450",
    "paloma/gab": "gs://marin-us-central2/tokenized/paloma/gab-3ddd92",
    "paloma/m2d2_s2orc_unsplit": "gs://marin-us-central2/tokenized/paloma/m2d2_s2orc_unsplit-d210f8",
    "paloma/m2d2_wikipedia_unsplit": "gs://marin-us-central2/tokenized/paloma/m2d2_wikipedia_unsplit-894276",
    "paloma/manosphere_meta_sep": "gs://marin-us-central2/tokenized/paloma/manosphere_meta_sep-1dbbe4",
    "paloma/mc4": "gs://marin-us-central2/tokenized/paloma/mc4-3e534c",
    "paloma/ptb": "gs://marin-us-central2/tokenized/paloma/ptb-08deb4",
    "paloma/redpajama": "gs://marin-us-central2/tokenized/paloma/redpajama-8fdb06",
    "paloma/twitterAAE_HELM_fixed": "gs://marin-us-central2/tokenized/paloma/twitterAAE_HELM_fixed-8cb5df",
    "paloma/wikitext_103": "gs://marin-us-central2/tokenized/paloma/wikitext_103-3bfdbd",
    "uncheatable_eval/ao3_english": "gs://marin-us-central2/tokenized/uncheatable_eval/ao3_english-5d7063",
    "uncheatable_eval/arxiv_computer_science": (
        "gs://marin-us-central2/tokenized/uncheatable_eval/arxiv_computer_science-4b1064"
    ),
    "uncheatable_eval/arxiv_physics": "gs://marin-us-central2/tokenized/uncheatable_eval/arxiv_physics-fbe2be",
    "uncheatable_eval/bbc_news": "gs://marin-us-central2/tokenized/uncheatable_eval/bbc_news-e50005",
    "uncheatable_eval/github_cpp": "gs://marin-us-central2/tokenized/uncheatable_eval/github_cpp-f72aee",
    "uncheatable_eval/github_python": "gs://marin-us-central2/tokenized/uncheatable_eval/github_python-c49fc3",
    "uncheatable_eval/wikipedia_english": "gs://marin-us-central2/tokenized/uncheatable_eval/wikipedia_english-f4981c",
}
VALIDATION_SETS: tuple[str, ...] = tuple(VALIDATION_SOURCES)


class Rung(StrEnum):
    D512 = "d512"
    D768 = "d768"
    D1024 = "d1024"


@dataclass(frozen=True)
class RungSpec:
    """One ladder rung: the TPU run it reproduces and the MI355X nodes it runs on."""

    hidden_dim: int
    batch_size: int
    """Global batch in sequences of ``SEQ_LEN`` tokens, as on TPU."""
    steps: int
    eval_batch_size: int
    max_eval_batches: int
    nodes: int
    tpu_run_id: str
    """The reproduced run, in W&B ``marin-community/marin_moe``."""

    @property
    def tokens(self) -> int:
        return self.steps * self.batch_size * SEQ_LEN

    @property
    def run_id(self) -> str:
        return f"{RUN_ID_PREFIX}_d{self.hidden_dim}_bs{self.batch_size}_n{self.nodes}"


RUNGS: dict[Rung, RungSpec] = {
    Rung.D512: RungSpec(
        hidden_dim=512,
        batch_size=128,
        steps=90_122,
        eval_batch_size=64,
        max_eval_batches=8,
        nodes=1,
        tpu_run_id="june_prep_moe_may_d512_ep2_no_long_rope_seq8192_sw2k",
    ),
    Rung.D768: RungSpec(
        hidden_dim=768,
        batch_size=128,
        steps=262_737,
        eval_batch_size=64,
        max_eval_batches=8,
        nodes=2,
        tpu_run_id="june_prep_moe_may_d768_ep2_no_long_rope_seq8192_sw2k",
    ),
    Rung.D1024: RungSpec(
        hidden_dim=1024,
        batch_size=512,
        steps=161_648,
        eval_batch_size=128,
        max_eval_batches=4,
        nodes=2,
        tpu_run_id="june_prep_moe_may_d1024_ep2_bs512_no_long_rope_seq8192_sw2k",
    ),
}

_HEURISTIC = MoeMuonHHeuristic(min_lr_ratio=MIN_LR_RATIO)


def phase_1_start_step(spec: RungSpec) -> int:
    """First step on phase-1 weights: 80% of training, on a mixture-block boundary."""
    requested = max(1, int(spec.steps * PHASE_1_START_FRACTION))
    step_multiple = MIXTURE_BLOCK_SIZE // math.gcd(MIXTURE_BLOCK_SIZE, spec.batch_size)
    return max(step_multiple, (requested // step_multiple) * step_multiple)


def milestone_every(spec: RungSpec) -> int:
    """Steps between permanent checkpoints: about ``MILESTONES_PER_RUN`` per run, on an eval step."""
    return spec.steps // MILESTONES_PER_RUN // STEPS_PER_EVAL * STEPS_PER_EVAL


def build_checkpointer(spec: RungSpec, output_path: str) -> CheckpointerConfig:
    """``snowball_checkpointer`` with milestones every ``milestone_every`` steps and, as on TPU, one at the phase
    switch. Levanter applies the first step policy whose ``until`` covers the step, so the phase-switch policy sits
    between two milestone policies."""
    phase_step = phase_1_start_step(spec)
    every = milestone_every(spec)
    checkpointer = snowball_checkpointer(
        output_path,
        save_interval=CHECKPOINT_SAVE_INTERVAL,
        keep_last_temporary=KEEP_LAST_TEMPORARY,
        milestone_every=every,
    )
    return dataclasses.replace(
        checkpointer,
        keep=[
            {"every": every, "until": phase_step - 1},
            {"every": phase_step, "until": phase_step},
            {"every": every, "until": None},
        ],
        write=TensorStoreWriteConfig(lock_acquire_timeout=LOCK_ACQUIRE_TIMEOUT),
    )


def build_model(spec: RungSpec) -> GrugModelConfig:
    base = _HEURISTIC.build_model_config(spec.hidden_dim, seq_len=SEQ_LEN)
    return dataclasses.replace(
        base,
        disable_pko=True,
        disable_long_rope=True,
        sliding_window=SLIDING_WINDOW,
        use_array_stacked_blocks=True,
        attention_implementation=ATTENTION,
        moe_implementation=MOE_IMPLEMENTATION,
        pooled_transport_capacity_factor=POOLED_TRANSPORT_CAPACITY_FACTOR,
    )


def build_optimizer(spec: RungSpec) -> GrugMoeMuonHConfig:
    config = _HEURISTIC.build_muonh_config(spec.batch_size, float(spec.tokens), spec.hidden_dim, seq_len=SEQ_LEN)
    # Research only: RMSNorm scales to Adam, as in the unstacked baseline.
    return dataclasses.replace(config, rmsnorm_to_adam=bool(os.environ.get("ZL_RMSNORM_ADAM")))


def _flat_component(cache_dir: str, tag: str) -> DatasetComponent:
    return DatasetComponent(source=None, cache_dir=cache_dir, format=TextLmDatasetFormat(), tags=[tag], flat_cache=True)


def _validation_component(cache_dir: str) -> DatasetComponent:
    return DatasetComponent(source=None, cache_dir=cache_dir, format=TextLmDatasetFormat(), tags=[])


def build_data(spec: RungSpec, *, data_root: str, validation_root: str) -> LmDataConfig:
    validation = {name: _validation_component(os.path.join(validation_root, name)) for name in VALIDATION_SETS}
    no_validation_training = {name: 0.0 for name in validation}
    return LmDataConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        components={
            PHASE_0_CACHE: _flat_component(os.path.join(data_root, PHASE_0_CACHE), PHASE_0_CACHE),
            PHASE_1_CACHE: _flat_component(os.path.join(data_root, PHASE_1_CACHE), PHASE_1_CACHE),
            **validation,
        },
        train_weights=[
            (0, {PHASE_0_CACHE: 1.0, PHASE_1_CACHE: 0.0, **no_validation_training}),
            (phase_1_start_step(spec), {PHASE_0_CACHE: 0.0, PHASE_1_CACHE: 1.0, **no_validation_training}),
        ],
        # The caches are stored grouped by mixture cell, so the default block shuffle would sweep one domain at a
        # time; a full permutation mixes them.
        shuffle=True,
        auto_build_caches=False,
        mixture_block_size=MIXTURE_BLOCK_SIZE,
    )


def build_run_config(spec: RungSpec, *, data_root: str, validation_root: str, output_root: str) -> GrugRunConfig:
    output_path = os.path.join(output_root, spec.run_id)
    trainer = TrainerConfig(
        id=spec.run_id,
        seed=SEED,
        train_batch_size=spec.batch_size,
        num_train_steps=spec.steps,
        mp=jmp.get_policy(MIXED_PRECISION),
        # The JSON lines in process 0's log are what the launch wrapper watches for hangs.
        tracker=(
            WandbConfig(
                project=WANDB_PROJECT,
                group=WANDB_GROUP,
                name=spec.run_id,
                tags=["moe", "june_prep", "old_mix_ladder", "mi355x", f"d{spec.hidden_dim}", f"n{spec.nodes}"],
            ),
            JsonLoggerConfig(),
        ),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        # The caller initializes jax.distributed before building the config; see main().
        distributed=DistributedConfig(initialize_jax_distributed=False),
        checkpointer=build_checkpointer(spec, output_path),
    )
    return GrugRunConfig(
        model=build_model(spec),
        data=build_data(spec, data_root=data_root, validation_root=validation_root),
        resources=ResourceConfig(),
        optimizer=build_optimizer(spec),
        trainer=GrugTrainerConfig(
            trainer=trainer,
            z_loss_weight=0.0,
            ema_beta=None,
            log_every=1,
            expert_axis_size=EXPERT_AXIS,
            # One replica per node: experts are sharded within a node and gradients all-reduced across nodes.
            replica_axis_size=spec.nodes,
            diagnose_numerics=True,
            step_timeout=STEP_TIMEOUT,
        ),
        eval=GrugEvalConfig(
            eval_batch_size=spec.eval_batch_size,
            steps_per_eval=STEPS_PER_EVAL,
            max_eval_batches=spec.max_eval_batches,
            eval_current=True,
            eval_ema=False,
        ),
    )


def smoke_run_config(
    spec: RungSpec, *, steps: int, run_id: str, data_root: str, validation_root: str, output_root: str
) -> GrugRunConfig:
    """The rung's run cut to its first ``steps`` steps on the full LR schedule, under its own ``run_id``, with an
    eval and a permanent checkpoint halfway so that a second launch with more steps resumes from it."""
    config = build_run_config(spec, data_root=data_root, validation_root=validation_root, output_root=output_root)
    trainer = config.trainer.trainer
    output_path = os.path.join(output_root, run_id)
    checkpointer = dataclasses.replace(
        trainer.checkpointer,
        base_path=os.path.join(output_path, "checkpoints"),
        temporary_base_path=os.path.join(output_path, "checkpoints-temp"),
        keep=[{"every": steps // 2, "until": None}],
    )
    tracker = tuple(
        dataclasses.replace(t, name=run_id, tags=[*t.tags, "smoke"]) if isinstance(t, WandbConfig) else t
        for t in trainer.tracker
    )
    trainer = dataclasses.replace(trainer, id=run_id, num_train_steps=steps, checkpointer=checkpointer, tracker=tracker)
    return dataclasses.replace(
        config,
        trainer=dataclasses.replace(config.trainer, trainer=trainer),
        eval=dataclasses.replace(config.eval, steps_per_eval=steps // 2),
        optimizer=dataclasses.replace(config.optimizer, schedule_num_train_steps_override=spec.steps),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rung", type=Rung, choices=list(Rung), required=True)
    parser.add_argument("--data-root", required=True, help="Directory holding the two flat old-mix caches.")
    parser.add_argument("--validation-root", required=True, help="Directory holding the VALIDATION_SETS caches.")
    parser.add_argument("--output-root", required=True, help="Checkpoints go to <output-root>/<run id>.")
    parser.add_argument("--smoke-steps", type=int, help="Smoke test: stop after this many steps (see smoke_run_config).")
    parser.add_argument("--smoke-run-id", help="Run id of the smoke test; required with --smoke-steps.")
    args = parser.parse_args()
    if (args.smoke_steps is None) != (args.smoke_run_id is None):
        parser.error("--smoke-steps and --smoke-run-id go together")

    configure_logging(logging.INFO)
    spec = RUNGS[args.rung]
    # Before any JAX call that starts the backend. Without explicit device ids, JAX gives each Slurm process
    # the single GPU numbered by its local rank.
    DistributedConfig(local_device_ids=list(range(GPUS_PER_NODE))).initialize()
    check_launch_env(jax.process_count())
    roots = dict(data_root=args.data_root, validation_root=args.validation_root, output_root=args.output_root)
    if args.smoke_steps is None:
        config = build_run_config(spec, **roots)
    else:
        config = smoke_run_config(spec, steps=args.smoke_steps, run_id=args.smoke_run_id, **roots)
    logger.info("rung %s reproduces %s as %s", args.rung, spec.tpu_run_id, config.trainer.trainer.id)
    _run_grug_local(config)


if __name__ == "__main__":
    main()
