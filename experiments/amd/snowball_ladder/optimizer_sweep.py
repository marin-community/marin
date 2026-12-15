# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Research: MuonH hyperparameter and parameter-group sweep on small June MoE proxies on one MI355X node.

Each run is a June-recipe MoE from ``MoeMuonHHeuristic.build_model_config`` at ``--hidden-dim``, trained for
``--steps`` steps of ``--batch-size`` sequences of 8,192 tokens on the snowball phase-0 flat cache, with the heuristic
MuonH config for exactly that horizon and batch, scaled by the multipliers and overrides on the command line. Every
run with the same ``--data-seed`` sees the same batches, so training losses compare step by step. No checkpoints,
no eval: AMD build 642 cannot compile the float32 eval program (LDS limit).

Launch one process on one node from the repository root, with ``vultr/launch_env.sh`` sourced::

    srun --ntasks-per-node=1 python -m experiments.amd.snowball_ladder.optimizer_sweep --run-id ID \\
        --hidden-dim 512 --batch-size 64 --steps 2000 --data-root DIR --log-dir DIR [overrides]
"""

import argparse
import dataclasses
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import jax
import jmp
import optax
from fray.cluster import ResourceConfig
from levanter.callbacks.watch import WatchConfig
from levanter.data.text.datasets import LmDataConfig
from levanter.distributed import DistributedConfig
from levanter.optim.config import OptimizerConfig
from levanter.tracker.json_logger import JsonLoggerConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.jax_utils import leaf_key_paths
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b.launch_env import check_launch_env
from experiments.amd.june_67b_a2b.train import GrugRunConfig, GrugTrainerConfig, _run_grug_local
from experiments.amd.snowball_ladder.old_mix import (
    ATTENTION,
    GPUS_PER_NODE,
    MIXED_PRECISION,
    MIXTURE_BLOCK_SIZE,
    MOE_IMPLEMENTATION,
    PHASE_0_CACHE,
    POOLED_TRANSPORT_CAPACITY_FACTOR,
    SEQ_LEN,
    SLIDING_WINDOW,
    _flat_component,
)
from experiments.grug.moe_hero_ep.optimizer import ExpertNormalization
from experiments.june_tpu_67b_a2b.moe.heuristic_muonh import MoeMuonHHeuristic
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig
from experiments.june_tpu_67b_a2b.moe.optimizer import (
    GrugMoeMuonHConfig,
    _match_named_update_sharding,
    scale_by_adamh,
    scale_with_grug_muonh,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

MIN_LR_RATIO = 0.05
WANDB_PROJECT = "marin_moe"
WANDB_GROUP = "amd-optimizer-sweep"
STEP_TIMEOUT = 600.0
OPTIMIZER_GROUPS = ("muonh", "adamh", "adam")

_HEURISTIC = MoeMuonHHeuristic(min_lr_ratio=MIN_LR_RATIO)


@OptimizerConfig.register_subclass("grug_moe_muonh_sweep")
@dataclass(frozen=True)
class SweepMuonHConfig(GrugMoeMuonHConfig):
    """June's MuonH with research overrides of the parameter-group assignment.

    ``group_overrides`` sends every leaf whose lower-case dotted path ends with a needle to the named group, before
    June's own rules; the first matching needle wins. With ``orthogonalize_stacked_experts`` False, the layer-stacked
    (4-D) expert weights take Levanter's generic MuonH, which passes 4-D updates through without Newton-Schulz."""

    group_overrides: tuple[tuple[str, str], ...] = ()
    orthogonalize_stacked_experts: bool = True

    def build(self, num_train_steps):
        if self.orthogonalize_stacked_experts:
            return super().build(num_train_steps)
        n = self.schedule_num_train_steps_override or num_train_steps
        learning_rate_schedule = self.lr_scheduler(n)
        adam_lr_schedule = self.lr_scheduler(n, override_lr=self.adam_lr)

        def optimizer(learning_rate, adam_lr):
            clip = [optax.clip_by_global_norm(self.max_grad_norm)] if self.max_grad_norm else []
            muonh = scale_with_grug_muonh(
                momentum=self.momentum,
                nesterov=self.nesterov,
                steps=self.backend_steps,
                muon_eps=self.muon_epsilon,
                learning_rate=learning_rate,
                coefficient_type=self.coefficient_type,
            )
            transforms = {
                "muonh": optax.chain(*clip, muonh, _match_named_update_sharding()),
                "adamh": optax.chain(*clip, scale_by_adamh(self.beta1, self.beta2, self.epsilon, learning_rate)),
                "adam": optax.chain(
                    *clip, optax.scale_by_adam(self.beta1, self.beta2, self.epsilon), optax.scale(-adam_lr)
                ),
            }
            return optax.multi_transform(transforms, self.create_mask)

        return optax.inject_hyperparams(optimizer)(learning_rate=learning_rate_schedule, adam_lr=adam_lr_schedule)

    def create_mask(self, params):
        june = super().create_mask(params)
        if not self.group_overrides:
            return june
        paths = leaf_key_paths(params)

        def override(group, path):
            path_lower = (".".join(path) if isinstance(path, (list, tuple)) else str(path)).lower()
            for needle, target in self.group_overrides:
                if path_lower.endswith(needle):
                    return target
            return group

        return jax.tree.map(override, june, paths)


def build_model(hidden_dim: int, capacity_factor: float) -> GrugModelConfig:
    base = _HEURISTIC.build_model_config(hidden_dim, seq_len=SEQ_LEN)
    return dataclasses.replace(
        base,
        disable_pko=True,
        disable_long_rope=True,
        sliding_window=SLIDING_WINDOW,
        use_array_stacked_blocks=True,
        attention_implementation=ATTENTION,
        moe_implementation=MOE_IMPLEMENTATION,
        capacity_factor=capacity_factor,
        pooled_transport_capacity_factor=POOLED_TRANSPORT_CAPACITY_FACTOR,
    )


def build_optimizer(args: argparse.Namespace) -> SweepMuonHConfig:
    tokens = float(args.steps * args.batch_size * SEQ_LEN)
    june = _HEURISTIC.build_muonh_config(args.batch_size, tokens, args.hidden_dim, seq_len=SEQ_LEN)
    overrides = tuple(tuple(item.split("=", 1)) for item in args.group)
    for _, group in overrides:
        if group not in OPTIMIZER_GROUPS:
            raise ValueError(f"unknown optimizer group {group!r}; expected one of {OPTIMIZER_GROUPS}")
    june_fields = {f.name: getattr(june, f.name) for f in dataclasses.fields(GrugMoeMuonHConfig)}
    return SweepMuonHConfig(
        **{
            **june_fields,
            "learning_rate": june.learning_rate * args.lr_mult * args.muonh_lr_mult,
            "adam_lr": june.adam_lr * args.lr_mult * args.adam_lr_mult,
            "beta1": june.beta1 if args.beta1 is None else args.beta1,
            "beta2": june.beta2 if args.beta2 is None else args.beta2,
            "epsilon": june.epsilon * args.epsilon_mult,
            "max_grad_norm": args.max_grad_norm,
            "warmup": june.warmup if args.warmup is None else args.warmup,
            "rmsnorm_to_adam": bool(args.rmsnorm_to_adam),
            "expert_normalization": ExpertNormalization(args.expert_normalization),
            "group_overrides": overrides,
            "orthogonalize_stacked_experts": not args.skip_expert_newton_schulz,
        }
    )


def build_data(data_root: str) -> LmDataConfig:
    return LmDataConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        components={PHASE_0_CACHE: _flat_component(os.path.join(data_root, PHASE_0_CACHE), PHASE_0_CACHE)},
        train_weights={PHASE_0_CACHE: 1.0},
        # The cache is stored grouped by mixture cell; a full permutation mixes the domains.
        shuffle=True,
        auto_build_caches=False,
        mixture_block_size=MIXTURE_BLOCK_SIZE,
    )


def sweep_config(args: argparse.Namespace) -> GrugRunConfig:
    optimizer = build_optimizer(args)
    trainer = TrainerConfig(
        id=args.run_id,
        seed=args.seed,
        train_batch_size=args.batch_size,
        num_train_steps=args.steps,
        mp=jmp.get_policy(MIXED_PRECISION),
        tracker=(
            WandbConfig(
                project=WANDB_PROJECT,
                group=WANDB_GROUP,
                name=args.run_id,
                tags=["moe", "mi355x", "optimizer_sweep", f"d{args.hidden_dim}"],
                mode=args.wandb_mode,
            ),
            JsonLoggerConfig(),
        ),
        log_dir=Path(args.log_dir),
        watch=WatchConfig(interval=0),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        distributed=DistributedConfig(initialize_jax_distributed=False),
    )
    return GrugRunConfig(
        model=build_model(args.hidden_dim, args.capacity_factor),
        data=build_data(args.data_root),
        resources=ResourceConfig(),
        optimizer=optimizer,
        trainer=GrugTrainerConfig(
            trainer=trainer,
            data_seed=args.data_seed,
            z_loss_weight=args.z_loss_weight,
            ema_beta=None,
            log_every=1,
            expert_axis_size=GPUS_PER_NODE,
            replica_axis_size=1,
            diagnose_numerics=True,
            step_timeout=STEP_TIMEOUT,
            save_checkpoints=False,
            log_group_norms=True,
        ),
        eval=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--hidden-dim", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True, help="Global batch in sequences of 8,192 tokens.")
    parser.add_argument("--steps", type=int, required=True, help="Training steps; the LR schedule spans them.")
    parser.add_argument("--data-root", required=True, help="Directory holding the snowball_phase0 flat cache.")
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--lr-mult", type=float, default=1.0, help="Scales the MuonH/AdamH and Adam LRs.")
    parser.add_argument("--muonh-lr-mult", type=float, default=1.0, help="Scales the MuonH/AdamH LR only.")
    parser.add_argument("--adam-lr-mult", type=float, default=1.0, help="Scales the Adam LR only.")
    parser.add_argument("--beta1", type=float, help="Overrides beta1 of the AdamH and Adam groups (June: 0.9062).")
    parser.add_argument("--beta2", type=float, help="Overrides the heuristic beta2.")
    parser.add_argument("--epsilon-mult", type=float, default=1.0, help="Scales the heuristic Adam epsilon.")
    parser.add_argument("--max-grad-norm", type=float, help="Global gradient clipping; June uses none.")
    parser.add_argument("--warmup", type=float, help="Warmup as a fraction of --steps (heuristic: 0.01).")
    parser.add_argument(
        "--rmsnorm-to-adam", type=int, choices=(0, 1), default=1, help="Stacked RMSNorm scales to Adam (June: 1)."
    )
    parser.add_argument(
        "--expert-normalization",
        choices=[e.value for e in ExpertNormalization],
        default=ExpertNormalization.ALL_EXPERTS.value,
    )
    parser.add_argument("--skip-expert-newton-schulz", action="store_true")
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="NEEDLE=GROUP",
        help="Send leaves whose path ends with NEEDLE to GROUP (muonh, adamh or adam); repeatable.",
    )
    parser.add_argument("--z-loss-weight", type=float, default=1e-4, help="Logit z-loss weight (June: 1e-4).")
    parser.add_argument("--capacity-factor", type=float, default=1.0)
    parser.add_argument("--wandb-mode", default="online")
    args = parser.parse_args()

    configure_logging(logging.INFO)
    DistributedConfig(local_device_ids=list(range(GPUS_PER_NODE))).initialize()
    check_launch_env(jax.process_count())
    config = sweep_config(args)
    logger.info("optimizer sweep run %s optimizer %s", args.run_id, config.optimizer)
    _run_grug_local(config)


if __name__ == "__main__":
    main()
