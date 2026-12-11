# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue an H100 ladder rung past its 4K schedule through Mochi's long-context phases.

Each phase is scaled to the rung's schedule by the share Mochi spent at that length: ``LCE_16K`` trains at
16K (qk_mult 1.48) for 29.3% of the schedule, ``LCE_65K`` at 65K (qk_mult 1.66) for 4.7%, and ``LCE_262K``
at 262K for 0.83%. Tokens per step stay at the 4K batch's. A phase starts from the final checkpoint of the
previous stage's run: ``LCE_16K`` from the 4K run, later phases from the previous phase.

The optimizer and data stages keep the rung's schedule; the steps past it run under a ``ScheduleExtension``
that moves the learning rate from the schedule's floor to 1% of peak, as Mochi's 262K extension did. The 16K
and 65K phases decay over their combined steps and so end at 1% of peak. The 262K phase extends that decay
through its own steps, so its rate starts at about 1.1% of peak and ends at 1%.

The rungs train on simulated epochs, which levanter cannot combine with ``prior_context_phases``, so the 16K
and 65K phases read their step's position in the re-chunked data without skipping the shuffle windows earlier
phases left unread. The 262K phase reads Mochi's long-context mix (cooldown weights, documents over 65K
upweighted 4x) and uses Mochi's 262K attention: qk_mult 1.66 with log scaling of global-layer queries from
65,536 visible keys. Every phase clips the global gradient norm at 1.0, as Mochi did from late in its 16K
phase onward, and evaluates four times at its context length.

``mochiko.py`` chains the phases.
"""

import dataclasses

from marin.execution.lazy import ArtifactStep

from experiments.grug.moe_hero_ep.harrier_long_context_mix import LONG_CONTEXT_THRESHOLD
from experiments.grug.moe_hero_ep.hero_recipe import DEFAULT_WANDB_PROJECT, HERO_MAX_GRAD_NORM, HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    InitialCheckpoint,
    LadderStage,
    build_ladder_stage_run,
    ladder_layout,
    ladder_schedule,
)
from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.optimizer import ScheduleExtension


@dataclasses.dataclass(frozen=True)
class LogScaling:
    """Mochi's 262K query log scaling; see ``GrugModelConfig.log_scaling_n_floor``."""

    n_floor: int
    alpha: float
    power: float


@dataclasses.dataclass(frozen=True)
class LCEPhase:
    seq_len: int
    qk_mult: float
    schedule_share: float
    """Fraction of the rung's schedule spent at ``seq_len``."""
    log_scaling: LogScaling | None


# Mochi's 390,251-step schedule trained at 4K to step 257,553, at 16K to 372,000 and at 65K to the end. Its
# 262K extension then trained 3,240 steps past the schedule.
MOCHI_SCHEDULE_STEPS = 390_251
MOCHI_262K_EXTENSION_STEPS = 3_240
LCE_16K = LCEPhase(
    seq_len=16_384,
    qk_mult=1.48,
    schedule_share=(372_000 - 257_553) / MOCHI_SCHEDULE_STEPS,
    log_scaling=None,
)
LCE_65K = LCEPhase(
    seq_len=65_536,
    qk_mult=1.66,
    schedule_share=(MOCHI_SCHEDULE_STEPS - 372_000) / MOCHI_SCHEDULE_STEPS,
    log_scaling=None,
)
LCE_262K = LCEPhase(
    seq_len=262_144,
    qk_mult=1.66,
    schedule_share=MOCHI_262K_EXTENSION_STEPS / MOCHI_SCHEDULE_STEPS,
    log_scaling=LogScaling(n_floor=65_536, alpha=0.1, power=2.0),
)
# In training order.
LCE_PHASES = (LCE_16K, LCE_65K, LCE_262K)
# The learning rate reaches its final ratio at the end of this phase; later phases extend the decay.
LCE_DECAY_END_PHASE = LCE_65K
# Mochi's 262K extension moved its learning rate from the schedule's floor to 1% of peak.
LCE_FINAL_LR_RATIO = 0.01


@dataclasses.dataclass(frozen=True)
class LCEContinuation:
    """Where an LCE phase sits past a rung's 4K schedule."""

    start_step: int
    stop_step: int
    schedule_extension: ScheduleExtension


def lce_continuation(schedule_steps: int, phase: LCEPhase) -> LCEContinuation:
    """Where ``phase`` sits past a 4K schedule of ``schedule_steps`` steps."""
    index = LCE_PHASES.index(phase)
    phase_steps = [max(1, round(p.schedule_share * schedule_steps)) for p in LCE_PHASES]
    decay_phases = max(index, LCE_PHASES.index(LCE_DECAY_END_PHASE)) + 1
    return LCEContinuation(
        start_step=schedule_steps + sum(phase_steps[:index]),
        stop_step=schedule_steps + sum(phase_steps[: index + 1]),
        schedule_extension=ScheduleExtension(steps=sum(phase_steps[:decay_phases]), final_lr_ratio=LCE_FINAL_LR_RATIO),
    )


def lce_model(model: GrugModelConfig, phase: LCEPhase) -> GrugModelConfig:
    """``model`` at ``phase``'s context length and attention scaling."""
    model = dataclasses.replace(model, max_seq_len=phase.seq_len, qk_mult=phase.qk_mult)
    if phase.log_scaling is None:
        return model
    return dataclasses.replace(
        model,
        log_scaling_n_floor=phase.log_scaling.n_floor,
        log_scaling_alpha=phase.log_scaling.alpha,
        log_scaling_power=phase.log_scaling.power,
    )


def build_h100_ladder_lce_run(
    *,
    run_id: str,
    size: str,
    phase: LCEPhase,
    initialize_from: ArtifactStep[HeroThroughputResult],
    seed: int = 0,
    mixture_switch_fraction: float | None = None,
    nodes: int | None = None,
    context_axis_size: int = 1,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    version: str | None = None,
) -> ArtifactStep[HeroThroughputResult]:
    """Train the rung ``size`` through ``phase``, from the final checkpoint of ``initialize_from``.

    ``initialize_from`` is the previous stage's run: the 4K run for ``LCE_16K``, else the previous phase.
    ``nodes`` and ``context_axis_size`` set the layout as in ``build_h100_ladder_run``; ``seed`` and
    ``mixture_switch_fraction`` must match the rung's 4K run so the data stages line up.
    """
    layout = ladder_layout(size, nodes=nodes, context_axis_size=context_axis_size)
    schedule = ladder_schedule(layout.rung)
    continuation = lce_continuation(schedule.steps, phase)
    stage = LadderStage(
        model=lce_model(schedule.model, phase),
        optimizer=dataclasses.replace(schedule.optimizer, schedule_extension=continuation.schedule_extension),
        train_batch_size=schedule.tokens_per_step // phase.seq_len,
        stop_step=continuation.stop_step,
        steps_per_eval=max(1, round((continuation.stop_step - continuation.start_step) / 4)),
        max_grad_norm=HERO_MAX_GRAD_NORM,
        initialize_from=InitialCheckpoint(initialize_from, continuation.start_step),
        long_context_start_step=continuation.start_step if phase.seq_len > LONG_CONTEXT_THRESHOLD else None,
    )
    return build_ladder_stage_run(
        run_id=run_id,
        size=size,
        layout=layout,
        context_axis_size=context_axis_size,
        schedule=schedule,
        stage=stage,
        seed=seed,
        mixture_switch_fraction=mixture_switch_fraction,
        checkpoint_every=None,
        wandb_project=wandb_project,
        version=version,
    )
