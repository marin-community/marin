# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare learning on matched Mochi batches and a fixed held-out panel."""

from dataclasses import replace
from enum import StrEnum

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import SkyRLRun, SkyRLSpec, skyrl_step
from skyrlrecipe import RecipePatch, RLEntrypoint, sections

from experiments.post_training.mochi_levanter.launch import Mode, Workload, execution
from experiments.post_training.mochi_rl import _DSPARK, _MODEL, _TRAIN_LONG_3RACK, ONE_RACK, THREE_RACK
from experiments.post_training.rl_compose import run_spec
from experiments.post_training.rl_presets import Preset, Training


class Backend(StrEnum):
    MEGATRON = "megatron"
    LEVANTER = "levanter"


class Rollouts(StrEnum):
    SYNCHRONOUS = "synchronous"
    PIPELINED = "pipelined"


assert isinstance(THREE_RACK.workload, Training)
_FOUR_RACK = replace(
    THREE_RACK,
    name="mochi-four-rack",
    workload=Training(replace(THREE_RACK.workload.plan, num_inference_engines=12)),
)
_LAYOUTS = {1: ONE_RACK, 3: THREE_RACK, 4: _FOUR_RACK}


def matched_preset(
    backend: Backend,
    updates: int,
    *,
    racks: int = 1,
    rollouts: Rollouts = Rollouts.SYNCHRONOUS,
    score_top_k: int = 0,
    dspark_tokens: int = 0,
) -> Preset:
    """Hold serving, optimizer, rollout admission and evaluation fixed across trainers."""
    if (dspark_tokens or racks == 4) and backend is not Backend.LEVANTER:
        raise ValueError("The DSpark and four-rack probes require the Levanter learner")
    if score_top_k and backend is not Backend.LEVANTER:
        raise ValueError("Score centering requires the Levanter learner")
    source = _TRAIN_LONG_3RACK.with_updates(updates)
    layout = _LAYOUTS[racks]
    assert isinstance(layout.workload, Training)
    entrypoint = RLEntrypoint.LEVANTER_TRAIN if backend is Backend.LEVANTER else RLEntrypoint.TASKCOMPENDIUM
    plan = replace(
        layout.workload.plan,
        inference_engine_expert_parallel_size=16,
        inference_engine_data_parallel_size=16,
        entrypoint=entrypoint.value,
    )
    layout = replace(layout, workload=Training(plan))
    # Pipelined runs inherit Mochi's full-batch leases and concurrency window.
    buffer = sections.RolloutBuffer()
    if rollouts is Rollouts.SYNCHRONOUS:
        buffer = sections.RolloutBuffer(
            batch_policy="full_batch", max_staleness_steps=0, max_in_flight=plan.train_batch_size
        )
    draft = None
    if dspark_tokens:
        draft = sections.SpeculativeDecoding(method="dspark", model=_DSPARK, num_speculative_tokens=dspark_tokens)
    config = source.recipe.config.merge(
        RecipePatch(
            trainer=sections.Trainer(
                strategy=entrypoint.strategy,
                training_metrics=True,
                model_load_retry=sections.ModelLoadRetry(max_retries=0),
                distributed=sections.Distributed(
                    placement_group_timeout_seconds=900, worker_collective_timeout_seconds=1800
                ),
                logger=("console", "records"),
                batch_builder="driver",
                rollout_buffer=buffer,
            ),
            generator=sections.Generator(
                r3_transport="by_value",
                speculative_decoding=draft,
                model_loading="stream",
                inference_stats_interval=1,
                sampling_params=sections.SamplingParams(logprobs=score_top_k),
                engine_init_kwargs={"enable_return_routed_experts": True},
            ),
        )
    )
    (evaluation,) = source.evaluations
    # Include a midpoint in Mochi's ten-update learning comparison. Keep the
    # two-update smoke to pre/post and the longer runs on a ten-step cadence.
    interval = 5 if updates == 10 else min(updates, 10)
    return replace(
        source,
        recipe=replace(source.recipe, layout=layout, config=config),
        model=replace(_MODEL, step=replace(_MODEL.step, read_only=True)),
        speculative_decoding_model=None,
        evaluations=(replace(evaluation, at_start=True, every=interval),),
    )


def matched_spec(
    name: str,
    version: str,
    backend: Backend,
    updates: int,
    *,
    racks: int = 1,
    rollouts: Rollouts = Rollouts.SYNCHRONOUS,
    score_top_k: int = 0,
    dspark_tokens: int = 0,
) -> SkyRLSpec:
    """Reserve a four-GPU bundle per learner host before starting vLLM."""
    preset = matched_preset(
        backend, updates, racks=racks, rollouts=rollouts, score_top_k=score_top_k, dspark_tokens=dspark_tokens
    )
    spec = run_spec(preset, name=name)
    # Placement is owned by the runner and cannot be set in the source preset.
    config = RecipePatch.from_document(yaml.safe_load(spec.config_yaml)).merge(
        RecipePatch(trainer=sections.Trainer(placement=sections.Placement(policy_strict_spread_pg=True)))
    )
    return replace(spec, version=version, config_yaml=yaml.safe_dump(config.to_skyrl(), sort_keys=False))


@click.command(help=__doc__)
@click.option("--backend", type=click.Choice([b.value for b in Backend]), required=True)
@click.option("--updates", type=click.IntRange(2, 120), required=True)
@click.option("--racks", type=click.Choice(tuple(_LAYOUTS)), default=1, show_default=True)
@click.option(
    "--rollouts",
    type=click.Choice([mode.value for mode in Rollouts]),
    default=Rollouts.SYNCHRONOUS.value,
    show_default=True,
    help="Use pipelined to overlap Mochi rollout generation with training on earlier batches.",
)
@click.option("--score-top-k", type=click.IntRange(0, 128), default=0, help="Behavior candidates for score centering.")
@click.option("--dspark-tokens", type=click.IntRange(1, 8), help="Proposals per round from the frozen Mochi draft.")
@rl_build_options
def main(
    backend: str, updates: int, racks: int, rollouts: str, score_top_k: int, dspark_tokens: int | None
) -> ArtifactStep[SkyRLRun]:
    suffix = "" if racks == 1 else f"-{racks}rack"
    mode = Rollouts(rollouts)
    if mode is Rollouts.PIPELINED:
        suffix += f"-{mode}"
    if score_top_k:
        suffix += f"-sc{score_top_k}"
    if dspark_tokens:
        suffix += f"-dspark{dspark_tokens}"
    name = f"rl/mochi-levanter/qualification-{backend}{suffix}-{updates}"
    version = resolve_version(name, None)
    spec = matched_spec(
        name,
        version,
        Backend(backend),
        updates,
        racks=racks,
        rollouts=mode,
        score_top_k=score_top_k,
        dspark_tokens=dspark_tokens or 0,
    )
    base = execution(Mode.SMOKE if updates == 2 else Mode.TRAIN, Workload.SINGLE_TURN)
    return skyrl_step(spec, base, export_hf=False)


if __name__ == "__main__":
    main()
