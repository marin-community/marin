# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add frozen-token mismatch probes to existing synchronous Megatron recipes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import click
import yaml
from marin.execution.artifact import Artifact
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep
from marin.experiment.namespacing import user_owned_name
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import (
    ArtifactDataSource,
    ArtifactHfModel,
    IrisSkyRLExecution,
    SkyRLRetentionPolicy,
    SkyRLRolePlan,
    SkyRLRun,
    SkyRLSpec,
    SkyRLTopology,
    skyrl_step,
)
from marin.training.training import LevanterCheckpoint
from skyrlrecipe import RecipePatch, RLEntrypoint, SkyRLRecipe, sections

from experiments.post_training.iceball_micro import ICEBALL_RL_RECIPE, iceball_rl_execution, iceball_rl_spec

ROUTER_REPLAY_MODE = "router_replay"
ROUTER_REPLAY_FILTERED_MODE = "router_replay_filtered"
REPLAY_MODES = (ROUTER_REPLAY_MODE, ROUTER_REPLAY_FILTERED_MODE)
# Marin prefix env var required by every SkyRL Iris launch.
MARIN_PREFIX_ENV = "MARIN_PREFIX"

BF16_BASELINE_ARM = "bf16"
BF16_REPEAT_ARM = "bf16-repeat"
VLLM_FP32_ARM = "vllm-fp32"
MEGATRON_FP32_ARM = "megatron-fp32"
BOTH_FP32_ARM = "both-fp32"


class HeadPrecision(NamedTuple):
    """Per-arm LM-head dtype choices for serving and for the learner."""

    serving_fp32: bool
    learner_fp32: bool


# Head-precision arms shared by the Snowball and Mochi probes.
HEAD_PRECISION = {
    BF16_BASELINE_ARM: HeadPrecision(False, False),
    BF16_REPEAT_ARM: HeadPrecision(False, False),
    VLLM_FP32_ARM: HeadPrecision(True, False),
    MEGATRON_FP32_ARM: HeadPrecision(False, True),
    BOTH_FP32_ARM: HeadPrecision(True, True),
}

FP32_HEAD_DTYPE = "float32"
BF16_HEAD_DTYPE = "bfloat16"
# vLLM engine-config keys that select the LM head's dtype on load.
HF_OVERRIDES_KEY = "hf_overrides"
HEAD_DTYPE_KEY = "head_dtype"
HEAD_DTYPE_OVERRIDE = {HF_OVERRIDES_KEY: {HEAD_DTYPE_KEY: FP32_HEAD_DTYPE}}


def head_patch() -> RecipePatch:
    """Serve with an FP32 LM head by overriding the vLLM dtype on load."""
    return RecipePatch(generator=sections.Generator(engine_init_kwargs=HEAD_DTYPE_OVERRIDE))


def require_head_reuse(arm: str, reuse_probe: str | None) -> None:
    """The BF16 arm collects responses; every other arm reuses its archive."""
    if (arm == BF16_BASELINE_ARM) != (reuse_probe is None):
        raise ValueError("The first BF16 arm collects responses; every other arm must reuse its probe archive")


def scoring_probe_settings(
    prompt_count: int, samples_per_prompt: int, reuse_probe: str | None, seed: int
) -> ProbeSettings:
    """Settings for a scoring-only probe: collect once in BF16, rescore elsewhere."""
    return ProbeSettings(
        seed=seed,
        prompt_count=prompt_count,
        samples_per_prompt=samples_per_prompt,
        updates=0,
        keep_fraction=1.0,
        cache_mode="off",
        reuse_probe=reuse_probe,
        resume_path=None,
        extra_trainer_modes=(ROUTER_REPLAY_MODE,),
    )


def head_probe_recipe(recipe: SkyRLRecipe, settings: ProbeSettings, arm: str) -> SkyRLRecipe:
    """Merge the probe patch and, for FP32-serving arms, the FP32 head patch."""
    serving_fp32, _ = HEAD_PRECISION[arm]
    merged = recipe.merge(probe_patch(settings))
    return merged.merge(head_patch()) if serving_fp32 else merged


def head_probe_step(
    recipe: SkyRLRecipe,
    plan: SkyRLRolePlan,
    execution: IrisSkyRLExecution,
    *,
    artifact_name: str,
    gpu_variant: str,
    model: ArtifactStep[LevanterCheckpoint],
    tokenizer: str,
    tokenizer_revision: str,
    dataset: ArtifactDataSource,
    seed: int,
) -> ArtifactStep[SkyRLRun]:
    """Assemble the SkyRL step for one head-precision arm.

    The step binds the model, dataset and topology derived from ``plan``;
    scoring-only behavior comes from the probe settings in the recipe the
    caller passes, and no checkpoints are exported.
    """
    document = recipe.to_skyrl()
    declared_entrypoint = RLEntrypoint(document.pop("entrypoint"))
    name = user_owned_name(artifact_name)
    return skyrl_step(
        SkyRLSpec(
            name=name,
            version=resolve_version(name, None),
            config_yaml=yaml.safe_dump(document, sort_keys=False),
            model=ArtifactHfModel(model, tokenizer, tokenizer_revision, relative_path=""),
            train_data=(dataset,),
            validation_data=(dataset,),
            topology=SkyRLTopology(
                num_nodes=plan.num_nodes,
                gpus_per_node=plan.gpus_per_node,
                gpu_variant=gpu_variant,
                role_plan=replace(plan, entrypoint=declared_entrypoint.value),
            ),
            retention=SkyRLRetentionPolicy(resume_checkpoint_count=1, temporary_storage_ttl_days=30),
            seed=seed,
        ),
        execution,
        export_hf=False,
    )


@dataclass(frozen=True)
class ProbeSettings:
    seed: int
    prompt_count: int
    samples_per_prompt: int
    updates: int
    keep_fraction: float
    cache_mode: Literal["off", "on", "both"]
    reuse_probe: str | None
    resume_path: str | None
    extra_trainer_modes: tuple[Literal[ROUTER_REPLAY_MODE, ROUTER_REPLAY_FILTERED_MODE], ...] = ()


def probe_patch(settings: ProbeSettings) -> RecipePatch:
    """Configure frozen-token collection and scoring for an Iceball probe."""
    trainer = sections.Trainer(
        mismatch_probe=sections.MismatchProbe(
            enabled=True,
            prompts=sections.Prompts(count=settings.prompt_count, samples_per_prompt=settings.samples_per_prompt),
            seed=settings.seed,
            archive_uri=None,
            reuse_probe=settings.reuse_probe,
            updates=settings.updates,
            extra_trainer_modes=settings.extra_trainer_modes,
            filtered_replay=sections.FilteredReplay(keep_fraction=settings.keep_fraction),
            rescore_prefix_cache=settings.cache_mode,
        ),
    )
    if settings.updates == 0:
        trainer = trainer.replace(ckpt_interval=-1, hf_save_interval=-1)
    if settings.extra_trainer_modes:
        trainer = trainer.replace(
            policy=sections.Policy(megatron_config=sections.PolicyMegatronConfig(moe_router_replay=True))
        )
    if settings.resume_path is not None:
        trainer = trainer.replace(
            resume_mode="from_path", resume_path=settings.resume_path, reset_global_step_on_resume=False
        )
    return RecipePatch(
        trainer=trainer,
        generator=sections.Generator(
            enable_prefix_caching=settings.cache_mode != "off",
            engine_init_kwargs={
                "logprobs_mode": "processed_logprobs",
                "generation_config": "vllm",
                **({"enable_return_routed_experts": True} if settings.extra_trainer_modes else {}),
            },
            sampling_params=sections.SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
                logprobs=0,
            ),
        ),
    )


def probe_step(spec: SkyRLSpec, execution: IrisSkyRLExecution, settings: ProbeSettings) -> ArtifactStep[SkyRLRun]:
    """Launch an Iceball probe using its model, data and execution topology."""
    # Exact-token GSM8K transport renders Iceball prompts with this template.
    recipe = ICEBALL_RL_RECIPE.merge(
        RecipePatch(
            generator=sections.Generator(
                chat_template=sections.ChatTemplate(source="name", name_or_path="qwen3_with_thinking")
            )
        ),
        probe_patch(settings),
    )
    name = user_owned_name(f"checkpoints/mismatch-probe/{spec.name.rsplit('/', 1)[-1]}")
    probe_spec = replace(
        spec,
        name=name,
        version=resolve_version(name, None),
        config_yaml=yaml.safe_dump(recipe.to_skyrl(), sort_keys=False),
        retention=replace(spec.retention, temporary_storage_ttl_days=30),
        seed=settings.seed,
    )
    return skyrl_step(probe_spec, execution, export_hf=False)


@click.command(help=__doc__)
@click.option("--model-uri", required=True, help="Existing Iceball SFT artifact root containing its HF exports.")
@click.option("--data-uri", required=True, help="Existing Iceball GSM8K artifact root.")
@click.option("--input-version", required=True, help="Version identifying the adopted model and data artifacts.")
@click.option("--resume-path")
@click.option("--reuse-probe")
@click.option("--seed", type=int, default=17, show_default=True)
@click.option("--prompt-count", type=click.IntRange(min=1), default=2, show_default=True)
@click.option("--samples-per-prompt", type=click.IntRange(min=1), default=2, show_default=True)
@click.option("--updates", type=click.IntRange(min=0), default=2, show_default=True)
@click.option("--keep-fraction", type=click.FloatRange(min=0, max=1, min_open=True), default=0.5, show_default=True)
@click.option("--rescore-prefix-cache", "cache_mode", type=click.Choice(("off", "on", "both")), default="off")
@click.option("--extra-trainer-mode", "extra_trainer_modes", multiple=True, type=click.Choice(REPLAY_MODES))
@rl_build_options
def main(
    model_uri: str,
    data_uri: str,
    input_version: str,
    resume_path: str | None,
    reuse_probe: str | None,
    seed: int,
    prompt_count: int,
    samples_per_prompt: int,
    updates: int,
    keep_fraction: float,
    cache_mode: Literal["off", "on", "both"],
    extra_trainer_modes: tuple[Literal[ROUTER_REPLAY_MODE, ROUTER_REPLAY_FILTERED_MODE], ...],
) -> ArtifactStep[SkyRLRun]:
    model = ArtifactStep.adopt(
        user_owned_name("checkpoints/iceball-micro-sft"), input_version, model_uri, kind=LevanterCheckpoint
    )
    data: ArtifactStep[Artifact] = ArtifactStep.adopt(
        user_owned_name("documents/iceball-micro-gsm8k-skyrl"), input_version, data_uri
    )
    settings = ProbeSettings(
        seed=seed,
        prompt_count=prompt_count,
        samples_per_prompt=samples_per_prompt,
        updates=updates,
        keep_fraction=keep_fraction,
        cache_mode=cache_mode,
        reuse_probe=reuse_probe,
        resume_path=resume_path,
        extra_trainer_modes=extra_trainer_modes,
    )
    spec = iceball_rl_spec(model, data)
    return probe_step(spec, iceball_rl_execution(), settings)


if __name__ == "__main__":
    main()
