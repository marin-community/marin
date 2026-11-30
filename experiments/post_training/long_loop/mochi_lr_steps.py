# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the Mochi LR/step-count subset of #12103 from the recorded .715 control."""

import copy
import dataclasses
import json
import os
from enum import StrEnum
from functools import partial
from pathlib import Path

import click
from fray.types import ResourceConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply, materialized_config
from marin.execution.remote import remote
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import SkyRLCheckpointStorage, SkyRLPolicyModel
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import require_secret
from rigging.timing import Duration
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL

from experiments.evaluation.micro210 import ServingProfileName, micro210_artifact_step, registered_serving_profile
from experiments.post_training.long_loop.campaign import CAMPAIGN_SECRET_NAMES, apply_coordinator_memory
from experiments.post_training.long_loop.campaign_daytona import (
    PURGE_RUNTIME_ARG,
    CampaignSnapshotPurge,
    purge_before_campaign_submission,
)
from experiments.post_training.long_loop.launch_validation import validate_before_allocation, validate_launch
from experiments.post_training.long_loop.mochi_layout import qualified_mochi_round
from experiments.post_training.long_loop.mochi_lr_data import prepare_validation_pool
from experiments.post_training.long_loop.rl_terminal_evaluation import best_and_final_evaluations
from experiments.post_training.long_loop.round_runner import (
    AdoptedRlRound,
    adopted_round_rl,
    load_round,
)

CONTROL = Path(__file__).with_name("lr_steps") / "control715.yaml"
CONTROL_POOL_SHA256 = "52ce81fbcc804e7a9a027bc8d5985b566ca550b431370d231f121c9f08d4cdea"


class Arm(StrEnum):
    STEPS = "lr-s-150"
    LR3 = "lr-3e-5"
    LR10 = "lr-1e-4"
    LR3_RATIO = "lr-3e-5-ratio"
    LR10_RATIO = "lr-1e-4-ratio"
    LR10_RATIO_STALE1 = "lr-1e-4-ratio-stale1"
    LR3_RATIO_SCALE2 = "lr-3e-5-ratio-scale2"
    LR3_RATIO_SCALE4 = "lr-3e-5-ratio-scale4"
    LR3_RATIO_SHAPE1 = "lr-3e-5-ratio-shape1"


def arm_round(
    arm: Arm, version: str, pool_uri: str, *, native_checkpoint: str | None = None, resume_elapsed: int = 0
) -> AdoptedRlRound:
    """Preserve the control recipe except the arm and the shared validation/save protocol."""
    control = load_round(CONTROL)
    if not isinstance(control, AdoptedRlRound):
        raise TypeError("The .715 control must be an adopted RL round")
    recipe = copy.deepcopy(control.rl.recipe)
    trainer = recipe["trainer"]
    if native_checkpoint is not None:
        trainer.update(resume_mode="from_path", restore_dataloader_state=True, reset_global_step_on_resume=False)
    elif resume_elapsed:
        raise ValueError("Resume elapsed time requires a native checkpoint")
    optimizer = trainer["policy"]["optimizer_config"]
    lr3_protocol = arm in (Arm.LR3_RATIO, Arm.LR3_RATIO_SHAPE1, Arm.LR3_RATIO_SCALE2, Arm.LR3_RATIO_SCALE4)
    sampling_scale = {Arm.LR3_RATIO_SCALE2: 2, Arm.LR3_RATIO_SCALE4: 4}.get(arm, 1)
    optimizer["lr"] = {
        Arm.STEPS: 1e-5,
        Arm.LR3: 3e-5,
        Arm.LR10: 1e-4,
        Arm.LR3_RATIO: 3e-5,
        Arm.LR10_RATIO: 1e-4,
        Arm.LR10_RATIO_STALE1: 1e-4,
        Arm.LR3_RATIO_SCALE2: 3e-5,
        Arm.LR3_RATIO_SCALE4: 3e-5,
        Arm.LR3_RATIO_SHAPE1: 3e-5,
    }[arm]
    if lr3_protocol or arm in (Arm.LR10_RATIO, Arm.LR10_RATIO_STALE1):
        optimizer["optimizer_kwargs"]["adam_lr"] = {
            Arm.LR3_RATIO: 6.923076923076923e-6,
            Arm.LR10_RATIO: 2.307692307692308e-5,
            Arm.LR10_RATIO_STALE1: 2.307692307692308e-5,
            Arm.LR3_RATIO_SCALE2: 6.923076923076923e-6,
            Arm.LR3_RATIO_SCALE4: 6.923076923076923e-6,
            Arm.LR3_RATIO_SHAPE1: 6.923076923076923e-6,
        }[arm]
    if arm in (Arm.LR10_RATIO, Arm.LR10_RATIO_STALE1):
        trainer["policy"]["megatron_config"]["transformer_config_kwargs"] = {
            "grug_checkpoint_cpu_offload": True,
        }
    if arm is Arm.LR3_RATIO_SHAPE1:
        # First shaped loop-penalty arm (coordinator-approved 2026-11-30): identical to the
        # lr-3e-5-ratio protocol truncated to 50 steps, with the outcome-gated loop family
        # and overrun charge enabled and all-fail positive advantages clamped. Design and
        # measured reach (98/452 failed finals, 0 pass FP): DESIGN-s1-extension.md in
        # ~/Documents/experiments/active/mochi-loop-detector-replay/.
        trainer["algorithm"]["rloo_clamp_all_fail_positive_advantage"] = True
        shaping = recipe["generator"]["trajectory_reward_shaping"]
        shaping.setdefault("loop", {}).update(max_period_tokens=512, tail_tokens=4096, penalty=1.0)
        shaping.setdefault("non_termination", {})["penalty"] = 1.0
    max_steps = {Arm.STEPS: 150, Arm.LR3_RATIO: 250}.get(arm, 50)
    evaluation_interval = 25 if lr3_protocol or arm is Arm.LR10_RATIO_STALE1 else 50
    if arm is Arm.LR10_RATIO_STALE1:
        trainer["rollout_buffer"]["max_staleness_steps"] = 1
        trainer["report_prompt_exposure"] = True
    trainer["callbacks"] = [
        {**callback, "save_steps": 50} if callback["type"] == "hf_model_save" else callback
        for callback in trainer["callbacks"]
    ] + [
        {
            "type": "evaluation",
            "eval_steps": evaluation_interval,
            "eval_on_train_end": True,
            "eval_before_train": lr3_protocol,
        },
        {
            "type": "best_checkpoint",
            "initial_model_uri": "model-input",
            "ema_window": 5 if lr3_protocol else 1,
            "evaluation_interval": evaluation_interval,
        },
    ]
    trainer.update(eval_interval=evaluation_interval, hf_export_checkpoint="best")
    if arm is Arm.STEPS:
        trainer["checkpoint_keep_every"] = 50
    if lr3_protocol:
        trainer["checkpoint_keep_steps"] = [50]
        trainer["report_prompt_exposure"] = True
        retention = recipe["generator"]["trajectory_retention"]
        validation_checkpoints = max_steps // evaluation_interval + 1
        retention["max_bytes_per_run"] = (max_steps + 1 + validation_checkpoints) * retention["max_bytes_per_step"]
    name = f"mochi-lr-steps/{arm.value}"
    role_plan = {
        **control.rl.role_plan,
        "train_batch_size": control.rl.role_plan["train_batch_size"] * sampling_scale,
        "policy_mini_batch_size": control.rl.role_plan["policy_mini_batch_size"] * sampling_scale,
        "n_samples_per_prompt": control.rl.role_plan["n_samples_per_prompt"] * sampling_scale,
    }
    return qualified_mochi_round(
        dataclasses.replace(
            control,
            name=name,
            slug=f"mochi-{arm.value}",
            version=version,
            evaluation_checkpoints="best_and_final",
            rl=dataclasses.replace(
                control.rl,
                recipe=recipe,
                max_steps=max_steps,
                retained_checkpoints=1,
                native_checkpoint_storage=SkyRLCheckpointStorage.PERMANENT,
                native_checkpoint=native_checkpoint,
                resume_elapsed=resume_elapsed,
                role_plan=role_plan,
                pools={"uri": pool_uri},
                execution={
                    **control.rl.execution,
                    "coordinator_name": f"mochi-{arm.value}-{version}",
                    "coordinator_secret_sources": tuple((name, f"env:{name}") for name in CAMPAIGN_SECRET_NAMES),
                    "job_timeout_seconds": control.rl.execution["job_timeout_seconds"] - resume_elapsed,
                    "coordinator_timeout_hours": (
                        control.rl.execution["coordinator_timeout_hours"] - resume_elapsed // 3600
                    ),
                },
            ),
        )
    )


def validation_pool(version: str) -> ArtifactStep:
    """Prepare the one shared cohort in the control's storage region."""
    control = load_round(CONTROL)
    if not isinstance(control, AdoptedRlRound):
        raise TypeError("The .715 control must be an adopted RL round")
    return apply(
        "mochi-lr-steps/validation-pool",
        remote(
            prepare_validation_pool,
            resources=ResourceConfig.with_cpu(cpu=8, ram="32GB", disk="64GB"),
            timeout=Duration.from_hours(2),
        ),
        version=version,
        source=control.rl.pools["uri"],
        source_manifest_sha256=CONTROL_POOL_SHA256,
        output=OUT,
    )


def arm_graph(spec: AdoptedRlRound) -> tuple[ArtifactStep, ArtifactStep]:
    """Verify data and real-agent admission regionally before native training allocation."""
    training = adopted_round_rl(spec, verify_pool_at_runtime=True)
    original_run = training.run

    def run(config):
        validate_before_allocation(
            config.launch_config_yaml,
            secrets={name: require_secret(name) for name in CAMPAIGN_SECRET_NAMES},
            check_task_inputs=True,
            check_vocabulary=True,
        )
        return original_run(config)

    training = dataclasses.replace(training, run=run)
    return training, arm_evaluation(spec, training)


def arm_evaluation(spec: AdoptedRlRound, training: ArtifactStep) -> ArtifactStep:
    """Bind best/final evaluations to the training root's single named coordinator."""
    profile = registered_serving_profile(ServingProfileName(spec.evaluation_profile))
    profile = dataclasses.replace(
        profile, execution=dataclasses.replace(profile.execution, coordinator_name=spec.rl.execution["coordinator_name"])
    )
    best = micro210_artifact_step(
        SkyRLPolicyModel(training),
        name=f"{spec.name}/micro210",
        version=spec.version,
        serving_profile=profile,
    )
    return best_and_final_evaluations(
        training, best, serving_profile=profile, comparison_step=50 if spec.rl.max_steps == 250 else None
    )


@click.command()
@click.option("--arm", type=click.Choice([arm.value for arm in Arm]), required=True)
@click.option("--validation-pool", "pool_uri", required=True)
@click.option("--validation-output", type=click.Path(path_type=Path), required=True)
@click.option("--native-checkpoint", help="Resume full native state from a committed global_step_N directory.")
@click.option(
    "--resume-elapsed",
    type=click.IntRange(min=0),
    default=0,
    help="Seconds consumed before the checkpoint; recovery preserves the remaining budget.",
)
@click.option(
    "--coordinator-memory", default=None, help="Training allocation memory after a measured host-memory failure."
)
@click.option("--snapshot-reference-registry", multiple=True)
@click.option("--daytona-target", envvar="DAYTONA_TARGET", default="us")
@partial(rl_build_options, before_submit=purge_before_campaign_submission)
def main(
    arm: str,
    pool_uri: str,
    validation_output: Path,
    native_checkpoint: str | None,
    resume_elapsed: int,
    coordinator_memory: str | None,
    snapshot_reference_registry: tuple[str, ...],
    daytona_target: str,
) -> ArtifactStep:
    """Validate and run an arm with canonical native training and frozen best/final evaluation."""
    configure_coreweave_s3()
    version = resolve_version(f"mochi-lr-steps/{arm}", None)
    spec = apply_coordinator_memory(
        arm_round(Arm(arm), version, pool_uri, native_checkpoint=native_checkpoint, resume_elapsed=resume_elapsed),
        coordinator_memory,
    )
    os.environ.update(MARIN_PREFIX=spec.storage.output_prefix, MARIN_TEMP_PREFIX=spec.storage.temporary_prefix)
    training, terminal = arm_graph(spec)
    rendered = materialized_config(training, spec.storage.output_prefix)
    validation_output.mkdir(parents=True, exist_ok=True)
    receipt = validate_launch(rendered.launch_config_yaml, validation_output / "native-controls")
    (validation_output / "plan.json").write_text(
        json.dumps({"round": dataclasses.asdict(spec), "native_validation": receipt}, indent=2)
    )
    return dataclasses.replace(
        terminal,
        runtime_args={
            **terminal.runtime_args,
            PURGE_RUNTIME_ARG: CampaignSnapshotPurge(
                registry_uris=snapshot_reference_registry,
                target=daytona_target,
                api_url=DEFAULT_DAYTONA_API_URL,
                receipt_path=str(validation_output / "snapshot-purge.json"),
            ),
        },
    )


if __name__ == "__main__":
    main()
