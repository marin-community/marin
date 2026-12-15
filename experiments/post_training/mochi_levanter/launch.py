# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run Mochi step-400407 publication, long capture or integrated SkyRL training."""

from dataclasses import replace
from enum import StrEnum

import click
import yaml
from iris.rpc import job_pb2
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import (
    IRIS_HUB_CLUSTER_CONFIG,
    IrisSkyRLExecution,
    SkyRLRun,
    SkyRLSpec,
    SkyRLTopology,
    skyrl_step,
)
from skyrlrecipe import RecipePatch, RLEntrypoint, sections

from experiments.post_training.mochi_levanter.local_turns import local_turns_step
from experiments.post_training.mochi_rl import _MODEL, _ONE_RACK_PLAN, _TRAIN_LONG_3RACK, MOCHI, ONE_RACK
from experiments.post_training.rl_agentic_recipe import TOOL_TURNS
from experiments.post_training.rl_compose import cluster_config_path, selection_artifact, training_panel
from experiments.post_training.rl_presets import Training
from experiments.post_training.task_sets import task_set_ref


class Mode(StrEnum):
    PUBLICATION = "publication"
    CAPTURE = "capture"
    SMOKE = "smoke"
    RESTART = "restart"
    TRAIN = "train"

    @property
    def updates(self) -> int:
        return {Mode.SMOKE: 2, Mode.RESTART: 2, Mode.TRAIN: 25}.get(self, 0)

    @property
    def entrypoint(self) -> RLEntrypoint:
        if self is Mode.PUBLICATION:
            return RLEntrypoint.LEVANTER_SYNC
        if self is Mode.CAPTURE:
            return RLEntrypoint.LEVANTER_CAPTURE
        return RLEntrypoint.LEVANTER_TRAIN


class Workload(StrEnum):
    SINGLE_TURN = "single-turn"
    LOCAL_TOOLS = "local-tools"
    AGENTIC_ROLLING = "agentic-rolling"
    AGENTIC_BALANCED = "agentic-balanced"

    @property
    def uses_daytona(self) -> bool:
        return self in (Workload.AGENTIC_ROLLING, Workload.AGENTIC_BALANCED)


def experiment_name(mode: Mode, top_k: int, workload: Workload) -> str:
    panel = "" if workload is Workload.SINGLE_TURN else f"-{workload.value}"
    suffix = f"-centered-{top_k}" if top_k else ""
    return f"rl/mochi-levanter/{mode.value}{panel}{suffix}"


def experiment_spec(version: str, mode: Mode, *, top_k: int, workload: Workload) -> SkyRLSpec:
    """Use 16 serving GPUs and either 16 publication or 48 training GPUs."""
    if mode is Mode.PUBLICATION and top_k:
        raise click.UsageError("Use --top-k only with capture or training")
    if workload is not Workload.SINGLE_TURN and not mode.updates:
        raise click.UsageError("Agentic workloads require --mode smoke or train")
    if mode is Mode.RESTART and (workload is not Workload.SINGLE_TURN or top_k):
        raise click.UsageError("The two-stage restart probe uses the single-turn workload with --top-k 0")
    balanced = workload in (Workload.AGENTIC_BALANCED, Workload.LOCAL_TOOLS)
    plan = replace(
        _ONE_RACK_PLAN,
        policy_num_nodes=_ONE_RACK_PLAN.policy_num_nodes if mode.updates else 4,
        inference_engine_expert_parallel_size=16,
        inference_engine_data_parallel_size=16,
        entrypoint=mode.entrypoint.value,
    )
    routes = mode is not Mode.PUBLICATION
    training = Training(plan)
    preset = MOCHI.by_name["train-long-agentic-3rack"] if workload.uses_daytona else _TRAIN_LONG_3RACK
    config = preset.recipe.config.merge(
        RecipePatch(
            trainer=sections.Trainer(
                strategy="levanter",
                model_load_retry=sections.ModelLoadRetry(max_retries=0),
                placement=sections.Placement(policy_strict_spread_pg=True, policy_per_gpu_bundles=False),
                distributed=sections.Distributed(
                    placement_group_timeout_seconds=900, worker_collective_timeout_seconds=1800
                ),
                logger=("console", "records") if mode.updates else ("console",),
                max_steps=mode.updates or 1,
                micro_forward_batch_size_per_gpu=plan.micro_train_batch_size_per_gpu,
                eval_interval=-1,
                resume_mode="latest" if mode.updates else "none",
                verify_levanter_continuation=mode is Mode.TRAIN,
                # Keep one mid-run recovery point and the final checkpoint on the 25-step run.
                ckpt_interval=(mode.updates + 1) // 2 if mode.updates > 2 else mode.updates,
                hf_save_interval=-1,
                batch_builder="driver",
                rollout_buffer=sections.RolloutBuffer(
                    batch_policy="full_batch" if balanced else "rolling", max_staleness_steps=3, max_in_flight=48
                ),
                policy=sections.Policy(megatron_config=sections.PolicyMegatronConfig(moe_router_replay=routes)),
            ),
            generator=sections.Generator(
                enable_http_endpoint=False,
                r3_transport="by_value",
                model_loading="stream",
                inference_stats_interval=1,
                sampling_params=sections.SamplingParams(logprobs=top_k),
                engine_init_kwargs={"enable_return_routed_experts": routes},
            ),
        )
    )
    if mode is Mode.RESTART:
        config = config.merge(
            RecipePatch(
                trainer=sections.Trainer(
                    run_name="mochi-levanter-restart-probe",
                    ckpt_interval=1,
                    restore_dataloader_state=True,
                    reset_global_step_on_resume=False,
                    training_metrics=True,
                )
            )
        )
    data = ()
    if mode.updates:
        if workload is Workload.LOCAL_TOOLS:
            selection = local_turns_step(version)
            mix = MOCHI.by_name["train-long-agentic-3rack"].batch_mix
            assert mix is not None and config.context_budget is not None
            groups = mix.groups(plan.train_batch_size, {"agentic", "nonagentic"})
            config = config.merge(
                RecipePatch(
                    context_budget=config.context_budget.replace(max_turns=TOOL_TURNS),
                    trainer=sections.Trainer(rollout_buffer=sections.RolloutBuffer(groups_per_family=groups)),
                    environment=sections.Environment(
                        task_sessions={
                            "factory_order": ["shellsim"],
                            "task_spec": {"session": {"max_turns": TOOL_TURNS}},
                        }
                    ),
                )
            )
        elif workload.uses_daytona:
            # Rolling admission takes the first groups to finish. Only full batches
            # can guarantee the preset's per-family quotas at each update.
            preset = replace(
                preset,
                recipe=replace(preset.recipe, layout=replace(ONE_RACK, workload=training)),
                batch_mix=preset.batch_mix if balanced else None,
            )
            selection, config = training_panel(preset, selection_artifact(task_set_ref("snowball-100k-agentic")), config)
        else:
            selection = selection_artifact(preset.tasks)
        data = training.training_data(selection)
    return SkyRLSpec(
        name=experiment_name(mode, top_k, workload),
        version=version,
        config_yaml=yaml.safe_dump(config.to_skyrl(), sort_keys=False),
        # The pinned export already exists. A temporary RL run should not register
        # a second copy of its provenance under the temporary output prefix.
        model=replace(_MODEL, step=replace(_MODEL.step, read_only=True)),
        train_data=data,
        validation_data=(),
        topology=SkyRLTopology(
            num_nodes=plan.num_nodes, gpus_per_node=plan.gpus_per_node, gpu_variant=ONE_RACK.gpu_variant, role_plan=plan
        ),
        retention=preset.retention,
        seed=preset.seed,
    )


def execution(mode: Mode, workload: Workload) -> IrisSkyRLExecution:
    agentic = workload is not Workload.SINGLE_TURN
    hours = {Mode.PUBLICATION: 1, Mode.CAPTURE: 2, Mode.SMOKE: 6 if agentic else 2, Mode.RESTART: 2, Mode.TRAIN: 6}[mode]
    return IrisSkyRLExecution(
        cluster=ONE_RACK.cluster,
        cluster_config=cluster_config_path(ONE_RACK.cluster),
        cpu=ONE_RACK.host_cpu,
        memory=ONE_RACK.host_memory,
        disk=ONE_RACK.host_disk,
        priority="batch",
        max_retries=0,
        target_cluster=ONE_RACK.cluster,
        parent_cluster_config=IRIS_HUB_CLUSTER_CONFIG,
        coordinator_timeout_hours=hours + 1,
        job_timeout_seconds=hours * 3600,
        required_env_vars=("DAYTONA_RL_API_KEY",) if workload.uses_daytona else (),
        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
        role_topology=ONE_RACK.role_topology,
    )


@click.command(help=__doc__)
@click.option("--mode", type=click.Choice([item.value for item in Mode]), required=True)
@click.option("--top-k", type=click.IntRange(0, 128), default=0, help="Behavior candidates for score centering.")
@click.option("--workload", type=click.Choice([item.value for item in Workload]), default=Workload.SINGLE_TURN.value)
@rl_build_options
def main(mode: str, top_k: int, workload: str) -> ArtifactStep[SkyRLRun]:
    selection = Mode(mode)
    panel = Workload(workload)
    version = resolve_version(experiment_name(selection, top_k, panel), None)
    spec = experiment_spec(version, selection, top_k=top_k, workload=panel)
    return skyrl_step(spec, execution(selection, panel), export_hf=False)


if __name__ == "__main__":
    main()
