# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise checkpoint recovery or local tool turns on one GB200 rack."""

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

from experiments.post_training.mochi_assets import MOCHI_RESTART_PROBE
from experiments.post_training.mochi_levanter.local_turns import local_turns_step
from experiments.post_training.mochi_rl import _MODEL, MOCHI, _ONE_RACK_PLAN, _TRAIN_LONG_3RACK, ONE_RACK
from experiments.post_training.rl_agentic_recipe import TOOL_TURNS
from experiments.post_training.rl_compose import cluster_config_path, selection_artifact
from experiments.post_training.rl_presets import Training


class Probe(StrEnum):
    RESTART = "restart"
    LOCAL_TOOLS = "local-tools"

    @property
    def run_name(self) -> str:
        return f"rl/mochi-levanter/{self.value}"


def probe_spec(probe: Probe, version: str) -> SkyRLSpec:
    """Bind two updates to the selected workload and checkpoint schedule."""
    plan = replace(
        _ONE_RACK_PLAN,
        inference_engine_expert_parallel_size=16,
        inference_engine_data_parallel_size=16,
        entrypoint=RLEntrypoint.LEVANTER_TRAIN.value,
    )
    training = Training(plan)
    preset = _TRAIN_LONG_3RACK
    config = preset.recipe.config.merge(
        RecipePatch(
            trainer=sections.Trainer(
                strategy="levanter",
                model_load_retry=sections.ModelLoadRetry(max_retries=0),
                placement=sections.Placement(policy_strict_spread_pg=True, policy_per_gpu_bundles=False),
                distributed=sections.Distributed(
                    placement_group_timeout_seconds=900, worker_collective_timeout_seconds=1800
                ),
                logger=("console", "records"),
                max_steps=2,
                micro_forward_batch_size_per_gpu=plan.micro_train_batch_size_per_gpu,
                eval_interval=-1,
                resume_mode="latest",
                ckpt_interval=2,
                restore_dataloader_state=True,
                reset_global_step_on_resume=False,
                training_metrics=True,
                hf_save_interval=-1,
                batch_builder="driver",
                rollout_buffer=sections.RolloutBuffer(batch_policy="rolling", max_staleness_steps=3, max_in_flight=48),
                policy=sections.Policy(megatron_config=sections.PolicyMegatronConfig(moe_router_replay=True)),
            ),
            generator=sections.Generator(
                enable_http_endpoint=False,
                r3_transport="by_value",
                model_loading="stream",
                inference_stats_interval=1,
                sampling_params=sections.SamplingParams(logprobs=0),
                engine_init_kwargs={"enable_return_routed_experts": True},
            ),
        )
    )
    if probe is Probe.RESTART:
        selection = selection_artifact(preset.tasks)
        config = config.merge(
            RecipePatch(trainer=sections.Trainer(run_name=MOCHI_RESTART_PROBE, ckpt_interval=1))
        )
    else:
        selection = local_turns_step(version)
        mix = MOCHI.by_name["train-long-agentic-3rack"].batch_mix
        assert mix is not None and config.context_budget is not None
        groups = mix.groups(plan.train_batch_size, {"agentic", "nonagentic"})
        config = config.merge(
            RecipePatch(
                context_budget=config.context_budget.replace(max_turns=TOOL_TURNS),
                trainer=sections.Trainer(
                    rollout_buffer=sections.RolloutBuffer(batch_policy="full_batch", groups_per_family=groups)
                ),
                environment=sections.Environment(
                    task_sessions={
                        "factory_order": ["shellsim"],
                        "task_spec": {"session": {"max_turns": TOOL_TURNS}},
                    }
                ),
            )
        )
    data = training.training_data(selection)
    return SkyRLSpec(
        name=probe.run_name,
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


def probe_step(probe: Probe, version: str) -> ArtifactStep[SkyRLRun]:
    hours = 2 if probe is Probe.RESTART else 6
    execution = IrisSkyRLExecution(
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
        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
        role_topology=ONE_RACK.role_topology,
    )

    return skyrl_step(probe_spec(probe, version), execution, export_hf=False)


@click.command(help=__doc__)
@click.option("--probe", type=click.Choice([item.value for item in Probe]), required=True)
@rl_build_options
def main(probe: str) -> ArtifactStep[SkyRLRun]:
    selected = Probe(probe)
    return probe_step(selected, resolve_version(selected.run_name, None))


if __name__ == "__main__":
    main()
