# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score frozen Mochi trajectories under a paired LM-head precision ablation.

Mirrors ``snowball_head`` at Mochi's production long-loop geometry (PP24/CP4/
TP1/EP4 trainers plus one DP16/EP16 vLLM engine group) with the mochi131
taskcompendium environment, so the serve-vs-trainer log-prob gap is measured on
the same multi-turn agentic/nonagentic mix production validates against.
"""

from dataclasses import asdict, replace

import click
import yaml
from iris.rpc import job_pb2
from marin.execution.artifact import Artifact
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep
from marin.experiment.namespacing import user_owned_name
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import (
    IRIS_HUB_CLUSTER_CONFIG,
    ArtifactDataSource,
    ArtifactHfModel,
    IrisSkyRLExecution,
    MegatronGeometry,
    SkyRLRetentionPolicy,
    SkyRLRolePlan,
    SkyRLRun,
    SkyRLSpec,
    SkyRLTopology,
    skyrl_step,
)
from marin.training.training import LevanterCheckpoint
from skyrlrecipe import ContextBudget, RecipePatch, RLEntrypoint, SkyRLRecipe, sections
from skyrlrecipe.locality import RoleTopologyMode

from experiments.post_training.mismatch_probe.launch import ProbeSettings, probe_patch

HEAD_PRECISION = {
    "bf16": (False, False),
    "bf16-repeat": (False, False),
    "vllm-fp32": (True, False),
    "megatron-fp32": (False, True),
    "both-fp32": (True, True),
}
GPUS_PER_NODE = 4
POLICY_NUM_NODES = 24
INFERENCE_DP = 16
SAMPLES_PER_PROMPT = 3
PROMPT_COUNT = 200
SEED = 17
CLUSTER = "cw-us-east-08a"
# Bounding the last-PP-stage logits tensor: holdout responses run to the 98304
# trajectory cap, so the vocab reduction is chunked and FP32 arms double the
# unchunked logits the probe exists to measure.
LOGPROB_CHUNK_SIZE = 1024
TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c711b9d8c6faf09"


def mochi_recipe(arm: str, reuse_probe: str | None) -> SkyRLRecipe:
    if (arm == "bf16") != (reuse_probe is None):
        raise ValueError("The first BF16 arm collects responses; every other arm must reuse its probe archive")
    serving_fp32, learner_fp32 = HEAD_PRECISION[arm]
    geometry = asdict(
        MegatronGeometry(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=24,
            context_parallel_size=4,
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=1,
        )
    )
    settings = ProbeSettings(
        seed=SEED,
        prompt_count=PROMPT_COUNT,
        samples_per_prompt=SAMPLES_PER_PROMPT,
        updates=0,
        keep_fraction=1.0,
        cache_mode="off",
        reuse_probe=reuse_probe,
        resume_path=None,
        extra_trainer_modes=("router_replay",),
    )
    recipe = SkyRLRecipe(
        entrypoint=RLEntrypoint.TASKCOMPENDIUM,
        context_budget=ContextBudget(
            request_window_tokens=131072,
            max_new_tokens_per_turn=24576,
            max_turns=128,
            generated_budget_fraction=0.75,
            overlong_cache_fraction=0.16666666666666666,
            max_new_tokens_per_trajectory=98304,
        ),
        data=sections.Data(kind="parquet", shuffle=False),
        environment=sections.Environment(
            task_sessions={
                "local": {},
                "daytona": {
                    "api_key_env": "DAYTONA_RL_API_KEY",
                    "ttl_minutes": 60,
                    "eval_api_key_env": "DAYTONA_EVAL_API_KEY",
                },
                "task_spec": {
                    "harness_by_dataset": {"long-loop-smartie-swesmith": "harbor_trial"},
                    "session": {
                        "repeat_stall_batches": 3,
                        "max_turns": 128,
                        "attempt_timeout": 2280,
                        "total_turn_timeout": 1800,
                        "model_turn_timeout": 1800,
                        "cleanup_timeout": 120,
                    },
                },
                "remote_judge": {
                    "base_url": "https://api.together.xyz/v1",
                    "api_key_env": "TOGETHER_API_KEY",
                },
            }
        ),
        trainer=sections.Trainer(
            strategy="megatron",
            use_sample_packing=True,
            flash_attn=True,
            epochs=1,
            max_steps=1,
            eval_interval=-1,
            eval_before_train=False,
            resume_mode="none",
            logger="console",
            batch_builder="driver",
            algorithm=sections.Algorithm(
                advantage_estimator="rloo_n",
                group_advantage_min_size=2,
                use_kl_loss=False,
                use_kl_in_reward=False,
                use_entropy_loss=False,
                advantage_batch_normalize=False,
                policy_loss_type="regular",
                loss_reduction="token_mean",
                rloo_n_filter_zero_reward_groups=True,
                eps_clip_low=0.2,
                eps_clip_high=0.2,
                off_policy_correction="tis",
                group_admission=sections.GroupAdmission(stall_timeout=18000),
            ),
            policy=sections.Policy(
                megatron_config=sections.PolicyMegatronConfig(
                    **geometry,
                    moe_router_replay=True,
                    fp32_lm_head=learner_fp32,
                    output_projection_chunk_size=None,
                    logprob_chunk_size=LOGPROB_CHUNK_SIZE,
                    transformer_config_kwargs={
                        "cp_comm_type": "a2a",
                        "moe_router_fusion": False,
                        "grug_checkpoint_cpu_offload": True,
                    },
                ),
            ),
            ref=sections.Ref(megatron_config=sections.RefMegatronConfig(**geometry)),
        ),
        generator=sections.Generator(
            backend="vllm",
            run_engines_locally=True,
            enable_http_endpoint=False,
            model_dtype="bfloat16",
            vllm_attention_backend="FLASH_ATTN",
            gpu_memory_utilization=0.775,
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            weight_sync_backend="nccl",
            weight_sync_transport="expert_block",
            weight_sync_pause=sections.WeightSyncPause(mode="keep", clear_cache=True),
            expert_block_sync=sections.ExpertBlockSync(timeout_seconds=600, verify=False),
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            chat_template_kwargs={"enable_thinking": True},
            engine_init_kwargs={
                "moe_backend": "triton",
                "enable_auto_tool_choice": True,
                "tool_call_parser": "hermes",
                "model_loader_extra_config": {
                    "distributed": False,
                    "concurrency": 4,
                    "memory_limit": 8589934592,
                },
                "compilation_config": {
                    "mode": 3,
                    "cudagraph_mode": "PIECEWISE",
                    "splitting_ops": [
                        "vllm::unified_attention_with_output",
                        "vllm::unified_kv_cache_update",
                        "vllm::grug_moe_short_conv",
                    ],
                },
                "enable_return_routed_experts": True,
            },
            error_handling=sections.ErrorHandling(
                enable_error_classification=True,
                default_error_treatment="mask",
                preserve_logprobs_on_timeout=True,
            ),
            trajectory_reward_shaping=sections.TrajectoryRewardShaping(
                enabled=True,
                overlong=sections.Overlong(penalty_scale=0.0),
                reasoning_span=sections.ReasoningSpan(penalty=0.1, target="marker"),
            ),
        ),
        trajectory_runner=sections.TrajectoryRunner(
            max_concurrent_tasks=1024,
            rollout_workers=sections.RolloutWorkers(
                num_workers=16,
                executor_threads=256,
                progress_timeout_seconds=43200,
                cpus_per_worker=2,
                start_interval_seconds=0,
            ),
        ),
        terminal_bench={
            "harbor": {
                "environment_type": "daytona",
                "daytona_image_build": "snapshot",
                "eval_daytona_image_build": "declarative",
                "daytona_api_key_env": "DAYTONA_RL_API_KEY",
                "eval_daytona_api_key_env": "DAYTONA_EVAL_API_KEY",
                "override_timeout_sec": 1800,
                "trial_attempt_timeout_sec": 2280,
                "n_concurrent_trials": 384,
                "max_retries": 1,
                "enable_reward_shaping": False,
                "eval_timeout_override_sec": 1800,
                "verifier_override_timeout_sec": 900,
                "override_memory_mb": 4096,
            },
            "installed_agent": {
                "agent": {
                    "name": "pi",
                    "override_setup_timeout_sec": 360,
                    "kwargs": {
                        "version": "0.87.0",
                        "mcp_adapter_version": "7.0.0",
                        "thinking": "high",
                        "thinking_format": "chat-template",
                        "http_idle_timeout": 1800,
                        "model_info": {
                            "max_input_tokens": 131072,
                            "max_output_tokens": 24576,
                        },
                        "compaction_reserve_tokens": 24576,
                    },
                },
                "setup_timeout": 360,
                "run_timeout": 1800,
                "cleanup_timeout": 120,
                "service_startup_timeout": 60,
                "service_shutdown_timeout": 60,
                "trial_reward_key": "reward",
            },
        },
        extra_env={
            "DAYTONA_TARGET": "us",
            "OT_AGENT_RAY_OBJECT_STORE_CAP_GIB": "32",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "VERIFYIT_JUDGE_MODEL": "openai/gpt-oss-120b",
            "NCCL_NET": "IB",
            "NCCL_IB_DISABLE": "0",
            "NCCL_IB_HCA": "ibp",
        },
    )
    head_patch = RecipePatch(
        generator=sections.Generator(engine_init_kwargs={"hf_overrides": {"head_dtype": "float32"}})
    )
    recipe = recipe.merge(probe_patch(settings))
    return recipe.merge(head_patch) if serving_fp32 else recipe


@click.command(help=__doc__)
@click.option("--arm", type=click.Choice(tuple(HEAD_PRECISION)), required=True)
@click.option("--model-uri", required=True, help="Regional Mochi HF export bound to the run's frozen checkpoint.")
@click.option("--data-uri", required=True, help="Regional artifact containing the pinned validation holdout parquet.")
@click.option("--data-file", default="validation.parquet", show_default=True)
@click.option("--input-version", required=True)
@click.option("--reuse-probe", help="Completed BF16 collector archive, required for every other arm.")
@rl_build_options
def main(
    arm: str,
    model_uri: str,
    data_uri: str,
    data_file: str,
    input_version: str,
    reuse_probe: str | None,
) -> ArtifactStep[SkyRLRun]:
    plan = SkyRLRolePlan(
        colocate_all=False,
        policy_num_nodes=POLICY_NUM_NODES,
        policy_num_gpus_per_node=GPUS_PER_NODE,
        num_inference_engines=1,
        inference_engine_tensor_parallel_size=1,
        inference_engine_pipeline_parallel_size=1,
        inference_engine_data_parallel_size=INFERENCE_DP,
        inference_engine_expert_parallel_size=INFERENCE_DP,
        train_batch_size=32,
        policy_mini_batch_size=32,
        micro_train_batch_size_per_gpu=1,
        n_samples_per_prompt=SAMPLES_PER_PROMPT,
    )
    model = ArtifactStep.adopt(
        user_owned_name("models/mochi-head-probe"), input_version, model_uri, kind=LevanterCheckpoint
    )
    data: ArtifactStep[Artifact] = ArtifactStep.adopt(
        user_owned_name("documents/mochi-head-probe"), input_version, data_uri
    )
    dataset = ArtifactDataSource(data, relative_path=data_file)
    document = mochi_recipe(arm, reuse_probe).to_skyrl()
    # Marin derives the entrypoint from the plan; the recipe's declared value
    # moves onto the role plan instead of staying in the recipe document.
    declared_entrypoint = RLEntrypoint(document.pop("entrypoint"))
    name = user_owned_name(f"checkpoints/mochi-head-probe/{arm}")
    return skyrl_step(
        SkyRLSpec(
            name=name,
            version=resolve_version(name, None),
            config_yaml=yaml.safe_dump(document, sort_keys=False),
            model=ArtifactHfModel(model, TOKENIZER, TOKENIZER_REVISION, relative_path=""),
            train_data=(dataset,),
            validation_data=(dataset,),
            topology=SkyRLTopology(
                num_nodes=plan.num_nodes,
                gpus_per_node=GPUS_PER_NODE,
                gpu_variant="GB200",
                role_plan=replace(plan, entrypoint=declared_entrypoint.value),
            ),
            retention=SkyRLRetentionPolicy(resume_checkpoint_count=1, temporary_storage_ttl_days=30),
            seed=SEED,
        ),
        IrisSkyRLExecution(
            cluster=CLUSTER,
            cluster_config=f"lib/iris/config/{CLUSTER}.yaml",
            cpu=120,
            memory="704GiB",
            disk="2TB",
            priority="batch",
            max_retries=0,
            max_retries_preemption=0,
            target_cluster=CLUSTER,
            parent_cluster_config=IRIS_HUB_CLUSTER_CONFIG,
            coordinator_timeout_hours=96,
            job_timeout_seconds=48 * 60 * 60,
            scheduling_timeout_seconds=24 * 60 * 60,
            container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
            role_topology=RoleTopologyMode.NVLINK_DOMAIN_SLICED,
            required_env_vars=(
                "DAYTONA_RL_API_KEY",
                "DAYTONA_EVAL_API_KEY",
                "DAYTONA_TARGET",
                "TOGETHER_API_KEY",
                "MARIN_PREFIX",
            ),
            wandb_entity=None,
        ),
        export_hf=False,
    )


if __name__ == "__main__":
    main()
