# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score frozen Mochi trajectories under a paired LM-head precision ablation.

The trainers run at Mochi's production long-loop geometry (PP24/CP4/TP1/EP4,
24 GB200 nodes) with one DP16/EP16 vLLM engine group, the mochi131
taskcompendium environment, and the mixed agentic/nonagentic holdout that
production validates against. The five arms vary only the LM head's dtype:
BF16 baseline, a BF16 repeat for the noise floor, FP32 serving only, FP32
learner only, and FP32 in both, all scoring the same collected responses
under router replay so the serve-vs-trainer log-prob gap is directly
comparable across arms.
"""

from dataclasses import asdict

import click
from iris.rpc import job_pb2
from marin.evaluation.eval_env import DAYTONA_EVAL_API_KEY_ENV, DAYTONA_TARGET_ENV
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep
from marin.experiment.namespacing import user_owned_name
from marin.rl.cli import DAYTONA_RL_API_KEY_ENV, rl_build_options
from marin.rl.skyrl import (
    IRIS_HUB_CLUSTER_CONFIG,
    ArtifactDataSource,
    IrisSkyRLExecution,
    MegatronGeometry,
    SkyRLRolePlan,
    SkyRLRun,
)
from marin.training.training import LevanterCheckpoint
from skyrlrecipe import ContextBudget, RLEntrypoint, SkyRLRecipe, sections
from skyrlrecipe.locality import RoleTopologyMode

from experiments.post_training.mismatch_probe.launch import (
    HEAD_PRECISION,
    MARIN_PREFIX_ENV,
    head_probe_recipe,
    head_probe_step,
    require_head_reuse,
    scoring_probe_settings,
)

GPUS_PER_NODE = 4
POLICY_NUM_NODES = 24
INFERENCE_DP = 16
SAMPLES_PER_PROMPT = 3
PROMPT_COUNT = 200
SEED = 17
CLUSTER = "cw-us-east-08a"
# The last pipeline stage reduces the full-vocabulary logits to chosen-token
# log-probs; holdout responses run to the 98304-token trajectory cap, so the
# reduction is chunked to bound that stage's peak memory.
LOGPROB_CHUNK_SIZE = 1024
TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
# Context budget the Pi agent and every turn share: request window, per-turn
# generation cap, and the reserve kept free for in-context compaction.
REQUEST_WINDOW_TOKENS = 131072
MAX_NEW_TOKENS_PER_TURN = 24576
MAX_TURNS = 128
TOGETHER_API_KEY_ENV = "TOGETHER_API_KEY"
# Session timeouts shared by the task session, harbor trial, and Pi agent:
# one turn's budget, and the ceiling on a whole attempt including retries.
TURN_TIMEOUT_SECONDS = 1800
ATTEMPT_TIMEOUT_SECONDS = 2280
# Container setup and cleanup budgets shared by trial and agent settings.
SETUP_TIMEOUT_SECONDS = 360
CLEANUP_TIMEOUT_SECONDS = 120


def mochi_recipe(arm: str, reuse_probe: str | None) -> SkyRLRecipe:
    require_head_reuse(arm, reuse_probe)
    learner_fp32 = HEAD_PRECISION[arm].learner_fp32
    geometry = asdict(
        MegatronGeometry(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=24,
            context_parallel_size=4,
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=1,
        )
    )
    settings = scoring_probe_settings(PROMPT_COUNT, SAMPLES_PER_PROMPT, reuse_probe, SEED)
    recipe = SkyRLRecipe(
        # The mismatch probe's validation requires the synchronous trainer
        # entrypoint (main_base); TASKCOMPENDIUM is the same BasePPOExp run.
        entrypoint=RLEntrypoint.STANDARD,
        context_budget=ContextBudget(
            request_window_tokens=REQUEST_WINDOW_TOKENS,
            max_new_tokens_per_turn=MAX_NEW_TOKENS_PER_TURN,
            max_turns=MAX_TURNS,
            generated_budget_fraction=0.75,
            overlong_cache_fraction=0.16666666666666666,
            max_new_tokens_per_trajectory=98304,
        ),
        data=sections.Data(kind="parquet", shuffle=False),
        environment=sections.Environment(
            task_sessions={
                "local": {},
                "daytona": {
                    "api_key_env": DAYTONA_RL_API_KEY_ENV,
                    "ttl_minutes": 60,
                    "eval_api_key_env": DAYTONA_EVAL_API_KEY_ENV,
                },
                "task_spec": {
                    "harness_by_dataset": {"long-loop-smartie-swesmith": "harbor_trial"},
                    "session": {
                        "repeat_stall_batches": 3,
                        "max_turns": MAX_TURNS,
                        "attempt_timeout": ATTEMPT_TIMEOUT_SECONDS,
                        "total_turn_timeout": TURN_TIMEOUT_SECONDS,
                        "model_turn_timeout": TURN_TIMEOUT_SECONDS,
                        "cleanup_timeout": CLEANUP_TIMEOUT_SECONDS,
                    },
                },
                "remote_judge": {
                    "base_url": "https://api.together.xyz/v1",
                    "api_key_env": TOGETHER_API_KEY_ENV,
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
                "daytona_api_key_env": DAYTONA_RL_API_KEY_ENV,
                "eval_daytona_api_key_env": DAYTONA_EVAL_API_KEY_ENV,
                "override_timeout_sec": TURN_TIMEOUT_SECONDS,
                "trial_attempt_timeout_sec": ATTEMPT_TIMEOUT_SECONDS,
                "n_concurrent_trials": 384,
                "max_retries": 1,
                "enable_reward_shaping": False,
                "eval_timeout_override_sec": TURN_TIMEOUT_SECONDS,
                "verifier_override_timeout_sec": 900,
                "override_memory_mb": 4096,
            },
            "installed_agent": {
                "agent": {
                    "name": "pi",
                    "override_setup_timeout_sec": SETUP_TIMEOUT_SECONDS,
                    "kwargs": {
                        "version": "0.87.0",
                        "mcp_adapter_version": "7.0.0",
                        "thinking": "high",
                        "thinking_format": "chat-template",
                        "http_idle_timeout": TURN_TIMEOUT_SECONDS,
                        "model_info": {
                            "max_input_tokens": REQUEST_WINDOW_TOKENS,
                            "max_output_tokens": MAX_NEW_TOKENS_PER_TURN,
                        },
                        "compaction_reserve_tokens": MAX_NEW_TOKENS_PER_TURN,
                    },
                },
                "setup_timeout": SETUP_TIMEOUT_SECONDS,
                "run_timeout": TURN_TIMEOUT_SECONDS,
                "cleanup_timeout": CLEANUP_TIMEOUT_SECONDS,
                "service_startup_timeout": 60,
                "service_shutdown_timeout": 60,
                "trial_reward_key": "reward",
            },
        },
        extra_env={
            DAYTONA_TARGET_ENV: "us",
            "OT_AGENT_RAY_OBJECT_STORE_CAP_GIB": "32",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "VERIFYIT_JUDGE_MODEL": "openai/gpt-oss-120b",
            "NCCL_NET": "IB",
            "NCCL_IB_DISABLE": "0",
            "NCCL_IB_HCA": "ibp",
        },
    )
    return head_probe_recipe(recipe, settings, arm)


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
    return head_probe_step(
        mochi_recipe(arm, reuse_probe),
        plan,
        IrisSkyRLExecution(
            cluster=CLUSTER,
            cluster_config=f"lib/iris/config/{CLUSTER}.yaml",
            cpu=120,
            memory="704GiB",
            disk="2TB",
            priority="batch",
            max_retries=0,
            # Batch arms large enough to be Kueue-evicted must survive preemption
            # or the whole arm dies with them (#11162).
            max_retries_preemption=3,
            target_cluster=CLUSTER,
            parent_cluster_config=IRIS_HUB_CLUSTER_CONFIG,
            coordinator_timeout_hours=96,
            job_timeout_seconds=48 * 60 * 60,
            scheduling_timeout_seconds=24 * 60 * 60,
            container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
            role_topology=RoleTopologyMode.NVLINK_DOMAIN_SLICED,
            required_env_vars=(
                DAYTONA_RL_API_KEY_ENV,
                DAYTONA_EVAL_API_KEY_ENV,
                DAYTONA_TARGET_ENV,
                TOGETHER_API_KEY_ENV,
                MARIN_PREFIX_ENV,
            ),
            wandb_entity=None,
        ),
        artifact_name=f"checkpoints/mochi-head-probe/{arm}",
        gpu_variant="GB200",
        model=model,
        tokenizer=TOKENIZER,
        tokenizer_revision=TOKENIZER_REVISION,
        dataset=dataset,
        seed=SEED,
    )


if __name__ == "__main__":
    main()
