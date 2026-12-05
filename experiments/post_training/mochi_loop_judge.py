# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched two-arm Mochi RL binding for the LLM loop-judge penalty (#105).

Both arms share one protocol: the .715/.131 optimizer settings, the .744
static degeneration family, the #10625/#10626 marker-token penalty, and the
pinned five-release #105 selection. The arms differ in exactly one lever — the
loop judge — so the comparison attributes the incremental judge effect. See
marin-logbooks issue #105 for the design record.
"""

from fractions import Fraction

from marin.execution.lazy import ArtifactStep
from marin.rl.skyrl import ArtifactHfModel, MegatronGeometry, SkyRLRetentionPolicy, SkyRLRolePlan
from rigging.task_errors import AGENT_TIMEOUT_ERROR
from skyrlrecipe import ContextBudget, RecipePatch, sections

from experiments.post_training import rl
from experiments.post_training.mochi_assets import (
    MOCHI_STEP_400407_EXPORT,
    MOCHI_TOKENIZER_REVISION,
    MOCHI_TOKENIZER_URI,
)
from experiments.post_training.rl_presets import (
    STOP_TOKEN_IDS,
    BatchMix,
    Layout,
    ModelPresets,
    Preset,
    Recipe,
    Training,
)

# vLLM splitting ops for piecewise CUDA graphs, shared with main's Mochi preset.
_SPLITTING_OPS = ("vllm::unified_attention_with_output", "vllm::unified_kv_cache_update", "vllm::grug_moe_short_conv")

# The loop judge's model, matching skyrl_train.rollouts.loop_judge.MODEL so the
# treatment's judge_endpoint names the model the callback pins.
_JUDGE_MODEL = "zai-org/GLM-5.3-Flash"

# The original step-2100 export lacked the tokenizer files required for vocabulary validation.
# The move to step-400407 changes the initializer relative to the .131 baseline. See logbook #105.
_INITIALIZER = ArtifactHfModel(
    ArtifactStep.adopt(
        "models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407",
        "2026.11.24",
        MOCHI_STEP_400407_EXPORT,
    ),
    tokenizer_uri=MOCHI_TOKENIZER_URI,
    tokenizer_revision=MOCHI_TOKENIZER_REVISION,
    relative_path="",
)

# The qualified .744 geometry: PP24/CP4/EP4/TP1 with 96 policy GPUs. PP16 was
# disqualified at legal maximum; both arms use the same layout. The inference
# engines keep the .715/.131 serving shape (TP1/PP1, DP16/EP16) and
# the .715 dspark draft model. Six engines (up from .131's five) place the gang
# at 48 nodes: cw-us-east-08a's sliced NVL72 coscheduling needs the node count
# to split into equal 10-16-node rack slices, and 44 (24 + 5x4) does not divide
# across 3 racks while 48 = 3 x 16 does. Rollout capacity rises ~20%; every
# training-side knob (batch, staleness, shares, judge settings) is unchanged.
_DSPARK = sections.SpeculatorModel(
    source_uri="s3://marin-us-east-08a/marin/checkpoints/dspark/mochi/ablation-interleaved-two-layer/2026.11.25-skyrl",
    source_identity="sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468",
)
_ROLE_PLAN = SkyRLRolePlan(
    colocate_all=False,
    policy_num_nodes=24,
    policy_num_gpus_per_node=4,
    num_inference_engines=6,
    inference_engine_tensor_parallel_size=1,
    inference_engine_pipeline_parallel_size=1,
    inference_engine_data_parallel_size=16,
    inference_engine_expert_parallel_size=16,
    train_batch_size=64,
    policy_mini_batch_size=64,
    micro_train_batch_size_per_gpu=1,
    n_samples_per_prompt=8,
    # The .131 baseline trained through the taskcompendium entrypoint; the
    # dspark speculator serves without draft training, which that entrypoint
    # supports.
    entrypoint="taskcompendium",
)

# The six-family selection (#105 mix v2): one family per pinned release, built by the
# task-selection step from the recipe in experiments/post_training/task_curation/
# recipes. Both arms consume the identical selection, supplied at run time via
# --tasks; the selection name is pinned once it is published.
_SELECTION_NAME = "mochi-loop-judge-105@2026.12.04.2"

# The six-family selection (#105 mix v2, user directive 2026-12-04): exact shares
# per training update. 11/11/11/11/10/10 groups at train_batch_size 64 sum to 64.
# calibforge, curriculum_easy, polaris v7, and reasoning_gym v11 take 11; math_tir
# (back with #12862's local backend) and SWE-rebench V2.1 take 10. terminal_pivot
# is out of the mix by user directive, so the remote-judge grading session left
# with it; the treatment's loop-judge endpoint stays.
SIX_FAMILY_BATCH_MIX = BatchMix(
    {
        "calibforge": Fraction(11, 64),
        "curriculum_easy": Fraction(11, 64),
        "math_tir": Fraction(10, 64),
        "polaris": Fraction(11, 64),
        "reasoning_gym": Fraction(11, 64),
        "swe_rebench": Fraction(10, 64),
    }
)

# The releases' task machines bind at trainer load, not in the pool:
# curriculum_easy and calibforge need task machines for their image/package
# environments and get the default image_verifier shape (Daytona
# 2cpu/4096MB/10240MB, network allow) the published envelopes sized.
# SWE-rebench V2.1 runs in the Daytona RL org on 8 shared digest-pinned
# per-language snapshot bases, sized from its sealed release's execution
# requirements (4cpu/8192MB/10240MB, agent 3000s, verifier 2400s).
# math_tir returns on the local backend: its digest-pinned private image is
# warmed by the launch-time image preflight (#12862), and the bare local
# session entry also provides the factory for non-judge grader environments
# without a Docker image (package_verifier, default backend local).
# terminal_pivot left the mix by user directive (2026-12-04), so the
# remote_judge grading session is gone with it; the treatment's loop-judge
# endpoint stays.
_TASK_SESSIONS = RecipePatch(
    environment=sections.Environment(
        task_sessions={
            # ttl must cover the attempt timeout (110min for the SWE-rebench
            # maxima) plus machine startup; 150min leaves collection margin.
            "daytona": {
                "api_key_env": "DAYTONA_RL_API_KEY",
                "ttl_minutes": 150,
                "capacity": {
                    "org_disk_gib": 18626,
                    "sandbox_disk_gib": 10,
                    "concurrent_arms": 3,
                    "reserve_fraction": 0.1,
                },
            },
            # math_tir's rows pin a private ghcr.io image; the local backend's
            # skopeo pull needs the read-only GHCR credential as an authfile.
            # image_preflight warms that image into each rollout node's on-disk
            # cache before any task start, so the first math_tir task does not
            # pay the 5.8 GiB pull inside its 600s start budget (failure #8).
            "local": {
                "package_machine_share": 0.5,
                "registry_pull_token_env": "GH_GHCR_PULL",
                "image_preflight": {"max_pull_attempts": 3, "stall_seconds": 300},
            },
            "retry": {"max_retries": 1, "wait_multiplier": 2},
            # .131 ran 256 verifier threads and 64 concurrent genrm comparisons.
            "max_verifier_workers": 256,
            "nemotron_ultra": {"genrm": {"max_concurrent_comparisons": 64}},
            "task_spec": {
                # .131's session limits for canonical TaskSpec rows: the multi-turn
                # budget of the context window (128 turns) and the timeouts that
                # bound one attempt. Main's default session caps max_turns at 1,
                # which would clamp every agentic task in the selection. The turn
                # and attempt timeouts cover SWE-rebench V2.1's declared maxima
                # (agent 3000s + verifier 2400s + startup margin); the other
                # families' tasks finish far below these caps, and AgentTimeoutError
                # is masked in both arms either way.
                "session": {
                    "max_turns": 128,
                    "model_turn_timeout": 1800,
                    "total_turn_timeout": 3600,
                    "attempt_timeout": 6600,
                    # Each task's grader carries its own execution limit
                    # (calibforge v3 sets ScriptGrader.timeout from task.toml,
                    # up to 900s; SWE-rebench declares 2400s; verifyit graders
                    # default to 600s). A session-level verifier timeout would
                    # take the min() with those and cut off the slower graders,
                    # so the attempt deadline alone bounds verification.
                    "verifier_timeout": None,
                    "cleanup_timeout": 120,
                },
                "task_machine_by_dataset": {
                    "open-thoughts/TaskTrove": {
                        "backend": "daytona",
                        "cpus": 2,
                        "memory_mb": 4096,
                        "storage_mb": 10240,
                        "gpus": 0,
                        "network": "allow",
                        "user": None,
                        "startup_timeout": 600,
                        "cleanup_timeout": 60,
                    },
                    "smartie-calibforge-rebuilt": {
                        "backend": "daytona",
                        "cpus": 2,
                        "memory_mb": 4096,
                        "storage_mb": 10240,
                        "gpus": 0,
                        "network": "allow",
                        "user": None,
                        "startup_timeout": 600,
                        "cleanup_timeout": 60,
                    },
                    # SWE-rebench V2.1's rows carry no required_backend; the
                    # dataset binding routes them to Daytona. The shape matches
                    # the sealed release's execution requirements; the agent
                    # timeout needs the machine's startup + a 3000s agent
                    # budget, and the run leases at most a quarter of the RL
                    # org's shared machine budget at once. The user is the
                    # integrity contract's agent uid: the agent cannot reach the
                    # protected grading root, while the verifier's root view
                    # (the runtime strips the user override for grading) keeps
                    # the controller's own grader-uid drop authoritative.
                    # startup_timeout bounds every setup command the published
                    # task.toml declares at 3600s (its bootstrap controller runs
                    # inside that budget), so the machine must allow it.
                    "ibragim-bad/SWE-rebench-V2.1": {
                        "backend": "daytona",
                        "cpus": 4,
                        "memory_mb": 8192,
                        "storage_mb": 10240,
                        "gpus": 0,
                        "network": "allow",
                        "user": "10001",
                        "startup_timeout": 3600,
                        "cleanup_timeout": 120,
                    },
                },
            },
        }
    )
)

_JUDGE_LAYOUT = Layout(
    name="mochi-loop-judge",
    workload=Training(_ROLE_PLAN),
    megatron=MegatronGeometry(1, 24, 4, 4, 1),
    cluster="cw-us-east-08a",
    # The .131 baseline requested 704GiB per coordinator pod.
    host_memory="704GiB",
    gpu_variant="GB200",
    host_cpu=120,
    host_disk="2TB",
    # The BRIEF pins the submit priority: interactive, not .131's production,
    # so the 48-node GB200 allocation is returned promptly after each run.
    priority="interactive",
    coordinator_timeout_hours=96,
    job_timeout_seconds=48 * 3600,
    # .131 bound roles to one NVL72 domain because its PP12/48-GPU model fits a
    # single 64-GPU domain; the qualified PP24/96-GPU model spans two domains and
    # must schedule freely.
)

# The shared protocol: .715/.131 optimizer (MuonH 1e-5 / Adam 2.307692307692308e-6,
# the canonical 13:3 ratio; grad-norm clip 0.5; constant schedule) and algorithm
# (rloo_n, minimum-baseline-eligible groups of 8 with floor 2, no KL loss,
# TIS off-policy correction) with the .744 static family (loop period
# 512/tail 4096/occurrences 4, penalty 1; ngram 8/0.5/64; near-dup 0.8/8/3;
# non-termination 1; outcome-gated joint cap max(1,1)=1) plus the
# #10625/#10626 marker-token penalty (0.1, marker) and .744's explicit
# all-fail RLOO positive-advantage clamp, all identically in both arms.
# The trajectory-runner shape and group admission follow .131 (16 rollout
# workers at 2 CPUs, a 12-hour progress deadline, and a 5-hour admission
# stall timeout), as do the vLLM engine settings (prefix caching, chunked
# prefill, the triton MoE backend, hermes tool parsing, and expert-block
# weight sync).
_SHARED_PROTOCOL = RecipePatch(
    data=sections.Data(kind="parquet", shuffle=True),
    trajectory_runner=sections.TrajectoryRunner(
        rollout_workers=sections.RolloutWorkers(
            num_workers=16,
            cpus_per_worker=2,
            executor_threads=256,
            progress_timeout_seconds=43200,
        )
    ),
    context_budget=ContextBudget(
        request_window_tokens=131_072,
        max_new_tokens_per_turn=24_576,
        max_turns=128,
        response_reserve_tokens=4_096,
        generated_budget_fraction=0.75,
        overlong_cache_fraction=1 / 6,
    ),
    trainer=sections.Trainer(
        strategy="megatron",
        flash_attn=True,
        use_sample_packing=True,
        epochs=50,
        eval_batch_size=120,
        project_name="marin-mochi-rl",
        algorithm=sections.Algorithm(
            advantage_estimator="rloo_n",
            group_advantage_min_size=2,
            resolved_group_advantage=sections.ResolvedGroupAdvantage(
                kind="minimum_baseline_eligible",
                physical_group_size=8,
                minimum_group_size=2,
            ),
            group_admission=sections.GroupAdmission(stall_timeout=18000),
            use_kl_loss=False,
            eps_clip_low=0.2,
            eps_clip_high=0.2,
            rloo_n_filter_zero_reward_groups=True,
            rloo_clamp_all_fail_positive_advantage=True,
            off_policy_correction="tis",
        ),
        policy=sections.Policy(
            optimizer_config=sections.PolicyOptimizerConfig(
                optimizer="MuonH",
                lr=1e-5,
                weight_decay=0.0,
                max_grad_norm=0.5,
                adam_betas=(0.9, 0.95),
                optimizer_kwargs={
                    "adam_lr": 2.307692307692308e-6,
                    "momentum": 0.95,
                    "nesterov": True,
                    "backend_steps": 5,
                    "epsilon": 1e-8,
                    "muon_epsilon": 1e-8,
                    "offload_momentum": True,
                    "expert_normalization": "all_experts",
                },
            ),
            # .131 and main's own Mochi preset share this Megatron checkpoint shape.
            megatron_config=sections.PolicyMegatronConfig(
                optimizer_checkpoint_sharding_type="dp_reshardable",
                moe_router_replay=True,
            ),
        ),
        rollout_buffer=sections.RolloutBuffer(
            max_staleness_steps=3,
            # full_batch is required by groups_per_family (BatchMix): each update trains
            # on exactly the groups leased for it, 13/13/13/13/12 per family. The .715
            # baseline used rolling at the same staleness; this is the stated deviation
            # that exact family shares require.
            batch_policy="full_batch",
            max_in_flight=1024,
        ),
    ),
    generator=sections.Generator(
        backend="vllm",
        run_engines_locally=True,
        model_dtype="bfloat16",
        # .131's serving engine settings.
        vllm_attention_backend="FLASH_ATTN",
        weight_sync_backend="nccl",
        weight_sync_transport="expert_block",
        expert_block_sync=sections.ExpertBlockSync(timeout_seconds=600, verify=False),
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
        engine_init_kwargs={
            "moe_backend": "triton",
            "enable_auto_tools": True,
            "tool_parser": "hermes",
            # .131's model load and compile settings, shared with main's own
            # Mochi preset: streamed checkpoint load and piecewise CUDA graphs.
            "model_loader_extra_config": {"distributed": False, "concurrency": 4, "memory_limit": 8 * 1024**3},
            "compilation_config": {"mode": 3, "cudagraph_mode": "PIECEWISE", "splitting_ops": _SPLITTING_OPS},
        },
        gpu_memory_utilization=0.775,
        max_num_seqs=64,
        chat_template_kwargs={"enable_thinking": True},
        sampling_params=sections.SamplingParams(
            temperature=0.7, top_p=1.0, logprobs=0, stop_token_ids=STOP_TOKEN_IDS, skip_special_tokens=False
        ),
        eval_sampling_params=sections.EvalSamplingParams(
            temperature=0.7, top_p=1.0, logprobs=0, stop_token_ids=STOP_TOKEN_IDS, skip_special_tokens=False
        ),
        trajectory_reward_shaping=sections.TrajectoryRewardShaping(
            enabled=True,
            schema_version=3,
            loop=sections.Loop(
                max_period_tokens=512,
                tail_tokens=4096,
                minimum_occurrences=4,
                penalty=1.0,
                family=sections.Family(
                    ngram=8,
                    ngram_ratio_threshold=0.5,
                    ngram_min_tokens=64,
                    near_dup_jaccard=0.8,
                    near_dup_window=8,
                    near_dup_chain=3,
                ),
            ),
            non_termination=sections.NonTermination(penalty=1.0),
            overlong=sections.Overlong(penalty_scale=0.0),
            reasoning_span=sections.ReasoningSpan(penalty=0.1, target="marker"),
        ),
        # .131's sampled trajectory export: 10% of train and eval trajectories,
        # byte-capped at 64 MiB/step and 512 MiB/run. This is the measurement
        # substrate for the post-run loop/judge flag-rate analysis.
        trajectory_retention=sections.TrajectoryRetention(
            enabled=True,
            phases=("train", "eval"),
            sample_count_per_step=0,
            sample_fraction=0.1,
            always_retain_failures=False,
            always_retain_non_terminating=False,
            always_retain_loops=False,
            max_bytes_per_step=64 * 1024**2,
            max_bytes_per_run=512 * 1024**2,
            required=True,
        ),
    ),
    # .131's launch environment: InfiniBand transport for cross-node NCCL and
    # the expandable-segments allocator. DAYTONA_TARGET is a compile-time
    # constant on main and VERIFYIT_JUDGE_MODEL comes from each task's judge
    # config at runtime, so neither belongs here.
    extra_env={
        "NCCL_NET": "IB",
        "NCCL_IB_DISABLE": "0",
        "NCCL_IB_HCA": "ibp",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OT_AGENT_RAY_OBJECT_STORE_CAP_GIB": "32",
    },
)

# LoopJudge is mounted on the Generator section: enabled with penalty 1.0,
# reward floor -2.0, per-worker concurrency 4, and a trace root (required when
# enabled). The control arm differs ONLY here — enabled=False.
_JUDGE_PATCH = RecipePatch(
    generator=sections.Generator(
        loop_judge=sections.LoopJudge(
            enabled=True,
            penalty=1.0,
            reward_floor=-2.0,
            max_concurrent=4,
            # Source-recipe launches write judge traces under attempts_root/loop-judge-traces.
            trace_root="",
            # The task worker runs outside the grading child, so the loop judge needs an
            # explicit connection: the Together endpoint with the model this module pins
            # (the remote_judge grading session left the mix with terminal_pivot).
            judge_endpoint=sections.JudgeEndpoint(
                base_url="https://api.together.xyz/v1",
                api_key_env="TOGETHER_API_KEY",
                model=_JUDGE_MODEL,
            ),
        ),
    ),
)

# Wall-clock timeouts that fail grading are MASKED in both arms. The .715 audit
# (marin-logbooks #105) measured 21% of reasoning_gym and 27% of POLARIS
# episodes ending on total_turn_timeout with 20-60k unclosed-think tokens
# acting as negatives in mixed groups. A passing timeout keeps its reward. This
# is a deliberate deviation from those audited runs, which had no timeout
# masking. Consequence: masked rows carry zero loss mask and leave the
# baseline, and the judge skips groups with excluded rows or empty loss masks,
# so the judge arm judges only non-timeout failures; the two arms still mask
# identically, so their comparison stays matched. Judging unmasked timeouts is
# a candidate follow-up experiment.
_TIMEOUT_MASK = RecipePatch(
    generator=sections.Generator(
        error_handling=sections.ErrorHandling(mask_exceptions=(AGENT_TIMEOUT_ERROR,)),
    ),
)

_CONTROL_RECIPE = Recipe(
    layout=_JUDGE_LAYOUT,
    fixed_reply_tokens=None,
    config=_SHARED_PROTOCOL.merge(_TIMEOUT_MASK).merge(_TASK_SESSIONS),
)
_JUDGE_RECIPE = Recipe(
    layout=_JUDGE_LAYOUT,
    fixed_reply_tokens=None,
    config=_SHARED_PROTOCOL.merge(_TIMEOUT_MASK).merge(_JUDGE_PATCH).merge(_TASK_SESSIONS),
)


def _arm(name: str, recipe: Recipe) -> Preset:
    return Preset(
        name=name,
        recipe=recipe,
        updates=50,
        measured=range(1, 51),
        tasks_input="required",
        accepts_settings=True,
        accepts_init=True,
        checkpoints="none",
        tasks=_SELECTION_NAME,
        model=_INITIALIZER,
        speculative_decoding_model=_DSPARK,
        evaluations=(),
        # No family in the mix-v2 selection grades training rows with a judge
        # (terminal_pivot, the only judge-graded family, left by user directive),
        # so the remote-judge admission gate stays closed.
        admits_judged_training=False,
        batch_mix=SIX_FAMILY_BATCH_MIX,
        seed=20261020,
        sample_namespace="datasets/mochi-rl",
        wandb_entity="marin-community",
        # .131 wrote run output under a durable user prefix with separate TTL
        # scratch. A durable root also keeps exports past the 96h coordinator
        # window, which the 3-day temporary root did not; checkpoints, attempts
        # and retained trajectories stay under the 14-day scratch root.
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=2, temporary_storage_ttl_days=14),
        temporary_output=False,
        # Micro210 scores the export, so the launch runs with --export latest
        # (and --checkpoints latest --checkpoint-every N); "best" selection needs an
        # in-run evaluation panel these arms do not carry.
        export="none",
    )


MOCHI_LOOP_JUDGE_CONTROL = _arm("mochi-loop-judge-control", _CONTROL_RECIPE)
MOCHI_LOOP_JUDGE_TREATMENT = _arm("mochi-loop-judge-treatment", _JUDGE_RECIPE)


MOCHI_LOOP_JUDGE = ModelPresets(
    model="mochi",
    presets=(MOCHI_LOOP_JUDGE_CONTROL, MOCHI_LOOP_JUDGE_TREATMENT),
    namespace="mochi-rl",
)


def main() -> int:
    return rl.main(MOCHI_LOOP_JUDGE)


if __name__ == "__main__":
    raise SystemExit(main())
