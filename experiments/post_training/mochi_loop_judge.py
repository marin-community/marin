# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched two-arm Mochi RL binding for the LLM loop-judge penalty (#105).

Both arms share one protocol: the MuonH/Adam optimizer settings, the static
degeneration family, the marker-token penalty, and the pinned
v2-mix-026 pool. The arms differ in exactly one lever — the loop judge
— so the comparison attributes the incremental judge effect. See
marin-logbooks issue #105 for the design record.
"""

from marin.execution.lazy import ArtifactStep
from marin.rl.skyrl import ArtifactHfModel, MegatronGeometry, SkyRLRetentionPolicy, SkyRLRolePlan
from rigging.task_errors import AGENT_TIMEOUT_ERROR
from skyrlrecipe import ContextBudget, RecipePatch, sections

from experiments.post_training import rl
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI
from experiments.post_training.rl_presets import (
    STOP_TOKEN_IDS,
    Layout,
    ModelPresets,
    Preset,
    Recipe,
    Training,
)

# The design's initializer: the exp3-v5 SFT export step-2100.
_INITIALIZER = ArtifactHfModel(
    ArtifactStep.adopt(
        "models/mochi-long-loop/long-loop-mochi-sft-exp3-v5-bankadam-128/sft/2026.11.24.128/exports/step-2100",
        "2026.11.24",
        "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/long-loop-mochi-sft-exp3-v5-bankadam-128/sft/2026.11.24.128/exports/step-2100",
    ),
    tokenizer_uri=MOCHI_TOKENIZER_URI,
    tokenizer_revision=MOCHI_TOKENIZER_REVISION,
    relative_path="",
)

# Both arms share one layout: PP24/CP4/EP4/TP1 with 96 policy GPUs (PP16 was
# disqualified at legal maximum). The inference engines keep the serving shape
# (5 engines, TP1/PP1, DP16/EP16) and the dspark draft model.
_DSPARK = sections.SpeculatorModel(
    source_uri="s3://marin-us-east-08a/marin/checkpoints/dspark/mochi/ablation-interleaved-two-layer/2026.11.25-skyrl",
    source_identity="sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468",
)
_ROLE_PLAN = SkyRLRolePlan(
    colocate_all=False,
    policy_num_nodes=24,
    policy_num_gpus_per_node=4,
    num_inference_engines=5,
    inference_engine_tensor_parallel_size=1,
    inference_engine_pipeline_parallel_size=1,
    inference_engine_data_parallel_size=16,
    inference_engine_expert_parallel_size=16,
    train_batch_size=64,
    policy_mini_batch_size=64,
    micro_train_batch_size_per_gpu=1,
    n_samples_per_prompt=8,
    entrypoint="standard",
)

_POOL_NAME = "v2-mix-026@2026.11.27.709"
# The pinned v2-mix-026 pool (published artifact
# `rl-data-campaign/v2-mix-026/pools@2026.11.27.709`, fingerprint 25563c6a).
# Both arms consume the identical pool; the pool is supplied at run time via
# --tasks so the binding never rebuilds it.

_JUDGE_LAYOUT = Layout(
    name="mochi-loop-judge",
    workload=Training(_ROLE_PLAN),
    megatron=MegatronGeometry(1, 24, 4, 4, 1),
    cluster="cw-us-east-08a",
    host_memory="900GB",
    gpu_variant="GB200",
    host_cpu=120,
    host_disk="2TB",
    priority="production",
    coordinator_timeout_hours=96,
    job_timeout_seconds=48 * 3600,
)

# The shared protocol: MuonH 1e-5 / Adam 2.307692307692308e-6 (the canonical
# 13:3 ratio; grad-norm clip 0.5; constant schedule) and algorithm (rloo_n,
# minimum-baseline-eligible groups of 8 with floor 2, no KL loss, TIS off-policy
# correction) with the static degeneration family, the marker-token penalty, and
# the all-fail RLOO positive-advantage clamp, all identically in both arms —
# the settings below are the single source of truth for each value.
_SHARED_PROTOCOL = RecipePatch(
    context_budget=ContextBudget(
        request_window_tokens=131_072,
        max_new_tokens_per_turn=24_576,
        max_turns=128,
        generated_budget_fraction=0.75,
        overlong_cache_fraction=1 / 6,
    ),
    trainer=sections.Trainer(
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
        ),
        rollout_buffer=sections.RolloutBuffer(
            max_staleness_steps=3,
            batch_policy="rolling",
            max_in_flight=1024,
        ),
    ),
    generator=sections.Generator(
        model_dtype="bfloat16",
        gpu_memory_utilization=0.775,
        max_num_seqs=64,
        chat_template_kwargs={"enable_thinking": True},
        sampling_params=sections.SamplingParams(
            temperature=0.7, top_p=1.0, logprobs=0, stop_token_ids=STOP_TOKEN_IDS, skip_special_tokens=False
        ),
        trajectory_reward_shaping=sections.TrajectoryRewardShaping(
            enabled=True,
            schema_version=3,
            loop=sections.Loop(
                # The token-credit triple matches the periodic_* family defaults so the
                # credit-span detection window (which also feeds loop-incidence metrics)
                # never reports a credit span the family window would miss.
                max_period_tokens=512,
                tail_tokens=4096,
                minimum_occurrences=4,
                penalty=1.0,
                family=sections.Family(
                    periodic_max_period_tokens=512,
                    periodic_tail_tokens=4096,
                    periodic_minimum_occurrences=4,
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
    ),
)

# LoopJudge is mounted on the Generator section; the launch derives the
# durable trace root as <ctx.output_path>/trace_jobs/loop_judge_traces.
# The control arm differs ONLY here — enabled=False. judge_masked_timeouts
# stays explicit and off: the arms keep masked timeouts unjudged, as the
# matched comparison in the design record requires.
_JUDGE_PATCH = RecipePatch(
    generator=sections.Generator(
        loop_judge=sections.LoopJudge(
            enabled=True,
            penalty=1.0,
            reward_floor=-2.0,
            max_concurrent=4,
            judge_masked_timeouts=False,
        ),
    ),
)

# Wall-clock timeouts that fail grading are MASKED in both arms. The
# pre-classification audit (marin-logbooks #105) measured 21% of reasoning_gym
# and 27% of POLARIS episodes ending on total_turn_timeout with 20-60k
# unclosed-think tokens acting as negatives in mixed groups. A passing timeout
# keeps its reward. This is a deliberate deviation from the audited runs,
# which had no timeout masking. Consequence: masked rows carry zero loss mask
# and leave the baseline, and the judge skips groups with excluded rows or
# empty loss masks, so the judge arm judges only non-timeout failures; the two
# arms still mask identically, so their comparison stays matched. Judging
# masked timeouts is a separate lever (`loop_judge.judge_masked_timeouts`)
# that both arms leave off here.
_TIMEOUT_MASK = RecipePatch(
    generator=sections.Generator(
        error_handling=sections.ErrorHandling(mask_exceptions=(AGENT_TIMEOUT_ERROR,)),
    ),
)

_CONTROL_RECIPE = Recipe(layout=_JUDGE_LAYOUT, fixed_reply_tokens=None, config=_SHARED_PROTOCOL.merge(_TIMEOUT_MASK))
_JUDGE_RECIPE = Recipe(
    layout=_JUDGE_LAYOUT, fixed_reply_tokens=None, config=_SHARED_PROTOCOL.merge(_TIMEOUT_MASK).merge(_JUDGE_PATCH)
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
        tasks=_POOL_NAME,
        model=_INITIALIZER,
        speculative_decoding_model=_DSPARK,
        evaluations=(),
        seed=20261020,
        sample_namespace="datasets/mochi-rl",
        wandb_entity="marin-community",
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=2, temporary_storage_ttl_days=3),
        temporary_output=True,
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
