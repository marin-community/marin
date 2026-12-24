# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Belay's training-cost estimates against the page, Belay's FLOP counter, the serving benchmark and worked cases."""

import itertools
import json
from dataclasses import replace

import pytest

from experiments.belay_training_costs.__main__ import estimated_cache_use
from experiments.belay_training_costs.inputs import (
    GB200_HBM_BANDWIDTH,
    GB200_HBM_BYTES,
    load_runs,
    run_from_record,
    wandb_record,
)
from experiments.belay_training_costs.stage_costs import (
    PRETRAINING_ONLY,
    ROOFLINE,
    WORKLOAD,
    Assumptions,
    AttentionGroup,
    ContextPhase,
    Gpu,
    LocalMixer,
    MlaCache,
    Recipe,
    Replica,
    RolloutLayout,
    Run,
    Scaling,
    Scenario,
    SearchRatio,
    StageKind,
    Workload,
    attended_keys,
    dense_params,
    distinct_experts,
    estimate,
    forward_flops_per_token,
    pass_operations,
    projections,
    rollout_batch,
    roofline_seconds,
    search_ratio,
)

RUNS = load_runs()
# A GB200 at the Belay page's peak FLOPs per second.
GB200 = Gpu(peak_flops=2.5e15, hbm_bytes=GB200_HBM_BYTES, hbm_bandwidth=GB200_HBM_BANDWIDTH)
TODAY = Scenario("today", PRETRAINING_ONLY, ROOFLINE, GB200)
PROPOSED = Scenario("proposed", WORKLOAD, ROOFLINE, GB200)

# Belay's forward_flops_per_token at the belay-ckpt-2026-10-20 tag, with max_seq_len set to 16,384, 65,536 and
# 262,144. The 14-layer Aug hero rung ends on a global layer that the every-fourth rule alone would miss.
COUNTER_FLOPS = {
    "s7n-d512": (106_973_184, 207_636_480, 610_289_664),
    "lc1-h235-d1280": (910_982_272, 1_419_211_552, 3_433_705_672),
    "mfl-mp-qall": (55_509_270_528, 62_757_027_840, 91_748_057_088),
    "mfl-ov-nb": (50_183_018_496, 57_515_668_992, 86_527_921_536),
}
# The same tag's parameter tree: every leaf but token_embed and the expert_mlp stacks.
TREE_DENSE_PARAMS = {"mfl-mp-qall": 15_563_317_440, "s7n-d512": 26_243_856, "lc1-h235-d512": 21_677_824}
# Gate 4's inputs in the Belay page's scaling.json as updated on 2026-11-01, with each rung's C by its run. The
# hero runs are stages S7 and S4-ft of the page's MFU ladder.
PAGE_SCALING = Scaling(
    floor=1.2,
    gb200_hours=300_000,
    gpu=GB200,
    reference="aughero",
    recipes=(
        Recipe(
            id="s7n",
            name="Belay Ckpt Oct 20 2026",
            mfu=0.342,
            loss_scale=62.036,
            loss_exponent=0.08657,
            ratio_intercept=2.5392,
            ratio_slope=-0.006812,
            hero_run=RUNS["mfl-mp-qall"],
            rungs=(),
        ),
        Recipe(
            id="aughero",
            name="Marin Aug Hero Arch",
            mfu=0.288,
            loss_scale=65.621,
            loss_exponent=0.08662,
            ratio_intercept=2.52912,
            ratio_slope=-0.006571,
            hero_run=RUNS["mfl-ov-nb"],
            rungs=(),
        ),
    ),
)
PAGE_RUNG_FLOPS = {
    "s7n-d512": 1.3854098248748237e18,
    "s7n-d768": 9.387976435672547e18,
    "s7n-d1024": 5.74045241436065e19,
    "s7n-d1280L16": 2.2954122115236338e20,
    "lc1-h235-d512": 1.332831578266534e18,
    "lc1-h235-d768": 8.800955329450869e18,
    "lc1-h235-d1024": 5.404363036167242e19,
    "lc1-h235-d1280": 1.6272712503138032e20,
}
# The Gate 4 table as the page rendered it from those inputs: BPB, speedup and model FLOPs, by recipe. Its hero
# card gives Belay's tokens as 5.73T. Each comparison allows half a unit of the page's last digit.
PAGE_GATE4 = {"s7n": (0.725, 2.44, 9.23e23), "aughero": (0.742, 1.00, 7.78e23)}
PAGE_HERO_TOKENS = 5.73e12

# Two layers: a sliding window of 4 below one global layer. One head of width 2, so a key costs 8 FLOPs and
# 8 bytes of cache. Four routed experts of 10 parameters, one per token: 40 FLOPs per token. Dense weights of
# 100 parameters: 200 FLOPs per token. At 8 tokens a sequence attends 36 global and 26 windowed keys, 62 per
# token, so the logged count is 200 + 40 + 62.
TINY_RUN = Run(
    name="tiny",
    vocab_size=10,
    hidden_dim=4,
    num_layers=2,
    global_every=2,
    sliding_window=4,
    max_seq_len=8,
    local_mixer=LocalMixer.SLIDING_WINDOW,
    num_heads=1,
    attention_heads=1,
    head_dim=2,
    stored_kv_heads=1,
    mla_latent_dim=None,
    num_experts=4,
    experts_per_token=1,
    expert_params=10,
    logged_forward_flops=302,
    parameter_count=220,
    total_tokens=8,
)
# The same model with a KDA local layer (a 16-byte state per sequence) and a 3-wide MLA latent on the global
# layer. Only the global layer's 36 keys remain in the count.
TINY_KDA_RUN = replace(TINY_RUN, local_mixer=LocalMixer.KDA, mla_latent_dim=3, logged_forward_flops=276)
# 1,000 FLOPs/s and 250 bytes/s: reading the 200 bytes of dense weights takes 0.8 s.
TINY_GPU = Gpu(peak_flops=1_000.0, hbm_bytes=1_000.0, hbm_bandwidth=250.0)
# Two GPUs that split the experts.
TINY_REPLICA = Replica(TINY_RUN, gpus=2, mla_cache=MlaCache.LATENT)


@pytest.mark.parametrize(("name", "base_flops"), PAGE_RUNG_FLOPS.items())
def test_estimate_at_a_rungs_flops_recovers_the_tokens_its_run_logged(name, base_flops):
    run = RUNS[name]

    # The MFU sets the hours and leaves the tokens alone.
    assert estimate(run, 1.0, base_flops, TODAY).base_tokens == pytest.approx(run.total_tokens, rel=1e-12)


@pytest.mark.parametrize(
    ("name", "sequence_tokens", "counter_flops"),
    [
        (name, tokens, flops)
        for name, by_length in COUNTER_FLOPS.items()
        for tokens, flops in zip((16_384, 65_536, 262_144), by_length, strict=True)
    ],
)
def test_forward_flops_at_longer_contexts_match_belays_counter(name, sequence_tokens, counter_flops):
    assert forward_flops_per_token(RUNS[name], sequence_tokens) == pytest.approx(counter_flops, rel=1e-12)


@pytest.mark.parametrize(("name", "tree_params"), TREE_DENSE_PARAMS.items())
def test_dense_params_for_gated_and_ungated_experts_match_the_parameter_tree(name, tree_params):
    assert dense_params(RUNS[name]) == tree_params


def test_wandb_answer_for_a_rung_parses_into_a_run_that_matches_belays_counter():
    model = {
        "vocab_size": 16384,
        "hidden_dim": 512,
        "num_layers": 6,
        "num_heads": 4,
        "head_dim": 128,
        "global_every": 4,
        "sliding_window": 2048,
        "max_seq_len": 4096,
        "local_mixer": "KDA",
        "mla": True,
        "mla_num_heads": 4,
        "mla_kv_latent_dim": 512,
        "num_kv_heads": 1,
        "global_kv_heads": 1,
        "local_kv_heads": 1,
        "num_experts": 384,
        "num_experts_per_token": 8,
        "latent_dim": 256,
        "intermediate_dim": 384,
        "moe_ungated_relu2": True,
        "kda_chunk_size": 32,
    }
    summary = {
        "throughput/flops_per_token_analytic": 81807360,
        "parameter_count": 487617296,
        "throughput/total_tokens": 5645008896,
        "eval/paloma/macro_bpb": 1.1873,
    }
    answer = {
        "data": {
            "project": {
                "run": {
                    "config": json.dumps({"model": {"desc": None, "value": model}, "trainer": {"value": {}}}),
                    "summaryMetrics": json.dumps(summary),
                }
            }
        }
    }

    run = run_from_record("s7n-d512", wandb_record(answer))

    assert forward_flops_per_token(run, 262_144) == pytest.approx(COUNTER_FLOPS["s7n-d512"][2], rel=1e-12)
    assert dense_params(run) == TREE_DENSE_PARAMS["s7n-d512"]


@pytest.mark.parametrize("window", [None, 4])
def test_attended_keys_over_cached_and_new_tokens_match_a_position_by_position_count(window):
    group = AttentionGroup(layers=1, window=window)
    for cached_tokens, new_tokens in itertools.product(range(7), range(1, 7)):
        positions = range(cached_tokens, cached_tokens + new_tokens)
        counted = sum(position + 1 if window is None else min(position + 1, window) for position in positions)

        assert attended_keys(group, cached_tokens, new_tokens) == counted


@pytest.mark.parametrize(("num_experts", "experts_per_token", "tokens"), [(4, 2, 2), (5, 2, 3), (6, 3, 2)])
def test_distinct_experts_for_small_routing_problems_match_enumeration(num_experts, experts_per_token, tokens):
    choices = list(itertools.combinations(range(num_experts), experts_per_token))
    reached = [len(set().union(*routing)) for routing in itertools.product(choices, repeat=tokens)]

    assert distinct_experts(num_experts, experts_per_token, tokens) == pytest.approx(sum(reached) / len(reached))


def test_search_ratio_between_knots_interpolates_in_log_space():
    # The geometric midpoint of the 3e19 and 9e19 knots takes the geometric mean of 2.2 and 1.45.
    midpoint = search_ratio((3e19 * 9e19) ** 0.5)

    assert midpoint.ratio == pytest.approx((2.2 * 1.45) ** 0.5)
    assert not midpoint.extrapolated
    assert search_ratio(1.8e20) == SearchRatio(0.98, extrapolated=False)


def test_search_ratio_outside_the_knots_holds_the_endpoint_and_flags_it():
    assert search_ratio(1e18) == SearchRatio(11.2, extrapolated=True)
    assert search_ratio(1e24) == SearchRatio(0.73, extrapolated=True)


def test_roofline_seconds_for_a_decode_step_are_set_by_bandwidth():
    # Three sequences with 5 cached tokens.
    # Dense weights: max(600 FLOPs, 200 bytes) -> 0.8 s.
    # Experts: the replica's 6 tokens reach 4 x (1 - 0.75^6) = 3.288 of each layer's 4 experts; this GPU reads
    # half of both layers, 65.76 bytes -> 0.263046875 s (120 FLOPs).
    # Global layer: 6 keys per token -> 144 FLOPs, 144 bytes of cache read and written -> 0.576 s.
    # Windowed layer: 4 keys per token -> 96 FLOPs, 4 cached tokens and the new one, 120 bytes -> 0.48 s.
    step = pass_operations(TINY_REPLICA, sequences=3, new_tokens=1, cached_tokens=5)

    assert roofline_seconds(step, TINY_GPU) == pytest.approx(0.8 + 0.263046875 + 0.576 + 0.48)


def test_roofline_seconds_for_a_prefill_are_set_by_compute():
    # One sequence of 8 new tokens.
    # Dense weights: 1,600 FLOPs -> 1.6 s (200 bytes). Experts: 320 FLOPs -> 0.32 s (79.2 bytes).
    # Global layer: 36 keys -> 288 FLOPs -> 0.288 s (64 bytes). Windowed layer: 26 keys -> 208 FLOPs against
    # 64 bytes written -> 0.256 s, the one operation bandwidth still sets.
    prefill = pass_operations(TINY_REPLICA, sequences=1, new_tokens=8, cached_tokens=0)

    assert roofline_seconds(prefill, TINY_GPU) == pytest.approx(1.6 + 0.32 + 0.288 + 0.256)


@pytest.mark.parametrize(("mla_cache", "cache_seconds"), [(MlaCache.LATENT, 0.432), (MlaCache.MATERIALIZED, 0.576)])
def test_roofline_seconds_with_kda_and_mla_charge_the_state_and_the_chosen_cache(mla_cache, cache_seconds):
    # The decode step above. The KDA layer reads and writes 3 x 16 bytes of state -> 0.384 s and keeps no cache.
    # The global layer moves 6 tokens of 6-byte latents (108 bytes) or of 8-byte keys and values (144 bytes).
    replica = Replica(TINY_KDA_RUN, gpus=2, mla_cache=mla_cache)

    step = pass_operations(replica, sequences=3, new_tokens=1, cached_tokens=5)

    assert roofline_seconds(step, TINY_GPU) == pytest.approx(0.8 + 0.263046875 + 0.384 + cache_seconds)


def test_rollout_batch_prefills_each_prompt_once_for_its_samples():
    # Two samples of one 4-token prompt, 4 response tokens each: one prefill and 3 decode steps.
    # Prefill, one sequence of 4 tokens (1,120 FLOPs): dense weights 800 FLOPs -> 0.8 s; experts, 3.5995 of 4
    # reached by the replica's 8 tokens, 71.99 bytes -> 0.28796 s; each attention layer writes 32 bytes -> 0.128 s.
    # Each decode step, two tokens: dense weights 200 bytes -> 0.8 s; experts, 2.734375 reached by 4 tokens,
    # 54.6875 bytes -> 0.21875 s; the windowed layer moves 5 tokens per sequence, 80 bytes -> 0.32 s. The global
    # layer moves 5, 6 and 7 tokens per sequence -> 0.32, 0.384 and 0.448 s, over 5, 6 and 7 keys (624, 640 and
    # 656 FLOPs a step).
    layout = RolloutLayout(prompt_tokens=4, response_tokens=4, samples_per_prompt=2, sequences_per_gpu=2)

    batch = rollout_batch(TINY_REPLICA, layout, TINY_GPU)

    assert batch.prefill_seconds == pytest.approx(0.8 + 0.2879638671875 + 0.128 + 0.128)
    assert batch.decode_seconds == pytest.approx(3 * (0.8 + 0.21875 + 0.32) + 0.32 + 0.384 + 0.448)
    assert batch.forward_flops == pytest.approx(1_120 + 624 + 640 + 656)
    assert (batch.prefill_tokens, batch.decode_tokens) == (4, 6)


def test_estimate_on_a_worked_recipe_prices_every_stage():
    workload = Workload(
        version="worked",
        context_phases=(ContextPhase(sequence_tokens=16, share=0.5),),
        sft_share=0.1,
        sft_sequence_tokens=8,
        rl_share=0.2,
        logprob_passes=1,
        rollouts=RolloutLayout(prompt_tokens=4, response_tokens=4, samples_per_prompt=2, sequences_per_gpu=2),
        replica_gpus=2,
    )
    assumptions = Assumptions(
        context_mfu_ratio=0.5,
        rl_mfu_ratio=0.25,
        search_ratio_scale=0.5,
        serving_efficiency=0.5,
        mla_cache=MlaCache.LATENT,
    )
    compute_bound_gpu = Gpu(peak_flops=1_000.0, hbm_bytes=1e12, hbm_bandwidth=1e12)

    # 906,000 FLOPs at 3 x 302 per token are 1,000 base tokens. A GPU-hour at 50% MFU delivers 1.8e6 FLOPs.
    result = estimate(TINY_RUN, 0.5, 906_000, Scenario("worked", workload, assumptions, compute_bound_gpu))

    # Context: 500 tokens at 16 tokens per sequence, where 136 global and 58 windowed keys make 240 + 97 FLOPs
    # per token, at half the base MFU. SFT: 100 tokens. RL: 200 tokens at a quarter of the base MFU, three
    # passes for the updates and one for the log-probabilities, 241,600 FLOPs together.
    # Search: 11.2 x 0.5 times the learning FLOPs are 1,352,960 FLOPs, at 1,000 FLOPs/s and half the roofline's
    # rate. A batch of 2 rollouts is 3,040 FLOPs on its GPU (the batch of the test above).
    hours = {
        StageKind.BASE: 906_000 / 1_800_000,
        StageKind.CONTEXT: 500 * 3 * 337 / 900_000,
        StageKind.SFT: 100 * 3 * 302 / 1_800_000,
        StageKind.RL_UPDATES: 200 * 3 * 302 / 450_000,
        StageKind.LOGPROB_PASSES: 200 * 302 / 450_000,
        StageKind.ROLLOUTS: 1_352_960 / 1_000 / 0.5 / 3_600,
    }
    assert {stage.kind: stage.hours for stage in result.stages} == pytest.approx(hours)
    assert result.base_tokens == pytest.approx(1_000)
    assert result.search == SearchRatio(11.2, extrapolated=True)
    assert result.rollouts == pytest.approx(2 * 1_352_960 / 3_040)


@pytest.mark.parametrize(("recipe_id", "page_row"), PAGE_GATE4.items())
def test_projections_without_added_stages_reproduce_the_pages_gate4_table(recipe_id, page_row):
    bpb, speedup, base_flops = page_row

    projection = projections(PAGE_SCALING, TODAY)[recipe_id]

    assert projection.bpb == pytest.approx(bpb, abs=5e-4)
    assert projection.speedup == pytest.approx(speedup, abs=5e-3)
    assert projection.estimate.base_flops == pytest.approx(base_flops, abs=5e20)


def test_projections_without_added_stages_reproduce_the_pages_hero_tokens():
    belay = projections(PAGE_SCALING, TODAY)["s7n"]

    assert belay.estimate.base_tokens == pytest.approx(PAGE_HERO_TOKENS, abs=5e9)


@pytest.mark.parametrize("recipe_id", PAGE_GATE4)
def test_projections_through_every_stage_spend_the_whole_budget(recipe_id):
    projection = projections(PAGE_SCALING, PROPOSED)[recipe_id]

    assert projection.estimate.total_hours == pytest.approx(PAGE_SCALING.gb200_hours, rel=1e-9)


def test_rollout_batch_for_the_hero_runs_holds_the_expected_caches_and_states():
    layout = RolloutLayout(prompt_tokens=1_024, response_tokens=1_536, samples_per_prompt=16, sequences_per_gpu=64)

    belay = rollout_batch(Replica(RUNS["mfl-mp-qall"], gpus=16, mla_cache=MlaCache.LATENT), layout, GB200)
    aug_hero = rollout_batch(Replica(RUNS["mfl-ov-nb"], gpus=16, mla_cache=MlaCache.LATENT), layout, GB200)

    # Belay: 12 global layers keep a 512-wide bf16 latent per token, and 36 KDA layers a 128 x 128 fp32 state
    # for each of 48 heads.
    assert belay.cache_bytes == 64 * 12 * 2_560 * 1_024
    assert belay.state_bytes == 64 * 36 * 48 * 128 * 128 * 4
    # The Aug hero: K and V of 12 heads of 128 in bf16 on every layer, 2,560 tokens on its 12 global layers and
    # the last 2,048 on its 36 windowed ones. A sixteenth of the experts sits on each GPU.
    assert aug_hero.cache_bytes == 64 * (12 * 2_560 + 36 * 2_048) * 6_144
    assert aug_hero.state_bytes == 0
    assert aug_hero.weight_bytes == (534_103_019_520 - 521_838_526_464 * 15 // 16) * 2


def test_rollout_batch_with_long_responses_flags_the_aug_hero_as_out_of_memory():
    layout = RolloutLayout(prompt_tokens=1_024, response_tokens=16_384, samples_per_prompt=16, sequences_per_gpu=64)

    # 111 GB of cache on top of 90 GB of weights, against 186 GB. Belay's latents and states stay under 20 GB.
    assert not rollout_batch(Replica(RUNS["mfl-ov-nb"], gpus=16, mla_cache=MlaCache.LATENT), layout, GB200).fits
    assert rollout_batch(Replica(RUNS["mfl-mp-qall"], gpus=16, mla_cache=MlaCache.LATENT), layout, GB200).fits


@pytest.mark.parametrize(
    ("sequences_per_gpu", "response_tokens", "measured_use"),
    [(128, 1_024, 0.553), (32, 4_096, 0.317), (48, 4_096, 0.472)],
)
def test_estimated_cache_use_for_the_aug_hero_tracks_the_serving_benchmark(
    sequences_per_gpu, response_tokens, measured_use
):
    # KV cache use that the serving benchmark reports for its server at these loads. The estimate leaves out
    # that server's short-convolution state, a few percent of a sequence's cache.
    estimated = estimated_cache_use(RUNS["mfl-ov-nb"], GB200, sequences_per_gpu, response_tokens)

    assert estimated == pytest.approx(measured_use, rel=0.05)
