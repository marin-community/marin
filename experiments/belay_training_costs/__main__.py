# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print Belay's stage costs through post-training and the Gate 4 re-score.

Usage::

    uv run python -m experiments.belay_training_costs
    uv run python -m experiments.belay_training_costs --refresh-runs
"""

import argparse
from collections.abc import Iterable
from dataclasses import replace

from experiments.belay_training_costs.inputs import HERO_RUNS, RUNS_PATH, load_runs, load_scaling, refresh_runs
from experiments.belay_training_costs.stage_costs import (
    PRETRAINING_ONLY,
    ROOFLINE,
    SEARCH_RATIO_KNOTS,
    WORKLOAD,
    Gpu,
    MlaCache,
    Projection,
    Replica,
    RolloutLayout,
    Run,
    Scaling,
    Scenario,
    SearchRatio,
    Stage,
    StageKind,
    Workload,
    estimate,
    forward_flops_per_token,
    projections,
    rollout_batch,
)

# Marin's measurements on the Aug hero, set beside the estimates in the report. The serving figures are from
# the benchmark of one server on 16 GPUs, with a data-parallel rank on each and the experts split over all 16,
# on 70-token prompts.
SERVING_BENCHMARK_URL = "https://github.com/marin-community/marin/issues/11430"
# The stored run with the measured model's dimensions.
MEASURED_RUN = HERO_RUNS["aughero"]
MEASURED_REPLICA_GPUS = 16
MEASURED_PROMPT_TOKENS = 70
# Output tokens per GPU-second by sequences per GPU, at 1,024 output tokens (Table 1: R22, R16, R16, R17).
MEASURED_DECODE_RATE = {32: 861, 64: 1_433, 128: 2_391, 192: 2_821}
MEASURED_DECODE_RESPONSE_TOKENS = 1_024
# Share of the KV cache in use by (sequences per GPU, output tokens) (R9, R10), and the share of a GPU's HBM
# that server takes for weights and cache together.
MEASURED_CACHE_USE = {(128, 1_024): 0.553, (32, 4_096): 0.317, (48, 4_096): 0.472}
MEASURED_SERVER_HBM_SHARE = 0.90
# Median seconds per step of the production hero by context, at 46,137,344 tokens per step throughout (W&B
# throughput/duration of hero-mfu30-step231k, hero-ctx16k-step257k, hero-ctx65k-step372k and
# hero-lce-log65536sq-step390k).
PRODUCTION_STEP_SECONDS = {4_096: 13.46, 16_384: 13.85, 65_536: 16.12, 262_144: 29.00}
# Share of wall time Big Mochi's learner spent on policy training on steps 2 to 8; it was 44.1% over steps 191
# to 199 (https://github.com/marin-community/marin/issues/12798).
MEASURED_LEARNER_DUTY = 0.15


def measured_replica(run: Run) -> Replica:
    return Replica(run, MEASURED_REPLICA_GPUS, MlaCache.LATENT)


def measured_layout(sequences_per_gpu: int, response_tokens: int) -> RolloutLayout:
    return RolloutLayout(
        prompt_tokens=MEASURED_PROMPT_TOKENS,
        response_tokens=response_tokens,
        samples_per_prompt=1,
        sequences_per_gpu=sequences_per_gpu,
    )


def measured_decode_efficiency(run: Run, gpu: Gpu, sequences_per_gpu: int) -> float:
    """Measured output tokens per GPU-second over the roofline's decode rate, at the serving benchmark's layout."""
    layout = measured_layout(sequences_per_gpu, MEASURED_DECODE_RESPONSE_TOKENS)
    batch = rollout_batch(measured_replica(run), layout, gpu)
    return MEASURED_DECODE_RATE[sequences_per_gpu] * batch.decode_seconds / batch.decode_tokens


def estimated_cache_use(run: Run, gpu: Gpu, sequences_per_gpu: int, response_tokens: int) -> float:
    """Share of the benchmarked server's cache pool that full-length sequences fill."""
    batch = rollout_batch(measured_replica(run), measured_layout(sequences_per_gpu, response_tokens), gpu)
    return batch.cache_bytes / (MEASURED_SERVER_HBM_SHARE * gpu.hbm_bytes - batch.weight_bytes)


def measured_context_mfu_ratio(run: Run, sequence_tokens: int) -> float:
    """MFU at ``sequence_tokens`` over the base MFU, from the production hero's step times at fixed tokens per step."""
    base_tokens = run.max_seq_len
    flops_ratio = forward_flops_per_token(run, sequence_tokens) / forward_flops_per_token(run, base_tokens)
    return flops_ratio / (PRODUCTION_STEP_SECONDS[sequence_tokens] / PRODUCTION_STEP_SECONDS[base_tokens])


def sweep(proposed: Scenario, measured_run: Run) -> list[Scenario]:
    """Each single change to ``proposed`` that the report re-scores."""
    layout = proposed.workload.rollouts
    decode_efficiency = measured_decode_efficiency(measured_run, proposed.gpu, layout.sequences_per_gpu)
    context_mfu_ratio = measured_context_mfu_ratio(measured_run, max(PRODUCTION_STEP_SECONDS))

    def assuming(name: str, **changes: float) -> Scenario:
        return replace(proposed, name=name, assumptions=replace(proposed.assumptions, **changes))

    def reshaped(name: str, **changes: int) -> Scenario:
        return replace(proposed, name=name, workload=replace(proposed.workload, rollouts=replace(layout, **changes)))

    return [
        assuming("search ratio x0.5", search_ratio_scale=0.5),
        assuming("search ratio x2", search_ratio_scale=2.0),
        replace(proposed, name="no log-probability pass", workload=replace(proposed.workload, logprob_passes=0)),
        reshaped("32 sequences per GPU", sequences_per_gpu=32),
        reshaped("128 sequences per GPU", sequences_per_gpu=128),
        reshaped("8,192-token responses", response_tokens=8_192),
        reshaped("16,384-token responses", response_tokens=16_384),
        reshaped("1 sample per prompt", samples_per_prompt=1),
        replace(
            proposed,
            name="materialized MLA cache",
            assumptions=replace(proposed.assumptions, mla_cache=MlaCache.MATERIALIZED),
        ),
        assuming(
            f"context at {context_mfu_ratio:.2f} of the base MFU (measured at 262K)",
            context_mfu_ratio=context_mfu_ratio,
        ),
        assuming(
            f"RL learning at {MEASURED_LEARNER_DUTY:.2f} of the base MFU (Big Mochi's learner duty)",
            rl_mfu_ratio=MEASURED_LEARNER_DUTY,
        ),
        assuming(
            f"serving at {decode_efficiency:.2f} of the roofline (measured decode)",
            serving_efficiency=decode_efficiency,
        ),
        assuming("serving at 0.10 of the roofline", serving_efficiency=0.1),
        assuming("serving at 0.01 of the roofline", serving_efficiency=0.01),
    ]


def markdown_table(header: Iterable[str], rows: Iterable[Iterable[str]]) -> str:
    header = list(header)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def hours_label(hours: float) -> str:
    return f"{hours:,.0f}" if hours >= 100 else f"{hours:.3g}"


def search_label(search: SearchRatio) -> str:
    return f"{search.ratio:.2f}" + (" (extrapolated)" if search.extrapolated else "")


def stage_label(stage: Stage) -> str:
    if stage.kind is StageKind.CONTEXT:
        return f"context extension, {stage.sequence_tokens:,} tokens"
    return {
        StageKind.BASE: "base pre-training",
        StageKind.SFT: "supervised fine-tuning",
        StageKind.RL_UPDATES: "RL learning, updates",
        StageKind.LOGPROB_PASSES: "RL learning, log-probability passes",
        StageKind.ROLLOUTS: "rollout search",
    }[stage.kind]


def workload_table(workload: Workload) -> str:
    layout = workload.rollouts

    def base_tokens_label(share: float) -> str:
        return f"{100 * share:.3g}% of the base tokens"

    rows = [
        ["context extension", base_tokens_label(phase.share), f"{phase.sequence_tokens:,}", ""]
        for phase in workload.context_phases
    ]
    rows += [
        ["supervised fine-tuning", base_tokens_label(workload.sft_share), f"{workload.sft_sequence_tokens:,}", ""],
        [
            "RL learning",
            base_tokens_label(workload.rl_share),
            f"{layout.rollout_tokens:,}",
            f"log-probability passes per token: {workload.logprob_passes}",
        ],
        [
            "rollout search",
            "the Delphi curve's ratio times the RL learning FLOPs",
            f"{layout.rollout_tokens:,}",
            f"{layout.prompt_tokens:,}-token prompts shared by {layout.samples_per_prompt} samples, "
            f"{layout.response_tokens:,}-token responses, {layout.sequences_per_gpu} sequences per GPU, "
            f"{workload.replica_gpus} GPUs per replica, bf16",
        ],
    ]
    return markdown_table(["Stage", "Volume", "Tokens per sequence", "Details"], rows)


def assumption_table(scaling: Scaling, scenario: Scenario) -> str:
    gpu, workload, assumptions = scenario.gpu, scenario.workload, scenario.assumptions
    last_flops, last_ratio = SEARCH_RATIO_KNOTS[-1]
    rows = [
        ["GB200 peak FLOPs per second", f"{gpu.peak_flops:.2e}", "scaling.json"],
        [
            "GB200 HBM",
            f"{gpu.hbm_bytes / 1e9:.0f} GB at {gpu.hbm_bandwidth / 1e12:.0f} TB/s",
            "NVIDIA's GB200 NVL72 figures over 72 GPUs",
        ],
        ["Base MFU", ", ".join(f"{recipe.mfu:.3f} ({recipe.name})" for recipe in scaling.recipes), "scaling.json"],
        ["Context-extension MFU", f"{assumptions.context_mfu_ratio:.2f} of the base MFU", "assumed"],
        ["SFT MFU", "the base MFU", "assumed"],
        ["RL learning MFU", f"{assumptions.rl_mfu_ratio:.2f} of the base MFU", "assumed"],
        [
            "Search volume",
            f"{assumptions.search_ratio_scale:.2f} of the Delphi curve",
            f"held at {last_ratio} beyond {last_flops:.0e} FLOPs",
        ],
        ["Rollout generation", f"{assumptions.serving_efficiency:.2f} of the roofline's rate", "assumed"],
        ["MLA cache", str(assumptions.mla_cache), "assumed: Belay has no inference server"],
        ["Other inference", "none", f"workload {workload.version} has no teacher, reference or reward model pass"],
        [
            "Outside the roofline",
            "short-convolution histories, embedding lookups, communication between GPUs, queueing",
            "not charged",
        ],
    ]
    return markdown_table(["Input", "Value", "Basis"], rows)


def hero_summary_table(today: dict[str, Projection], end_to_end: dict[str, Projection]) -> str:
    header = [
        "Recipe",
        "Base run today, FLOPs",
        "BPB today",
        "Base run, FLOPs",
        "Base tokens",
        "BPB",
        "r(C)",
        "Rollouts",
    ]
    rows = [
        [
            projection.recipe.name,
            f"{today[recipe_id].estimate.base_flops:.3e}",
            f"{today[recipe_id].bpb:.4f}",
            f"{projection.estimate.base_flops:.3e}",
            f"{projection.estimate.base_tokens:.3e}",
            f"{projection.bpb:.4f}",
            search_label(projection.estimate.search),
            f"{projection.estimate.rollouts:.2e}",
        ]
        for recipe_id, projection in end_to_end.items()
    ]
    return markdown_table(header, rows)


def hero_stage_table(end_to_end: dict[str, Projection]) -> str:
    estimates = [projection.estimate for projection in end_to_end.values()]
    names = [projection.recipe.name for projection in end_to_end.values()]
    header = ["Stage"] + [f"{name}, GB200-hours" for name in names] + [f"{name}, share" for name in names]
    rows = []
    for index, stage in enumerate(estimates[0].stages):
        hours = [estimate.stages[index].hours for estimate in estimates]
        shares = [stage_hours / estimate.total_hours for stage_hours, estimate in zip(hours, estimates, strict=True)]
        rows.append([stage_label(stage)] + [f"{stage_hours:,.0f}" for stage_hours in hours] + list(map(percent, shares)))
    rows.append(["total"] + [f"{estimate.total_hours:,.0f}" for estimate in estimates] + ["100.0%"] * len(estimates))
    return markdown_table(header, rows)


def inference_table(end_to_end: dict[str, Projection]) -> str:
    header = ["Recipe", "Prefill, tokens/GPU-s", "Decode, tokens/GPU-s", "Weights, GB", "Cache, GB", "State, GB", "Fits"]
    rows = []
    for projection in end_to_end.values():
        batch = projection.estimate.batch
        rows.append(
            [
                projection.recipe.name,
                f"{batch.prefill_tokens / batch.prefill_seconds:,.0f}",
                f"{batch.decode_tokens / batch.decode_seconds:,.0f}",
                f"{batch.weight_bytes / 1e9:.1f}",
                f"{batch.cache_bytes / 1e9:.1f}",
                f"{batch.state_bytes / 1e9:.1f}",
                "yes" if batch.fits else "no",
            ]
        )
    return markdown_table(header, rows)


def rung_table(scaling: Scaling, scenario: Scenario) -> str:
    header = [
        "Recipe",
        "Rung",
        "BPB",
        "Tokens",
        "Base",
        "Context",
        "SFT",
        "RL updates",
        "Log-probability passes",
        "Rollout search",
        "All stages",
        "r(C)",
    ]
    rows = []
    for recipe in scaling.recipes:
        for rung in recipe.rungs:
            result = estimate(rung.run, recipe.mfu, rung.base_flops, scenario)
            stage_hours = [
                result.hours(StageKind.BASE),
                result.hours(StageKind.CONTEXT),
                result.hours(StageKind.SFT),
                result.hours(StageKind.RL_UPDATES),
                result.hours(StageKind.LOGPROB_PASSES),
                result.hours(StageKind.ROLLOUTS),
                result.total_hours,
            ]
            rows.append(
                [
                    recipe.name,
                    rung.name,
                    f"{rung.bpb:.4f}",
                    f"{rung.run.total_tokens:.3e}",
                    *map(hours_label, stage_hours),
                    search_label(result.search),
                ]
            )
    return markdown_table(header, rows)


def rescore_table(scaling: Scaling, rescored: dict[str, dict[str, Projection]]) -> str:
    """Speedups and stage shares by scenario name. Changes are against the first scenario."""
    candidates = [recipe for recipe in scaling.recipes if recipe.id != scaling.reference]
    baseline = next(iter(rescored.values()))
    header = ["Scenario"]
    for recipe in candidates:
        header += [f"{recipe.name}, speedup", "Change"]
    for recipe in scaling.recipes:
        header += [f"{recipe.name}: base", "context", "RL learning", "rollout search", "fits"]
    rows = []
    for name, projected in rescored.items():
        row = [name]
        for recipe in candidates:
            speedup = projected[recipe.id].speedup
            row += [f"{speedup:.4f}", f"{100 * (speedup / baseline[recipe.id].speedup - 1):+.2f}%"]
        for recipe in scaling.recipes:
            result = projected[recipe.id].estimate
            total = result.total_hours
            row += [
                percent(result.hours(StageKind.BASE) / total),
                percent(result.hours(StageKind.CONTEXT) / total),
                percent(result.hours(StageKind.RL_UPDATES, StageKind.LOGPROB_PASSES) / total),
                percent(result.hours(StageKind.ROLLOUTS) / total),
                "yes" if result.batch.fits else "no",
            ]
        rows.append(row)
    return markdown_table(header, rows)


def measurement_tables(gpu: Gpu, run: Run) -> str:
    """Estimates for the Aug hero's dimensions beside Marin's measurements on the Aug hero."""
    decode_rows = []
    for sequences, measured in MEASURED_DECODE_RATE.items():
        efficiency = measured_decode_efficiency(run, gpu, sequences)
        decode_rows.append([str(sequences), f"{measured / efficiency:,.0f}", f"{measured:,}", percent(efficiency)])
    cache_rows = [
        [
            str(sequences),
            f"{response_tokens:,}",
            percent(estimated_cache_use(run, gpu, sequences, response_tokens)),
            percent(use),
        ]
        for (sequences, response_tokens), use in MEASURED_CACHE_USE.items()
    ]
    base_tokens = run.max_seq_len
    context_rows = []
    for tokens, seconds in PRODUCTION_STEP_SECONDS.items():
        if tokens == base_tokens:
            continue
        flops_ratio = forward_flops_per_token(run, tokens) / forward_flops_per_token(run, base_tokens)
        step_ratio = seconds / PRODUCTION_STEP_SECONDS[base_tokens]
        context_rows.append(
            [f"{tokens:,}", f"{flops_ratio:.3f}", f"{step_ratio:.3f}", f"{flops_ratio / step_ratio:.3f}"]
        )
    return "\n\n".join(
        [
            f"The estimates use {run.name}, which has the Aug hero's dimensions and the 16K vocabulary. The measured "
            "model has the 128K vocabulary: about 3% more forward FLOPs per token.",
            f"Decode on one {MEASURED_REPLICA_GPUS}-GPU server, {MEASURED_PROMPT_TOKENS}-token prompts and "
            f"{MEASURED_DECODE_RESPONSE_TOKENS:,} output tokens ({SERVING_BENCHMARK_URL}):",
            markdown_table(
                ["Sequences per GPU", "Roofline, tokens/GPU-s", "Measured", "Measured / roofline"], decode_rows
            ),
            f"KV cache in use on that server, as a share of {MEASURED_SERVER_HBM_SHARE:.2f} of HBM less the weights:",
            markdown_table(["Sequences per GPU", "Output tokens", "Estimated", "Measured"], cache_rows),
            "Seconds per step of the production hero at fixed tokens per step, against its 4,096-token steps (W&B):",
            markdown_table(
                ["Tokens per sequence", "FLOPs per token", "Seconds per step", "Implied MFU ratio"], context_rows
            ),
        ]
    )


def report(scaling: Scaling, measured_run: Run) -> str:
    """The report for ``scaling``. ``measured_run`` has the dimensions of the model Marin measured."""
    today = Scenario("pre-training only (today)", PRETRAINING_ONLY, ROOFLINE, scaling.gpu)
    proposed = Scenario(f"workload {WORKLOAD.version} at the roofline", WORKLOAD, ROOFLINE, scaling.gpu)
    reference = scaling.recipe(scaling.reference)
    rescored = {
        scenario.name: projections(scaling, scenario) for scenario in [today, proposed, *sweep(proposed, measured_run)]
    }
    end_to_end = rescored[proposed.name]
    sections = [
        f"# Belay training costs, workload {WORKLOAD.version}",
        "## Workload",
        workload_table(WORKLOAD),
        "## Assumptions",
        assumption_table(scaling, proposed),
        f"## Hero scale: {scaling.gb200_hours:,.0f} GB200-hours through every stage",
        hero_summary_table(rescored[today.name], end_to_end),
        hero_stage_table(end_to_end),
        "## Rollout batch per GPU at hero scale (Gate 3b)",
        inference_table(end_to_end),
        "## Ladder rungs, GB200-hours",
        rung_table(scaling, proposed),
        f"## Re-score against {reference.name}",
        rescore_table(scaling, rescored),
        "## Estimates against measurements",
        measurement_tables(scaling.gpu, measured_run),
    ]
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh-runs", action="store_true", help=f"update {RUNS_PATH.name} from W&B and exit")
    args = parser.parse_args()
    if args.refresh_runs:
        refresh_runs()
        return
    runs = load_runs()
    print(report(load_scaling(runs), runs[MEASURED_RUN]))


if __name__ == "__main__":
    main()
