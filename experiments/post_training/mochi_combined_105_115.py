# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched two-arm Mochi RL run combining the #105 loop judge and the #115 closure penalty.

Both arms train on one new six-source mix and share every launch setting the
805ebafc4e arms used: the .131/step-400407 initializer, the .715/.131
optimizer, 50 updates, staleness 3, a 64-group update, and the hard per-family
group quota. The treatment adds the loop judge (including judge-eligible masked
wall-clock timeouts) and the structure-closure penalty; the control runs the
same mix without either mechanism.

      +-------------------------+   +---------------------------+
      | control                 |   | treatment                 |
      | mix, no judge, no       |   | mix + loop judge + masked |
      | closure penalty         |   | timeout judging + closure |
      +-------------------------+   +---------------------------+
"""

from dataclasses import replace
from fractions import Fraction

from skyrlrecipe import RecipePatch, sections
from skyrlrecipe.locality import RoleTopologyMode

from experiments.post_training import rl
from experiments.post_training.mochi_closure_compiler import CLOSURE_COMPILER_PATCH
from experiments.post_training.mochi_loop_judge import MOCHI_LOOP_JUDGE_CONTROL, MOCHI_LOOP_JUDGE_TREATMENT
from experiments.post_training.rl_presets import BatchMix, ModelPresets, Preset

SELECTION_NAME = "mochi-combined-105-115@2026.12.11.1"

DIRECT_TOGETHER_JUDGE = {
    "base_url": "https://api.together.xyz/v1",
    "api_key_env": "TOGETHER_API_KEY",
}

# The 12/06 mix decision. A 64-group update cannot express 12.5/15/20 exactly, so
# the integer allocation is 16/13/10/9/8/8: swe_rebench and polaris/reasoning_gym
# keep their exact shares, calibforge gains 0.31 pt, Goedel gains 0.63 pt and
# math_tir loses 0.94 pt. The documented weights are in SPEC.md beside the run.
COMBINED_BATCH_MIX = BatchMix(
    {
        "calibforge": Fraction(13, 64),
        "goedel": Fraction(10, 64),
        "math_tir": Fraction(9, 64),
        "polaris": Fraction(8, 64),
        "reasoning_gym": Fraction(8, 64),
        "swe_rebench": Fraction(16, 64),
    }
)

# #12975 makes the masked-timeout policy explicit whenever the judge is enabled.
# The combined treatment judges a masked wall-clock timeout and un-masks a
# flagged loop; every other loop-judge setting is the #105 treatment's.
_MASKED_TIMEOUT_JUDGE = RecipePatch(
    generator=sections.Generator(
        loop_judge=sections.LoopJudge(
            enabled=True,
            penalty=1.0,
            reward_floor=-2.0,
            max_concurrent=4,
            judge_masked_timeouts=True,
        ),
    )
)

_COMBINED_TREATMENT_RECIPE = replace(
    MOCHI_LOOP_JUDGE_TREATMENT.recipe,
    config=MOCHI_LOOP_JUDGE_TREATMENT.recipe.config.merge(CLOSURE_COMPILER_PATCH, _MASKED_TIMEOUT_JUDGE),
)

_COMBINED_MACHINES = RecipePatch(
    environment=sections.Environment(
        task_sessions={
            "remote_judge": DIRECT_TOGETHER_JUDGE,
            "factory_order": ["shellsim", "daytona", "local"],
            "task_spec": {
                # Unpinned image tasks use the same Daytona profile as rows
                # that name that backend; SWE-rebench declares network access.
                "task_machine": MOCHI_LOOP_JUDGE_CONTROL.recipe.config.to_skyrl()["environment"]["task_sessions"][
                    "task_spec"
                ]["task_machine_by_backend"]["daytona"],
            },
        },
    )
)

_DRAFT = MOCHI_LOOP_JUDGE_CONTROL.speculative_decoding_model
assert _DRAFT is not None
_COMBINED_SERVING = RecipePatch(
    generator=sections.Generator(
        vllm_attention_backend="FLASHINFER",
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.94,
        engine_init_kwargs={
            "moe_backend": "flashinfer_cutlass",
            "all2all_backend": "flashinfer_nvlink_one_sided",
        },
        speculative_decoding=sections.SpeculativeDecoding(method="dspark", model=_DRAFT, num_speculative_tokens=2),
    ),
    extra_env={"VLLM_USE_NCCL_SYMM_MEM": "1"},
)


def _combined(preset: Preset, name: str, recipe) -> Preset:
    workload = recipe.layout.workload
    return replace(
        preset,
        name=name,
        recipe=replace(
            recipe,
            layout=replace(
                recipe.layout,
                coordinator_timeout_hours=0,
                job_timeout_seconds=0,
                role_topology=RoleTopologyMode.NVLINK_DOMAIN,
                workload=replace(
                    workload,
                    plan=replace(
                        workload.plan,
                        num_inference_engines=12,
                        inference_engine_data_parallel_size=8,
                        inference_engine_expert_parallel_size=8,
                    ),
                ),
            ),
            config=recipe.config.merge(_COMBINED_MACHINES, _COMBINED_SERVING),
        ),
        tasks=SELECTION_NAME,
        batch_mix=COMBINED_BATCH_MIX,
        excluded_training_families=(),
    )


MOCHI_COMBINED_CONTROL = _combined(
    MOCHI_LOOP_JUDGE_CONTROL, "mochi-combined-105-115-control", MOCHI_LOOP_JUDGE_CONTROL.recipe
)
MOCHI_COMBINED_TREATMENT = _combined(
    MOCHI_LOOP_JUDGE_TREATMENT, "mochi-combined-105-115-treatment", _COMBINED_TREATMENT_RECIPE
)

MOCHI_COMBINED_105_115 = ModelPresets(
    model="mochi",
    presets=(MOCHI_COMBINED_CONTROL, MOCHI_COMBINED_TREATMENT),
    namespace="mochi-rl",
)


def main() -> int:
    return rl.main(MOCHI_COMBINED_105_115)


if __name__ == "__main__":
    raise SystemExit(main())
