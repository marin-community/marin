# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched two-arm Mochi RL run combining the #105 loop judge and the #115 closure penalty.

Both arms use an eight-source mix, the .131/step-400407 initializer, the .715/.131
optimizer, 50 updates, staleness 3, a 64-group update, and hard per-family group
quotas. The treatment adds the loop judge (including judge-eligible masked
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

from experiments.post_training import rl
from experiments.post_training.mochi_closure_compiler import CLOSURE_COMPILER_PATCH
from experiments.post_training.mochi_loop_judge import MOCHI_LOOP_JUDGE_CONTROL, MOCHI_LOOP_JUDGE_TREATMENT
from experiments.post_training.rl_presets import BatchMix, ModelPresets, Preset

SELECTION_NAME = "mochi-combined-105-115-native@2026.12.13.1"

DIRECT_TOGETHER_JUDGE = {
    "base_url": "https://api.together.xyz/v1",
    "api_key_env": "TOGETHER_API_KEY",
}

COMBINED_BATCH_MIX = BatchMix(
    {
        "calibforge": Fraction(13, 64),
        "curriculum_easy": Fraction(8, 64),
        "goedel": Fraction(2, 64),
        "math_tir": Fraction(2, 64),
        "polaris": Fraction(8, 64),
        "precise_if": Fraction(7, 64),
        "reasoning_gym": Fraction(8, 64),
        "swe_rebench": Fraction(16, 64),
    }
)

# The treatment judges masked wall-clock timeouts and restores a flagged loop's
# loss mask. Other judge settings come from the loop-judge preset.
_MASKED_TIMEOUT_JUDGE = RecipePatch(
    generator=sections.Generator(
        loop_judge=sections.LoopJudge(
            enabled=True,
            penalty=1.0,
            reward_floor=-2.0,
            max_concurrent=4,
            judge_masked_timeouts=True,
        ),
    ),
)

_COMBINED_TREATMENT_RECIPE = replace(
    MOCHI_LOOP_JUDGE_TREATMENT.recipe,
    config=MOCHI_LOOP_JUDGE_TREATMENT.recipe.config.merge(CLOSURE_COMPILER_PATCH, _MASKED_TIMEOUT_JUDGE),
)

_COMBINED_RUNTIME = RecipePatch(
    context_budget=MOCHI_LOOP_JUDGE_CONTROL.recipe.config.context_budget.replace(max_new_tokens_per_turn=49152),
    trainer=sections.Trainer(rollout_buffer=sections.RolloutBuffer(max_in_flight=512)),
    trajectory_runner=sections.TrajectoryRunner(max_concurrent_tasks=512),
    environment=sections.Environment(
        task_sessions={
            "remote_judge": DIRECT_TOGETHER_JUDGE,
            "factory_order": ["shellsim", "daytona", "local"],
            "task_spec": {
                "session": {
                    "attempt_timeout": 1800,
                    "model_turn_timeout": None,
                    "tool_turn_timeout": None,
                    "total_turn_timeout": None,
                    "command_timeout": None,
                },
                # Unpinned image tasks use the same Daytona profile as rows
                # that name that backend; SWE-rebench declares network access.
                "task_machine": MOCHI_LOOP_JUDGE_CONTROL.recipe.config.to_skyrl()["environment"]["task_sessions"][
                    "task_spec"
                ]["task_machine_by_backend"]["daytona"],
            },
        },
    ),
)


def _combined(preset: Preset, name: str, recipe) -> Preset:
    return replace(
        preset,
        name=name,
        recipe=replace(
            recipe,
            layout=replace(recipe.layout, coordinator_timeout_hours=0, job_timeout_seconds=0),
            config=recipe.config.merge(_COMBINED_RUNTIME),
        ),
        tasks=SELECTION_NAME,
        batch_mix=COMBINED_BATCH_MIX,
        admits_judged_training=True,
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
