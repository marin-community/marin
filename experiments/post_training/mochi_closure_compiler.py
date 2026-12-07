# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Closure-compiler treatment paired with the #105 control for logbook #115.

The control protocol, including its seed, data, layout and evaluation cadence,
is inherited unchanged. Only failed-rollout compiler token penalties are added.
"""

from dataclasses import replace

from skyrlrecipe import RecipePatch, sections

from experiments.post_training import rl
from experiments.post_training.mochi_loop_judge import MOCHI_LOOP_JUDGE_CONTROL
from experiments.post_training.rl_presets import ModelPresets

CLOSURE_COMPILER_PATCH = RecipePatch(
    generator=sections.Generator(
        trajectory_reward_shaping=sections.TrajectoryRewardShaping(
            enabled=True,
            closure_compiler=sections.ClosureCompiler(
                enabled=True,
                markup_weight=0.25,
                json_weight=0.25,
                schema_weight=0.15,
                stray_weight=0.10,
                max_penalty=1.0,
            ),
        ),
    ),
)

MOCHI_CLOSURE_COMPILER_TREATMENT = replace(
    MOCHI_LOOP_JUDGE_CONTROL,
    name="mochi-closure-compiler-treatment",
    recipe=replace(
        MOCHI_LOOP_JUDGE_CONTROL.recipe,
        config=MOCHI_LOOP_JUDGE_CONTROL.recipe.config.merge(CLOSURE_COMPILER_PATCH),
    ),
)

MOCHI_CLOSURE_COMPILER = ModelPresets(
    model="mochi",
    presets=(MOCHI_CLOSURE_COMPILER_TREATMENT,),
    namespace="mochi-rl",
)


def main() -> int:
    return rl.main(MOCHI_CLOSURE_COMPILER)


if __name__ == "__main__":
    raise SystemExit(main())
