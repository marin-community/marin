# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run closure measurements and FTPO through the established Doom preset interface."""

import os
from dataclasses import replace

from marin.rl.skyrl import SkyRLRetentionPolicy
from skyrlrecipe import RecipePatch
from skyrlrecipe.declared import EvaluationCallback, EvaluationProfile, HFModelSaveCallback
from skyrlrecipe.sampling import EvalSamplingParams

from experiments.post_training import rl
from experiments.post_training.mochi_doom_ftpo.launch import BASELINE, BASELINE_LAYOUT, SMOKE, generation_config
from experiments.post_training.rl_presets import STOP_TOKEN_IDS, Evaluation, Generation, ModelPresets, Recipe
from experiments.post_training.structure_closure.configuration import EVAL_SEEDS, closure_config, closure_layout

VERSION = "2026.12.02.1"
NATIVE_TASKS = f"mochi-structure-closure-native@{VERSION}"
TARGET_TASKS = f"mochi-structure-closure-targets@{VERSION}"


def closure_evaluations(*, training: bool) -> tuple[Evaluation, ...]:
    """Score the full held-out panel with the frozen three-seed vector."""
    return tuple(
        Evaluation(
            name=f"closure_seed{seed}",
            file="full_validation",
            source="held_out",
            every=1 if training and index == 0 else None,
            at_start=False,
            profile=EvaluationProfile(
                n_samples_per_prompt=1,
                sampling_params=EvalSamplingParams(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    seed=seed,
                    max_generate_length=1024,
                    stop_token_ids=STOP_TOKEN_IDS,
                    skip_special_tokens=False,
                ),
            ),
        )
        for index, seed in enumerate(EVAL_SEEDS)
    )


_closure = closure_config().to_skyrl()
CLOSURE_BASELINE = replace(
    BASELINE,
    name="closure-baseline",
    revision=VERSION,
    tasks=NATIVE_TASKS,
    held_out_tasks=NATIVE_TASKS,
    accepts_init=False,
    seed=42,
    sample_namespace="datasets/mochi-structure-closure",
    recipe=replace(
        BASELINE.recipe,
        layout=replace(
            closure_layout(),
            name="closure-baseline-80",
            workload=Generation(replace(BASELINE_LAYOUT.workload.plan, num_inference_engines=5)),
            role_topology=BASELINE_LAYOUT.role_topology,
        ),
        config=generation_config(1024).merge(
            RecipePatch.from_document({key: _closure[key] for key in ("context_budget", "environment")})
        ),
    ),
    evaluations=closure_evaluations(training=False),
    budget="80 GB200; full native panel, three fixed seeds, no optimizer",
)
CLOSURE_FTPO = replace(
    SMOKE,
    name="closure-ftpo",
    revision="2026.12.03.1",
    tasks=TARGET_TASKS,
    held_out_tasks=NATIVE_TASKS,
    accepts_init=False,
    seed=42,
    sample_namespace="datasets/mochi-structure-closure",
    batch_mix=None,
    recipe=Recipe(layout=closure_layout(), fixed_reply_tokens=None, config=closure_config()),
    # Reuse the audited untrained-policy panel from abfb8a29e12e; all three
    # seeds still run after each update. See logbook #104, comment 7374412890.
    evaluations=closure_evaluations(training=True)[:1],
    additional_callbacks=(
        EvaluationCallback(
            type="evaluation",
            eval_steps=1,
            eval_before_train=False,
            eval_on_train_end=False,
            additional_evaluations={
                evaluation.name: evaluation.profile.replace(schedule="every_evaluation")
                for evaluation in closure_evaluations(training=True)[1:]
            },
        ),
        HFModelSaveCallback(type="hf_model_save", save_steps=1, save_on_train_end=False),
    ),
    # Keep both comparison checkpoints until their HF exports and selection are sealed.
    # The final retention pass removes only this arm's nonfinal native state.
    retention=SkyRLRetentionPolicy(resume_checkpoint_count=2, temporary_storage_ttl_days=3),
    budget="192 GB200; matched two-update FTPO arm",
)
CLOSURE = ModelPresets(
    model="mochi",
    namespace="mochi-structure-closure",
    control_pins={},
    presets=(CLOSURE_BASELINE, CLOSURE_FTPO),
    needs_completed_default_export=False,
)


if __name__ == "__main__":
    os.environ.setdefault("MARIN_PREFIX", "s3://marin-us-east-08a/marin")
    os.environ.setdefault("MARIN_TEMP_PREFIX", "s3://marin-us-east-08a/tmp/ttl=3d")
    for variable in ("MARIN_PREFIX", "MARIN_TEMP_PREFIX"):
        if not os.environ[variable].startswith("s3://marin-us-east-08a/"):
            raise ValueError(f"{variable} must stay in cw-us-east-08a")
    raise SystemExit(rl.main(CLOSURE, forward_env=("MARIN_PREFIX", "MARIN_TEMP_PREFIX")))
