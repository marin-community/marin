# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shared, predeclared conventional evaluation schedule for the long A/B arms."""

from skyrlrecipe.declared import EvaluationCallback, EvaluationProfile
from skyrlrecipe.sampling import EvalSamplingParams

MONITOR_STEPS = (20, 40, 60, 80)
FULL_STEPS = (50, 100)


def learning_curve_callback(
    monitor_files: tuple[str, ...], full_files: tuple[str, ...], *, sampling: EvalSamplingParams
) -> EvaluationCallback:
    """Use the seed42 monitor as primary, with no duplicate monitor generation at50/100.

    The caller binds the primary validation dataset to the frozen monitor and primary
    sampling to seed42, and replaces the previous evaluation callbacks with this one.
    Initial results are reused only after identity verification.
    """
    if sampling.seed != 42:
        raise ValueError("The primary monitor sampling must bind seed42")
    profiles = {}
    for panel, files, steps, seeds in (
        ("monitor", monitor_files, MONITOR_STEPS, (43, 44)),
        ("full", full_files, FULL_STEPS, (42, 43, 44)),
    ):
        for seed in seeds:
            profiles[f"{panel}_seed{seed}"] = EvaluationProfile(
                sampling_params=sampling.replace(seed=seed),
                n_samples_per_prompt=1,
                data_files=files,
                schedule="steps",
                steps=steps,
            )
    return EvaluationCallback(
        type="evaluation",
        eval_steps=0,
        eval_before_train=False,
        eval_on_train_end=False,
        primary_evaluation_steps=MONITOR_STEPS,
        additional_evaluations=profiles,
    )
