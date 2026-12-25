# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Step 5 multi-domain RLVR launch for the de-looped Packed Snowball Arm A checkpoint.

Builds on ``snowball_rl._TRAIN_LONG_AGENTIC`` with the #115 structure-closure sidecar
(setting ``reasoning_span.penalty=0.0`` as required by ``reward_shaping.py:199``) and
approved memory/anti-regression optimizations from ``RLVR-PLAN.md``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import fields, replace

from marin.execution.lazy import run as run_artifacts
from marin.rl.skyrl import ArtifactHfModel, ResolvedModelLocator
from marin.rl.skyrl_records import read_skyrl_launch_config
from rigging.filesystem.storage_path import StoragePath
from skyrlrecipe import RecipePatch, sections

from experiments.post_training import rl
from experiments.post_training.rl_compose import recovery_checkpoint, selection_artifact
from experiments.post_training.rl_presets import ModelPresets, Preset, StoredResume
from experiments.post_training.snowball_doom_ftpo import adopt_snowball_checkpoint
from experiments.post_training.snowball_rl import _TRAIN_LONG_AGENTIC, _TRAIN_MEDIUM_AGENTIC
from experiments.post_training.task_sets import task_set_ref

DEFAULT_RLVR_TASKS = task_set_ref("arm-a-rlvr")
_HELD_OUT_TASKS = task_set_ref("eval-lite", "eval_lite")

# #115 structure-closure sidecar + approved Step 5 optimizations:
# - reasoning_span.penalty=0.0: mandatory when closure_compiler owns unclosed spans (reward_shaping.py:199).
# - output_projection_chunk_size=1024: cuts peak logit memory on 102k-window packed sequences (numerically identical).
# - Keep apply_overlong_filtering=False (inherited from _TRAIN_LONG_AGENTIC): overlong filtering zeroes loss_mask
#   on truncated rollouts, which conflicts with closure_compiler charging unclosed spans on sampled tokens.
SNOWBALL_RLVR_PATCH = RecipePatch(
    trainer=sections.Trainer(
        project_name="snowball-arm-a-rlvr",
        policy=sections.Policy(
            megatron_config=sections.PolicyMegatronConfig(output_projection_chunk_size=1024),
        ),
    ),
    generator=sections.Generator(
        trajectory_reward_shaping=sections.TrajectoryRewardShaping(
            enabled=True,
            reasoning_span=sections.ReasoningSpan(penalty=0.0, target="marker"),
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
    environment=sections.Environment(
        task_sessions={
            "remote_judge": {
                "base_url": "https://api.together.ai/v1",
                "api_key_env": "TOGETHER_API_KEY",
            },
            # default.yaml sets task_spec.session.max_turns=1; allow full 128-turn Pi agent
            # trajectories on agentic (SWE-Smith) tasks while keeping nonagentic single-turn.
            "task_spec": {
                "by_family": {
                    "agentic": {"session": {"max_turns": 128}},
                },
            },
        },
    ),
)

_RLVR_PILOT = replace(
    _TRAIN_MEDIUM_AGENTIC,
    name="rlvr-pilot",
    tasks=DEFAULT_RLVR_TASKS,
    held_out_tasks=_HELD_OUT_TASKS,
    tasks_input="optional",
    accepts_init=True,
    recipe=replace(
        _TRAIN_MEDIUM_AGENTIC.recipe,
        layout=replace(_TRAIN_MEDIUM_AGENTIC.recipe.layout, priority="interactive"),
        config=_TRAIN_MEDIUM_AGENTIC.recipe.config.merge(SNOWBALL_RLVR_PATCH),
    ),
    temporary_output=True,
    budget="88 H100s (cw-rno2a, interactive); 10-step multi-domain RLVR pilot + #115 closure compiler",
)

_RLVR_LONG = replace(
    _TRAIN_LONG_AGENTIC.with_updates(50),
    name="rlvr-long",
    tasks=DEFAULT_RLVR_TASKS,
    held_out_tasks=_HELD_OUT_TASKS,
    tasks_input="optional",
    accepts_init=True,
    keep_every=2,
    recipe=replace(
        _TRAIN_LONG_AGENTIC.recipe,
        layout=replace(_TRAIN_LONG_AGENTIC.recipe.layout, priority="interactive"),
        config=_TRAIN_LONG_AGENTIC.recipe.config.merge(SNOWBALL_RLVR_PATCH),
    ),
    temporary_output=False,
    budget="256 H100s (cw-rno2a, interactive); 50-step multi-domain RLVR + #115 closure compiler",
)

SNOWBALL_RLVR = ModelPresets(
    model="snowball",
    presets=(_RLVR_PILOT, _RLVR_LONG),
    namespace="snowdoom-rlvr",
)


def _extract_args(argv: list[str]) -> tuple[str | None, str | None, str | None, bool, list[str]]:
    checkpoint_path: str | None = None
    checkpoint_name: str | None = None
    checkpoint_version: str | None = None
    in_iris = False
    remaining: list[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--checkpoint-path" and index + 1 < len(argv):
            checkpoint_path = argv[index + 1]
            index += 2
        elif arg.startswith("--checkpoint-path="):
            checkpoint_path = arg.split("=", 1)[1]
            index += 1
        elif arg == "--checkpoint-name" and index + 1 < len(argv):
            checkpoint_name = argv[index + 1]
            index += 2
        elif arg.startswith("--checkpoint-name="):
            checkpoint_name = arg.split("=", 1)[1]
            index += 1
        elif arg == "--checkpoint-version" and index + 1 < len(argv):
            checkpoint_version = argv[index + 1]
            index += 2
        elif arg.startswith("--checkpoint-version="):
            checkpoint_version = arg.split("=", 1)[1]
            index += 1
        elif arg == "--in-iris":
            in_iris = True
            index += 1
        else:
            remaining.append(arg)
            index += 1
    return checkpoint_path, checkpoint_name, checkpoint_version, in_iris, remaining


_ALLOWED_PRIORITIES = frozenset({"interactive", "batch"})


def _resolve_resume(resume_ref: str, *, preset: Preset) -> StoredResume:
    """Resolve ``NAME@VERSION[:STEP]`` under ``MARIN_PREFIX`` when set, else ``recovery_checkpoint``."""
    marin_prefix = os.environ.get("MARIN_PREFIX")
    if marin_prefix:
        name, sep, version_and_step = resume_ref.rpartition("@")
        version, step_sep, step_text = version_and_step.partition(":")
        if name and sep:
            output = StoragePath(marin_prefix) / name / version
            config = read_skyrl_launch_config(str(output))
            root = StoragePath(config["artifacts"]["checkpoint_root"])
            latest_step = int((root / "latest_ckpt_global_step.txt").read_text().strip())
            step = latest_step if not step_sep else int(step_text)
            checkpoint = root / f"global_step_{step}"
            if (
                0 < step <= latest_step
                and (checkpoint / "trainer_state.pt").exists()
                and (checkpoint / "data.pt").exists()
            ):
                recorded = config.get("inputs", {}).get("model")
                model = (
                    ResolvedModelLocator(**{f.name: recorded[f.name] for f in fields(ResolvedModelLocator)})
                    if recorded
                    else None
                )
                return StoredResume(
                    artifact_name=name,
                    artifact_version=version,
                    step=step,
                    checkpoint=str(checkpoint),
                    model=model,
                )
    return recovery_checkpoint(resume_ref, preset=preset)


def _run_in_iris(
    preset_name: str,
    init: ArtifactHfModel | None,
    *,
    tasks_ref: str | None = None,
    priority: str | None = None,
    resume_ref: str | None = None,
) -> int:
    preset = SNOWBALL_RLVR.by_name[preset_name]
    if priority is not None:
        if priority.lower() not in _ALLOWED_PRIORITIES:
            raise ValueError(
                f"Priority {priority!r} is disallowed for #134 jobs; use one of {sorted(_ALLOWED_PRIORITIES)}"
            )
        preset = replace(
            preset, recipe=replace(preset.recipe, layout=replace(preset.recipe.layout, priority=priority.lower()))
        )
    tasks = selection_artifact(tasks_ref) if tasks_ref is not None else None
    resume = _resolve_resume(resume_ref, preset=preset) if resume_ref is not None else None
    if resume is not None:
        init = None
    built = rl.build_experiment(preset, table=SNOWBALL_RLVR, tasks=tasks, init=init, resume=resume, validate_plan=True)
    run_artifacts(*built.runs)
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    checkpoint_path, checkpoint_name, checkpoint_version, in_iris, remaining = _extract_args(raw)
    if checkpoint_path is not None and not checkpoint_path.startswith("hf://") and checkpoint_version is None:
        checkpoint_version = "2026.12.22"
    init = (
        adopt_snowball_checkpoint(checkpoint_path, name=checkpoint_name, version=checkpoint_version)
        if checkpoint_path is not None
        else None
    )
    if in_iris:
        preset_name = "rlvr-pilot"
        tasks_ref: str | None = None
        priority: str | None = None
        resume_ref: str | None = None
        for idx, token in enumerate(remaining):
            if token == "--preset" and idx + 1 < len(remaining):
                preset_name = remaining[idx + 1]
            elif token.startswith("--preset="):
                preset_name = token.split("=", 1)[1]
            elif token == "--tasks" and idx + 1 < len(remaining):
                tasks_ref = remaining[idx + 1]
            elif token.startswith("--tasks="):
                tasks_ref = token.split("=", 1)[1]
            elif token == "--priority" and idx + 1 < len(remaining):
                priority = remaining[idx + 1]
            elif token.startswith("--priority="):
                priority = token.split("=", 1)[1]
            elif token == "--resume" and idx + 1 < len(remaining):
                resume_ref = remaining[idx + 1]
            elif token.startswith("--resume="):
                resume_ref = token.split("=", 1)[1]
        return _run_in_iris(preset_name, init, tasks_ref=tasks_ref, priority=priority, resume_ref=resume_ref)
    sys.argv = [sys.argv[0], *remaining]
    return rl.main(SNOWBALL_RLVR, init=init)


if __name__ == "__main__":
    raise SystemExit(main())
