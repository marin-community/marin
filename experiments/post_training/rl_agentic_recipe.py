# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared settings for RL batches that include agent and shell-tool tasks."""

from dataclasses import replace
from fractions import Fraction

from rolloutengine.agents.pi.agent import PI_HARNESS
from skyrlrecipe import RecipePatch, sections

from experiments.post_training.rl_presets import CHECKPOINT_EVALUATION, BatchMix, Preset, Recipe
from experiments.post_training.task_curation.swesmith_training import (
    SWESMITH_DATASET,
    SWESMITH_MACHINE,
    SWESMITH_PI_VERSION,
    VERIFIER_TIMEOUT,
)
from experiments.post_training.task_curation.task_health import task_health_step

# Gaps that a preset reports until it trains on the named tasks.
NO_AGENTIC_TASKS = "no-agentic-tasks"
NO_IMAGE_SANDBOX = "no-image-sandbox"

_BATCH_MIX = BatchMix({"agentic": Fraction(1, 2), "nonagentic": Fraction(1, 2)})
_TRAINING_MACHINE_SLOTS = 256

IMAGE_SANDBOX_DEPLOYMENT = RecipePatch(
    environment=sections.Environment(
        task_sessions={
            "factory_order": ["shellsim", "daytona", "docker", "local"],
            "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"},
        }
    )
)

_AGENTIC_RECIPE = RecipePatch(
    environment=sections.Environment(
        task_sessions={
            "retry": {"max_retries": 1, "wait_multiplier": 2},
            "agent_harnesses": {
                PI_HARNESS: {
                    "version": SWESMITH_PI_VERSION,
                    "thinking": "high",
                    "thinking_format": "chat-template",
                    "setup_timeout": 360,
                },
            },
            "task_spec": {"harness_by_dataset": {SWESMITH_DATASET: PI_HARNESS}},
        }
    ),
    trajectory_runner=sections.TrajectoryRunner(max_concurrent_training_machine_tasks=_TRAINING_MACHINE_SLOTS),
)


def agentic_limits(
    *, trial_timeout: int, agent_timeout: int, stall_timeout: int, memory_mb: int | None = None
) -> RecipePatch:
    allocation = SWESMITH_MACHINE.model_dump(include={"network", "cpus", "storage_mb", "gpus"}, mode="json")
    allocation["memory_mb"] = memory_mb
    return RecipePatch(
        environment=sections.Environment(
            task_sessions={
                "daytona": {"ttl_minutes": (trial_timeout + 59) // 60},
                "task_spec": {
                    "session": {
                        "attempt_timeout": trial_timeout,
                        "total_turn_timeout": agent_timeout,
                        "model_turn_timeout": agent_timeout,
                        "verifier_timeout": VERIFIER_TIMEOUT,
                    },
                    "task_machine": {
                        "startup_timeout": SWESMITH_MACHINE.startup_timeout,
                        "cleanup_timeout": SWESMITH_MACHINE.cleanup_timeout,
                        **allocation,
                    },
                },
            }
        ),
        trainer=sections.Trainer(
            algorithm=sections.Algorithm(group_admission=sections.GroupAdmission(stall_timeout=stall_timeout))
        ),
    )


# The rollout timeout default: no deadline on a turn, tool call, or command; one 30-minute attempt.
ROLLOUT_DEFAULT_ATTEMPT_TIMEOUT = 1800
ROLLOUT_DEFAULT_STALL_TIMEOUT = 3600
_SWESMITH_TASK_MACHINE = SWESMITH_MACHINE.model_dump(include={"network", "cpus", "storage_mb", "gpus"}, mode="json")
ROLLOUT_DEFAULT_LIMITS = RecipePatch(
    environment=sections.Environment(
        task_sessions={
            "daytona": {"ttl_minutes": (ROLLOUT_DEFAULT_ATTEMPT_TIMEOUT + 59) // 60},
            "task_spec": {
                "session": {
                    "attempt_timeout": ROLLOUT_DEFAULT_ATTEMPT_TIMEOUT,
                    "model_turn_timeout": None,
                    "tool_turn_timeout": None,
                    "total_turn_timeout": None,
                    "command_timeout": None,
                    "verifier_timeout": VERIFIER_TIMEOUT,
                },
                "task_machine": {
                    "startup_timeout": SWESMITH_MACHINE.startup_timeout,
                    "cleanup_timeout": SWESMITH_MACHINE.cleanup_timeout,
                    **_SWESMITH_TASK_MACHINE,
                    "memory_mb": None,
                },
            },
        }
    ),
    trainer=sections.Trainer(
        algorithm=sections.Algorithm(
            group_admission=sections.GroupAdmission(stall_timeout=ROLLOUT_DEFAULT_STALL_TIMEOUT)
        )
    ),
)


def _task_recipe(recipe: Recipe, *patches: RecipePatch, max_turns: int) -> Recipe:
    """Merge task settings into a recipe and set the turn limit of its context budget."""
    config = recipe.config
    for patch in patches:
        config = config.merge(patch)
    budget = config.context_budget
    assert budget is not None
    return replace(recipe, config=config.replace(context_budget=budget.replace(max_turns=max_turns)))


def agentic_preset(preset: Preset, *, name: str, limits: RecipePatch) -> Preset:
    """Apply the task mix to a model's training preset."""
    return replace(
        preset,
        name=name,
        tasks_input="required",
        batch_mix=_BATCH_MIX,
        checkpoint_evaluation=CHECKPOINT_EVALUATION if preset.evaluations else (),
        then=task_health_step,
        recipe=_task_recipe(preset.recipe, IMAGE_SANDBOX_DEPLOYMENT, _AGENTIC_RECIPE, limits, max_turns=128),
    )


TOOL_TURNS = 16
_SHELL_TOOL_RECIPE = RecipePatch(
    environment=sections.Environment(
        task_sessions={
            "daytona": {"ttl_minutes": 60},
            "task_spec": {
                "session": {"max_turns": TOOL_TURNS},
                "task_machine": {
                    "memory_mb": 2048,
                    "network": "allow",
                },
                "linux_task_resources": {"cpus": 1, "storage_mb": 10240},
            },
        }
    ),
)


def shell_tool_preset(preset: Preset, *, name: str) -> Preset:
    """Train a model's preset on a selection of shell-tool tasks."""
    return replace(
        preset,
        name=name,
        tasks_input="required",
        recipe=_task_recipe(preset.recipe, IMAGE_SANDBOX_DEPLOYMENT, _SHELL_TOOL_RECIPE, max_turns=TOOL_TURNS),
        gaps=tuple(gap for gap in preset.gaps if gap not in (NO_AGENTIC_TASKS, NO_IMAGE_SANDBOX)),
    )
