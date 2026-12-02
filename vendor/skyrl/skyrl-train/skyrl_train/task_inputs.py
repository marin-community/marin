"""Task and preference inputs shared by dataset loading and rollout requests."""

from dataclasses import dataclass
from typing import Any

from finestore.rl.strata import TaskEvaluationIdentity

from rolloutengine.harness.assistant_prefix import ASSISTANT_PREFIX_HARNESS, assistant_prefix_prompt
from rolloutengine.harness.shell import task_prompt
from rolloutengine.models import Prompt, TaskRolloutSpec
from skyrl_gym.rollout_specs import is_shell_harness, shell_harness
from skyrl_gym.task_records import episode_prompt
from taskcompendium.runtime.shell import resolve_shell_tool

from skyrl_train.inference_engines.base import ConversationType
from skyrl_train.rollouts.group_grader import GroupGraderSpec


@dataclass(frozen=True)
class TrajectoryMetadata:
    uid: str
    metric_class: str
    data_source: str | None = None
    teacher_route: str | None = None
    metric_tags: tuple[str, ...] = ()
    task_id: str | None = None
    subset_id: str | None = None
    evaluation_identity: TaskEvaluationIdentity | None = None


@dataclass(frozen=True)
class TaskInput:
    spec: TaskRolloutSpec
    metadata: TrajectoryMetadata
    group_grader: GroupGraderSpec | None = None


@dataclass(frozen=True)
class PreferenceInput:
    prompt: ConversationType | list[int]
    preference: dict[str, Any]
    metadata: TrajectoryMetadata


@dataclass(frozen=True)
class PromptEvidence:
    """One row's prompt messages with the options (advertised tools) they were sent with."""

    messages: ConversationType
    options: dict[str, Any]


def public_prompt(spec: TaskRolloutSpec) -> Prompt:
    """The task's public prompt: its messages and advertised tools and options."""
    if spec.harness == ASSISTANT_PREFIX_HARNESS:
        return assistant_prefix_prompt(spec.task)
    if not is_shell_harness(spec.harness):
        return episode_prompt(spec.task)
    tool = resolve_shell_tool(spec.task, shell_harness(spec.harness).shell_tool)
    return task_prompt(spec.task, tool, ())


def task_messages(spec: TaskRolloutSpec) -> ConversationType:
    return list(public_prompt(spec).messages)
