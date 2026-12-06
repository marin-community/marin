"""Task and preference inputs shared by dataset loading and rollout requests."""

from dataclasses import dataclass
from typing import Any

from finestore.rl.rollouts import TaskInputRow
from rltypes.rollouts import chat_messages_to_wire
from finestore.rl.strata import TaskEvaluationIdentity

from rolloutengine.harness.assistant_prefix import ASSISTANT_PREFIX_HARNESS, assistant_prefix_prompt
from rolloutengine.harness.shell import task_prompt
from rolloutengine.models import TaskRolloutSpec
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
    input_row: TaskInputRow | None = None


@dataclass(frozen=True)
class PreferenceInput:
    prompt: ConversationType | list[int]
    preference: dict[str, Any]
    metadata: TrajectoryMetadata


def task_messages(spec: TaskRolloutSpec) -> ConversationType:
    if spec.harness == ASSISTANT_PREFIX_HARNESS:
        return chat_messages_to_wire(assistant_prefix_prompt(spec.task).messages)
    if not is_shell_harness(spec.harness):
        return chat_messages_to_wire(episode_prompt(spec.task).messages)
    tool = resolve_shell_tool(spec.task, shell_harness(spec.harness).shell_tool)
    return chat_messages_to_wire(task_prompt(spec.task, tool, ()).messages)
