"""Derive a launch's task-session runtime from the specs of its selected tasks."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import pyarrow.parquet as pq
from marinskyrl.runtime_options import RemoteJudgeSettings
from marinskyrl.task_sources import DirectoryDataSource, data_source
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account
from shellbox.machine import Backend
from taskcompendium.models import TaskSpec, judge_spec

TASK_SPEC_COLUMN = "task_spec"
REMOTE_JUDGE_SESSION = "remote_judge"
FACTORY_ORDER = ("shellsim", "daytona", "docker", "local")

# The standard judge for a source whose own judge is not servable is Together
# GLM-5.3-Flash. experiments/evaluation/judge_config.py records the same
# endpoint and credential for Marin's evaluation launches; the launcher cannot
# import that module, so this table is the launcher's single source.
STANDARD_JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_BASE_URL = "https://api.together.ai/v1"
TOGETHER_API_KEY_ENV = "TOGETHER_API_KEY"

JUDGE_ENDPOINTS: Mapping[str, RemoteJudgeSettings] = MappingProxyType(
    {
        STANDARD_JUDGE_MODEL: RemoteJudgeSettings(base_url=TOGETHER_BASE_URL, api_key_env=TOGETHER_API_KEY_ENV),
    }
)

TRAINING_DAYTONA_ENV = ACCOUNT_KEY_ENVS[Account.RL]
EVALUATION_DAYTONA_ENV = ACCOUNT_KEY_ENVS[Account.EVAL]
AGENTIC_SESSION_TURNS = 128
SINGLE_TURN = 1
# A judged grader, a hosted machine and an image name themselves in a spec, so a
# row without these markers cannot raise the session requirements above theirs.
_REQUIREMENT_MARKERS = ("judge", "daytona", "docker")


class SessionRole(StrEnum):
    """Which session a selected task file feeds."""

    TRAINING = "training"
    EVALUATION = "evaluation"


@dataclass(frozen=True)
class TaskRequirements:
    """What the selected task specs require of the rollout and evaluation sessions."""

    judge_models: frozenset[str] = frozenset()
    training_machines: bool = False
    evaluation_machines: bool = False
    max_turns: int = SINGLE_TURN
    declared_turns: int | None = None


def task_files(inputs: Mapping[str, Any]) -> Iterator[tuple[SessionRole, DirectoryDataSource]]:
    """Yield each selected task file with the session it feeds."""
    groups = (
        ("train_data", SessionRole.TRAINING),
        ("validation_data", SessionRole.EVALUATION),
    )
    for name, role in groups:
        for entry in inputs.get(name) or ():
            source = data_source(entry)
            if isinstance(source, DirectoryDataSource):
                yield role, source
    for sources in (inputs.get("evaluation_data") or {}).values():
        for entry in sources:
            source = data_source(entry)
            if isinstance(source, DirectoryDataSource):
                yield SessionRole.EVALUATION, source


def _selected_tasks(source: DirectoryDataSource) -> Iterator[TaskSpec]:
    """Yield the specs of one selected task file that declare a derived requirement."""
    filesystem, path = filesystem_for(prefix_join(source.uri, source.relative_path))
    with filesystem.open(path, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        if TASK_SPEC_COLUMN not in parquet.schema_arrow.names:
            return
        for batch in parquet.iter_batches(columns=[TASK_SPEC_COLUMN]):
            for document in batch.column(0).to_pylist():
                if any(marker in document for marker in _REQUIREMENT_MARKERS):
                    yield TaskSpec.model_validate_json(document)


def _needs_machine(task: TaskSpec) -> bool:
    """Whether the task needs a hosted machine rather than the shell simulator."""
    requirements = task.environment_requirements
    return bool(
        requirements.required_backend is Backend.DAYTONA
        or requirements.docker_image
        or requirements.docker_build
        or task.interaction_tools
        or task.tool_bindings
    )


def _turn_budget(task: TaskSpec) -> int:
    """Return the turns the task declares, or the allowance its environment implies."""
    if task.max_turns is not None:
        return task.max_turns
    return AGENTIC_SESSION_TURNS if _needs_machine(task) else SINGLE_TURN


def read_task_requirements(inputs: Mapping[str, Any]) -> TaskRequirements:
    """Read the selected task files' declared graders, environments and turn budgets.

    Sources are the ones the launch already names, so this adds no input: each
    row carries its TaskSpec, whose grader names a judge model, whose
    environment names the backend it needs, and whose turn budget bounds its
    conversation. Turn budgets and machine needs count for every selected file,
    so an evaluation-only requirement still reaches the session.
    """
    judge_models: set[str] = set()
    training_machines = evaluation_machines = False
    max_turns = SINGLE_TURN
    declared_turns: int | None = None
    for role, source in task_files(inputs):
        for task in _selected_tasks(source):
            judge = judge_spec(task.grader)
            if judge is not None:
                model = judge.model.strip()
                if not model:
                    raise ValueError(
                        "A judge-graded task declares no JudgeSpec.model; name the served judge in its source spec"
                    )
                judge_models.add(model)
            needs_machine = _needs_machine(task)
            if role is SessionRole.EVALUATION:
                evaluation_machines = evaluation_machines or needs_machine
            else:
                training_machines = training_machines or needs_machine
            max_turns = max(max_turns, _turn_budget(task))
            if task.max_turns is not None:
                declared_turns = max(declared_turns or 0, task.max_turns)
    return TaskRequirements(
        judge_models=frozenset(judge_models),
        training_machines=training_machines,
        evaluation_machines=evaluation_machines,
        max_turns=max_turns,
        declared_turns=declared_turns,
    )


def _judge_endpoint(requirements: TaskRequirements) -> RemoteJudgeSettings | None:
    """Resolve the one judge endpoint every judge-graded source needs."""
    if not requirements.judge_models:
        return None
    unserved = sorted(set(requirements.judge_models) - set(JUDGE_ENDPOINTS))
    if unserved:
        raise ValueError(
            f"Judge model {unserved[0]!r} has no served endpoint; declare it in JUDGE_ENDPOINTS "
            "or point the source's grader at a served judge"
        )
    endpoints = {JUDGE_ENDPOINTS[model] for model in requirements.judge_models}
    if len(endpoints) != 1:
        raise ValueError(
            "The selected tasks need several judge endpoints "
            f"({', '.join(sorted(requirements.judge_models))}); one remote_judge session cannot serve them"
        )
    return endpoints.pop()


def _enabled_order(sessions: Mapping[str, Any]) -> list[str]:
    """Return the configured backend order with the hosted machine backend enabled."""
    configured = sessions.get("factory_order")
    order = list(FACTORY_ORDER if configured is None else configured)
    if not any(str(backend) == Backend.DAYTONA.value for backend in order):
        position = order.index(Backend.SHELLSIM.value) + 1 if Backend.SHELLSIM.value in order else len(order)
        order.insert(position, Backend.DAYTONA.value)
    return [str(backend) for backend in order]


def _apply_judge_session(sessions: dict[str, Any], requirements: TaskRequirements) -> None:
    """Set the judge endpoint, or reject one the sources cannot use."""
    judge = _judge_endpoint(requirements)
    if judge is None:
        return
    explicit = sessions.get(REMOTE_JUDGE_SESSION)
    if explicit is None:
        sessions[REMOTE_JUDGE_SESSION] = {"base_url": judge.base_url, "api_key_env": judge.api_key_env}
    elif (explicit.get("base_url"), explicit.get("api_key_env")) != (judge.base_url, judge.api_key_env):
        raise ValueError(
            f"environment.task_sessions.remote_judge must be {{base_url: {judge.base_url}, "
            f"api_key_env: {judge.api_key_env}}} for the selected judge-graded sources"
        )


def _apply_training_machines(sessions: dict[str, Any]) -> None:
    """Enable the hosted machine backend for rollouts on the RL account."""
    sessions["factory_order"] = _enabled_order(sessions)
    training = sessions.setdefault("daytona", {})
    training.setdefault("api_key_env", TRAINING_DAYTONA_ENV)
    if training["api_key_env"] != TRAINING_DAYTONA_ENV:
        raise ValueError(
            "environment.task_sessions.daytona.api_key_env must be "
            f"{TRAINING_DAYTONA_ENV} for the selected training sources' machines"
        )


def _apply_evaluation_machines(sessions: dict[str, Any]) -> None:
    """Enable the hosted machine backend for evaluation sessions on the evaluation account."""
    sessions["factory_order"] = _enabled_order(sessions)
    evaluation = sessions.setdefault("evaluation_backend_options", {}).setdefault("daytona", {})
    evaluation.setdefault("api_key_env", EVALUATION_DAYTONA_ENV)
    if evaluation["api_key_env"] != EVALUATION_DAYTONA_ENV:
        raise ValueError(
            "environment.task_sessions.evaluation_backend_options.daytona.api_key_env must be "
            f"{EVALUATION_DAYTONA_ENV} for the selected evaluation sources' machines"
        )


def _apply_turn_budget(sessions: dict[str, Any], requirements: TaskRequirements) -> None:
    """Set the session turn budget the sources imply.

    A declared budget is a floor: a larger explicit value stands and a smaller
    one fails. The composed one-turn default is replaced, because a single turn
    cannot express a machine-running source's allowance.
    """
    session = sessions.setdefault("task_spec", {}).setdefault("session", {})
    explicit_turns = session.get("max_turns")
    floor = requirements.declared_turns or SINGLE_TURN
    if explicit_turns not in (None, SINGLE_TURN) and explicit_turns < floor:
        raise ValueError(
            f"environment.task_sessions.task_spec.session.max_turns={explicit_turns} is below the "
            f"{floor} turns the selected sources declare"
        )
    if explicit_turns in (None, SINGLE_TURN):
        session["max_turns"] = requirements.max_turns
    else:
        session["max_turns"] = max(explicit_turns, floor)


def apply_task_requirements(sessions: dict[str, Any], requirements: TaskRequirements) -> None:
    """Merge the derived requirements into environment.task_sessions in place.

    The sources decide which judge endpoint and Daytona credentials the run
    needs, so a disagreeing explicit value fails instead of being overridden.
    """
    _apply_judge_session(sessions, requirements)
    if requirements.training_machines:
        _apply_training_machines(sessions)
    if requirements.evaluation_machines:
        _apply_evaluation_machines(sessions)
    _apply_turn_budget(sessions, requirements)
