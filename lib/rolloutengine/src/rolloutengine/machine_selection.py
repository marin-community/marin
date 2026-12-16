# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind task and grader declarations to their deployment's machine profiles."""

from collections.abc import Mapping
from typing import Any

from shellbox.machine import CommandSemantics
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.models import TaskSpec, grader_environment, grades_with_judge

from rolloutengine.validation import task_machine_reason


def task_machine_settings(
    config: Mapping[str, Any], task: TaskSpec, family_machine: Mapping[str, Any] | None = None
) -> MachineRuntimeSpec | None:
    """The actor's machine settings: a declared backend's template or the default, then the family's settings."""
    if task_machine_reason(task) is None:
        return None
    required = task.environment_requirements.required_backend
    if required is not None:
        settings = _declared_backend_settings(config, required)
    else:
        settings = dict(config["task_machine"])
        if task.environment_requirements.command_semantics is CommandSemantics.LINUX_PROCESS:
            settings = _filled_resource_defaults(settings, config.get("linux_task_resources", {}))
    return MachineRuntimeSpec.model_validate({**settings, **(family_machine or {})})


def verifier_machine_settings(config: Mapping[str, Any], task: TaskSpec) -> MachineRuntimeSpec | None:
    """The verifier's machine settings, overridden when the grader declares a backend."""
    grader_build = grader_environment(task.grader)
    if grader_build is None or grades_with_judge(task.grader):
        return None
    # The verifier's backend comes from the grader's own declaration, not the actor's.
    if grader_build.required_backend is not None:
        return MachineRuntimeSpec.model_validate(_declared_backend_settings(config, grader_build.required_backend))
    settings = dict(config["verifier_machine"])
    if grader_build.docker_image is not None or grader_build.docker_build is not None:
        settings = _filled_resource_defaults(settings, config["image_verifier_resources"])
    return MachineRuntimeSpec.model_validate(settings)


def _filled_resource_defaults(settings: dict[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    """Fill each unset resource size from a template's default."""
    for field, size in defaults.items():
        if settings[field] is None:
            settings[field] = size
    return settings


def _declared_backend_settings(config: Mapping[str, Any], backend: str) -> dict[str, Any]:
    """The machine settings a declared backend pins, refusing an unknown template."""
    machine = config.get("task_machine_by_backend", {}).get(backend)
    if machine is None:
        raise ValueError(f"No task_machine_by_backend template serves the required {backend} backend")
    return dict(machine)
