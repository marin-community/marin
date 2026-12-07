# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task lowering the repaired-pin control stage consumes.

Mirrors the long-loop lowering line, adapted onto this branch's libs:

- ``canonical_task_spec`` from long-loop-prototype SHA ``cc765dfb47``
  (vendor/skyrl/skyrl-train/skyrl_train/dataset/tasks.py), copied verbatim.
- ``bind_runtime`` from the campaign lane's validated row lowering (the
  semantics the repair lane's proof machinery executed), with its integrity
  check.
- ``require_integrity_contract`` from that line's runtime integrity checker,
  copied verbatim; no landed revision carries it yet, so this module carries
  it until the long-loop line lands.

When the long-loop line rebases onto this branch, its landing supersedes the
duplicates and this module can shrink to a re-export or be dropped.
"""

import json
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any

from rolloutengine.models import MachineRuntimeSpec, TaskRolloutSpec
from skyrl_gym.rollout_specs import rollout_spec
from skyrl_train.dataset.tasks import ASSISTANT_PREFIX_HARNESS, grades_with_judge, task_machine_reason
from taskcompendium.integrity import (
    MultiSweDeliveryContract,
    RootDeliveryContract,
    SharedIntegrityContract,
    SourceSharedRunner,
)
from taskcompendium.models import NoGrader, ScriptGrader, TaskResource, TaskSpec, TextMessage, VerifyitGrader
from taskcompendium.runtime.resources import resource_bytes

SHARED_PACKAGE_CONTROLLER = "environment/taskcompendium-shared/control.py"
SHARED_PACKAGE_SOURCE_RUNNER = "environment/taskcompendium-shared/shared_pytest.py"


def _digests(resources: Sequence[TaskResource]) -> set[tuple[str, int]]:
    return {
        (sha256(resource_bytes(resource)).hexdigest(), 0o644 if resource.mode is None else int(resource.mode, 8))
        for resource in resources
    }


def require_integrity_contract(task: TaskSpec) -> None:
    """Raise unless the consumer can honor ``task.integrity_contract`` exactly as declared."""
    contract = task.integrity_contract
    if contract is None:
        return
    if isinstance(contract, SharedIntegrityContract):
        require_harbor_shared_package(task, contract)
        return
    if contract.agent_user is not None:
        raise NotImplementedError(
            f"Task {task.id} demotes its actor to {contract.agent_user!r}; the consumer keeps the image user"
        )
    grader = task.grader
    if not isinstance(grader, ScriptGrader) or not grader.collect or not grader.artifacts:
        raise ValueError(
            f"Task {task.id} declares {contract.id} but its grader lacks the trusted collect and artifact delivery"
        )
    if contract.undeclared_deadline != (grader.timeout is None):
        raise ValueError(f"Task {task.id} grader deadline disagrees with its {contract.id} contract")
    actor = {digest for digest, _ in _digests(task.resources.all + task.resources.worker)}
    verifier = _digests(task.resources.verifier)
    if isinstance(contract, RootDeliveryContract):
        declared = {(file.sha256, file.mode) for file in contract.verifier_files}
        missing = declared - verifier
    else:
        assert isinstance(contract, MultiSweDeliveryContract)
        declared = {(contract.archive_sha256, mode) for digest, mode in verifier if digest == contract.archive_sha256}
        missing = set() if declared else {(contract.archive_sha256, 0)}
    if missing:
        raise ValueError(
            f"Task {task.id} {contract.id} contract pins {len(missing)} verifier file(s) its private "
            "verifier resources do not carry with the pinned content and mode"
        )
    leaked = {digest for digest, _ in declared} & actor
    if leaked:
        raise ValueError(
            f"Task {task.id} exposes {len(leaked)} contract-delivered verifier file(s) in actor-visible resources"
        )


def require_harbor_shared_package(task: TaskSpec, contract: SharedIntegrityContract) -> None:
    """Raise unless Harbor grades ``task`` with a package that carries ``contract`` and its pinned controller."""
    if not (
        isinstance(task.grader, NoGrader) and "harbor" in task.tags and isinstance(contract.native, SourceSharedRunner)
    ):
        raise NotImplementedError(
            f"Task {task.id} declares a {contract.id} v{contract.version} integrity contract; the consumer "
            "runtime enforces shared grading protections only through a Harbor-graded shared-source package"
        )
    package = {resource.path for resource in task.resources.verifier}
    for path in (contract.native.controller_path, contract.native.runner_path):
        if path not in package:
            raise ValueError(f"Task {task.id}'s shared package lacks {path}")
    extra = {
        resource.path
        for resource in task.resources.verifier
        if resource.path.startswith("environment/taskcompendium-shared/")
        and resource.path not in {contract.native.controller_path, contract.native.runner_path}
    }
    if extra:
        raise ValueError(f"Task {task.id}'s shared package carries unexpected shared-runtime files: {sorted(extra)[:4]}")


def bind_runtime(row: dict, environment: dict) -> dict:
    """Lower the unchanged task through the native adapter, retaining published sizing."""
    task = TaskSpec.model_validate_json(row["task_spec"])
    require_integrity_contract(task)
    settings = {
        **environment,
        "harness_by_dataset": dict(environment["harness_by_dataset"]),
        "task_machine_by_dataset": dict(environment["task_machine_by_dataset"]),
        "verifier_machine_by_dataset": dict(environment.get("verifier_machine_by_dataset", {})),
    }
    dataset = task.source.dataset
    runtime = json.loads(row["runtime"]) if isinstance(row.get("runtime"), str) else row.get("runtime", {})
    # Only the original Harbor package importer delegates grading via NoGrader.
    # A scheduler's agentic route does not turn native TaskSpecs into packages.
    if "harbor" in task.tags and isinstance(task.grader, NoGrader):
        settings["harness_by_dataset"][task.source.dataset] = "harbor_trial"
    if runtime.get("task_machine") is not None:
        # The native recipe's image-machine template selects Daytona and its network
        # policy; the published cohort supplies the actor's exact numeric resources.
        # A dataset placed on its own machine template (per-task images on LOCAL) keeps that backend.
        settings["task_machine_by_dataset"][dataset] = {
            **environment["task_machine_by_dataset"].get(dataset, environment["image_verifier"]),
            **{key: value for key, value in runtime["task_machine"].items() if value is not None},
        }
    if runtime.get("verifier_machine") is not None:
        shape = {key: value for key, value in runtime["verifier_machine"].items() if value is not None}
        for field in ("image_verifier", "package_verifier"):
            settings[field] = {**environment[field], **shape}
        if dataset in settings["verifier_machine_by_dataset"]:
            settings["verifier_machine_by_dataset"][dataset] = {
                **settings["verifier_machine_by_dataset"][dataset],
                **shape,
            }
    # Native lowering applies the TaskSpec's declared allocation minima and
    # deadlines. Overlaying shapes afterward would erase those requirements.
    lowered = canonical_task_spec(task, settings)
    return {**row, "task_rollout_spec": lowered.model_dump_json()}


def canonical_task_spec(task: TaskSpec, config: Mapping[str, Any]) -> TaskRolloutSpec:
    """Bind the configured harness and machines to a canonical task without allocating them."""
    final_event = task.context.events[-1]
    # Only the assistant-prefix harness keeps an unfinished assistant message last.
    continues_assistant = isinstance(final_event, TextMessage) and final_event.role == "assistant"
    harness = (
        ASSISTANT_PREFIX_HARNESS
        if continues_assistant
        else config["harness_by_dataset"].get(task.source.dataset, config["default_harness"])
    )
    session = {**config["session"], "task_session": harness}
    if task.source.dataset in config["max_turns_by_dataset"]:
        session["max_turns"] = config["max_turns_by_dataset"][task.source.dataset]
    machine = config["task_machine_by_dataset"].get(task.source.dataset)
    if machine is None:
        # A dataset mixing shell-simulator and Linux tasks binds machines by command semantics. The binding has
        # no default-config entry, so it appears in a native configuration only when a launch sets it.
        by_semantics = config.get("task_machine_by_command_semantics", {})
        machine = by_semantics.get(task.environment_requirements.command_semantics)
    task_machine = (
        MachineRuntimeSpec.model_validate(machine)
        if machine is not None and task_machine_reason(task) is not None
        else None
    )
    verifier = None
    grader = task.grader
    if (
        isinstance(grader, ScriptGrader | VerifyitGrader)
        and grader.environment is not None
        and not (isinstance(grader, VerifyitGrader) and grades_with_judge(grader))
    ):
        machine = config["image_verifier"] if grader.environment.docker_image is not None else config["package_verifier"]
        verifier = MachineRuntimeSpec.model_validate(machine)
    return rollout_spec(task, session, task_machine=task_machine, verifier_machine=verifier)
