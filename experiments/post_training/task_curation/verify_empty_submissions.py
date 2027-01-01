# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a lowered task's verifier with no agent.

The verifier-liveness phase of the no-oracle procedure grades an empty submission
in each task's declared grader environment: a fresh machine for sandbox graders,
the task machine itself for ``AgentMachine`` placements, prepared with
rolloutengine's machine preparation. No agent solution is executed.

A qualifying rejection requires exit code zero, reward below one, and a positive
structured executed-test count in the grader result. Numeric reward files without
test execution evidence report ``unverified_execution``. The published runtime
shape and grader environment are used without lock substitution.

Run it with an explicit Shellbox deployment::

    uv run python -m experiments.post_training.task_curation.verify_empty_submissions \
        --deployment /path/to/shellbox.json \
        --lowered /path/to/lowered-tasks.parquet \
        --manifest /path/to/manifest.json \
        --output /path/to/liveness.jsonl \
        --sample-per-base 20 \
        --network deny

Qualification denies machine network by default. Pass ``--network setup-only``
to qualify in-place graders under Big Mochi's setup policy, or ``--network allow``
to reproduce a forced-network run.

"""

import argparse
import asyncio
import json
import logging
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path

import pyarrow.parquet as pq
from rolloutengine.machines import prepare_machine
from rolloutengine.validation import agent_verifier_capabilities
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import DEFAULT_MACHINE_WORKDIR, MachineSpec, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from shellbox.users import without_user
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import EnvironmentRequirements, TaskSpec, grader_environment, grades_in_agent_machine
from taskcompendium.runtime.grading import grade_empty_in_agent_machine, grade_empty_in_sandbox

from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec, MachineShape

logger = logging.getLogger(__name__)

PREPARATION_TIMEOUT = 7200.0
"""Budget for image builds, machine startup, resource staging and task setup."""

UNKNOWN_BASE = "<unknown>"
"""The base bucket for tasks whose rebuild manifest names no base."""


class QualificationNetwork(StrEnum):
    """Network access during an empty-submission check."""

    DENY = NetworkPolicy.DENY
    ALLOW = NetworkPolicy.ALLOW
    SETUP_ONLY = "setup-only"


class LivenessOutcome(StrEnum):
    """Why one sampled verifier run qualified or did not."""

    INFRA_ERROR = "infra_error"
    TIMEOUT = "timeout"
    VERIFIER_ERROR = "verifier_error"
    MISSING_REWARD = "missing_reward"
    UNVERIFIED_EXECUTION = "unverified_execution"
    NEGATIVE_VERDICT = "negative_verdict"
    POSITIVE_REWARD = "positive_reward"


DETAIL_LIMIT = 500
"""Characters of a provider error kept for a report; the rest is truncation noise."""


@dataclass(frozen=True)
class LivenessResult:
    task_id: str
    base: str
    outcome: LivenessOutcome
    exit_code: int | None
    reward: float | None
    detail: str = ""
    tests_executed: int = 0

    @property
    def passed(self) -> bool:
        return self.outcome == LivenessOutcome.NEGATIVE_VERDICT


def load_specs(path: Path) -> dict[str, LoweredSpec]:
    """Each lowered task envelope in a published cohort parquet, validated at load."""
    specs = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["path", LOWERED_TASK_SPEC_COLUMN]):
        columns = batch.to_pydict()
        for task_id, spec in zip(columns["path"], columns[LOWERED_TASK_SPEC_COLUMN], strict=True):
            specs[task_id] = LoweredSpec.from_document(json.loads(spec))
    return specs


def manifest_bases(path: Path) -> dict[str, str]:
    """Each rebuilt task's base reference from a rebuild manifest."""
    manifest = json.loads(path.read_text())
    return {row["task_id"]: row["base_ref"] for row in manifest["tasks"] if row.get("status", "").startswith("rebuilt")}


def sample_by_base(specs: dict[str, LoweredSpec], bases: dict[str, str], per_base: int, seed: int = 0) -> list[str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for task_id in sorted(specs):
        grouped[bases.get(task_id, UNKNOWN_BASE)].append(task_id)
    rng = random.Random(seed)
    chosen: list[str] = []
    for base in sorted(grouped):
        chosen.extend(rng.sample(grouped[base], min(per_base, len(grouped[base]))))
    return chosen


def _qualification_runtime(shape: MachineShape, network: NetworkPolicy) -> MachineRuntimeSpec:
    return MachineRuntimeSpec(
        network=network,
        cpus=shape.cpus,
        memory_mb=shape.memory_mb,
        storage_mb=shape.storage_mb,
        gpus=shape.gpus,
        startup_timeout=PREPARATION_TIMEOUT,
        cleanup_timeout=PREPARATION_TIMEOUT,
    )


def _liveness_request(
    requirements: EnvironmentRequirements,
    shape: MachineShape,
    network: NetworkPolicy,
) -> MachineSpec:
    # Apply the run's requested policy and published shape after resolving the grader requirements.
    base_request = machine_spec(requirements, package_workspace=DEFAULT_MACHINE_WORKDIR)
    return replace(
        base_request,
        network=network,
        cpus=shape.cpus,
        memory_mb=shape.memory_mb,
        storage_mb=shape.storage_mb,
        startup_timeout=PREPARATION_TIMEOUT,
    )


async def _grade_empty_in_agent_machine(
    task: TaskSpec, shape: MachineShape, machines: ShellboxContext, network: NetworkPolicy
) -> GradeResult:
    """Prepare the task machine with the rollout runtime and grade the empty workspace."""
    # The rollout engine installs only the task and worker resources on the task machine;
    # verifier resources are staged under /tests at grading time. Uploading them here would
    # overwrite a task file that shares their path before setup runs.
    resources = (*task.resources.all, *task.resources.worker)
    runtime = _qualification_runtime(shape, network)
    async with prepare_machine(
        task.environment_requirements,
        resources,
        machines,
        runtime,
        cleanup_timeout=PREPARATION_TIMEOUT,
        required_capabilities=agent_verifier_capabilities(task),
    ) as machine:
        # The execution user is the agent's; a rollout grades as the machine's default user.
        return await grade_empty_in_agent_machine(task, without_user(machine), timeout=None)


async def run_one(
    spec: LoweredSpec,
    base: str,
    machines: ShellboxContext,
    *,
    network: QualificationNetwork = QualificationNetwork.DENY,
) -> LivenessResult:
    """Grade an empty submission in the declared grader environment (or set-up task machine for AgentMachine)."""
    task = spec.task
    in_agent_machine = grades_in_agent_machine(task.grader)
    if in_agent_machine:
        requirements = task.environment_requirements
        shape = spec.task_machine
    else:
        requirements = grader_environment(task.grader)
        if requirements is None:
            return LivenessResult(
                task.id, base, LivenessOutcome.INFRA_ERROR, None, None, "Grader declares no sandbox environment"
            )
        shape = spec.verifier_machine
    if shape.gpus:
        return LivenessResult(
            task.id, base, LivenessOutcome.INFRA_ERROR, None, None, "CPU qualification cannot provision GPUs"
        )
    runtime_network = NetworkPolicy.DENY if network == QualificationNetwork.SETUP_ONLY else NetworkPolicy(network)
    if (
        network == QualificationNetwork.SETUP_ONLY
        and in_agent_machine
        and requirements.setup_commands
        and requirements.network is not NetworkPolicy.DENY
        and (requirements.required_backend is None or requirements.offline_after_setup)
    ):
        runtime_network = NetworkPolicy.ALLOW
        setup = EnvironmentRequirements.model_validate(
            {**dict(requirements), "network": runtime_network, "offline_after_setup": True}
        )
        task = task.model_copy(update={"environment_requirements": setup})
    try:
        if in_agent_machine:
            outcome: GradeResult = await _grade_empty_in_agent_machine(task, shape, machines, runtime_network)
        else:
            request = _liveness_request(requirements, shape, runtime_network)
            outcome = await grade_empty_in_sandbox(task, machines, request, timeout=None)
    except TimeoutError as error:
        return LivenessResult(task.id, base, LivenessOutcome.TIMEOUT, None, None, str(error))
    except Exception as error:
        logger.exception("liveness grading failed for %s", task.id)
        return LivenessResult(
            task.id,
            base,
            LivenessOutcome.INFRA_ERROR,
            None,
            None,
            f"{type(error).__name__}: {error}"[:DETAIL_LIMIT],
        )
    return classify_result(task.id, base, outcome)


def classify_result(task_id: str, base: str, result: GradeResult) -> LivenessResult:
    """Require a completed verifier and a structured executed-test count before qualification."""
    exit_code = result.diagnostics.get("exit_code")
    detail = (result.error or json.dumps(result.diagnostics, default=str))[-1500:]
    tests_executed = (result.detail or {}).get("total", 0)
    if not isinstance(tests_executed, int) or tests_executed < 0:
        tests_executed = 0
    if result.status is not Outcome.GRADED or exit_code != 0:
        outcome = LivenessOutcome.VERIFIER_ERROR
    elif result.reward is None:
        outcome = LivenessOutcome.MISSING_REWARD
    elif tests_executed == 0:
        outcome = LivenessOutcome.UNVERIFIED_EXECUTION
    else:
        outcome = LivenessOutcome.NEGATIVE_VERDICT if result.reward < 1.0 else LivenessOutcome.POSITIVE_REWARD
    return LivenessResult(task_id, base, outcome, exit_code, result.reward, detail, tests_executed)


async def run(
    specs: dict[str, LoweredSpec],
    bases: dict[str, str],
    task_ids: list[str],
    output: Path,
    deployment: ShellboxConfig,
    *,
    network: QualificationNetwork = QualificationNetwork.DENY,
) -> None:
    async with deployment.context() as machines:
        with output.open("a") as handle:
            for index, task_id in enumerate(task_ids, start=1):
                result = await run_one(specs[task_id], bases.get(task_id, UNKNOWN_BASE), machines, network=network)
                handle.write(json.dumps(asdict(result)) + "\n")
                handle.flush()
                print(f"[{index}/{len(task_ids)}] {task_id}: {result.outcome}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="Shellbox deployment JSON")
    parser.add_argument("--lowered", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="rebuild manifest naming each task's base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-per-base", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="cap the sample for a pilot run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--network",
        type=QualificationNetwork,
        choices=list(QualificationNetwork),
        default=QualificationNetwork.DENY,
        help="network access during qualification (default: deny)",
    )
    args = parser.parse_args()
    deployment = ShellboxConfig.model_validate_json(args.deployment.read_text())
    specs = load_specs(args.lowered)
    if args.manifest is not None:
        bases = manifest_bases(args.manifest)
    else:
        # A published cohort carries each task's own base in its spec.
        bases = {task_id: str(spec.task.environment_requirements.docker_image) for task_id, spec in specs.items()}
    task_ids = sample_by_base(specs, bases, args.sample_per_base, args.seed)
    if args.limit:
        task_ids = task_ids[: args.limit]
    print(f"sampled {len(task_ids)} of {len(specs)} tasks", flush=True)
    asyncio.run(run(specs, bases, task_ids, args.output, deployment, network=args.network))


if __name__ == "__main__":
    main()
