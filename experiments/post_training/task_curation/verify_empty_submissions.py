# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a lowered task's verifier in its real sandbox, with no agent.

The verifier-liveness phase of the no-oracle procedure grades an empty submission
in each task's declared environment. Lock-based graders run locally; other
graders use a sandbox. No agent solution is executed.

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
        --sample-per-base 20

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
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import DEFAULT_MACHINE_WORKDIR, Command, Machine, MachineSpec, NetworkPolicy
from shellbox.requirements import machine_spec
from shellbox.users import setup_user
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AgentMachine,
    ConversationTrace,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_environment,
)
from taskcompendium.runtime.environment import setup_commands
from taskcompendium.runtime.grading import (
    GradingAttempt,
    grade_empty_in_sandbox,
    grade_in_agent_machine,
    required_verifier_capabilities,
)
from taskcompendium.runtime.staging import resource_files, write_archive

from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec

logger = logging.getLogger(__name__)

VERIFIER_TIMEOUT = 900.0

UNKNOWN_BASE = "<unknown>"
"""The base bucket for tasks whose rebuild manifest names no base."""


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

_SETUP_ARCHIVE = "/tmp/taskcompendium-setup.tar"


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


def _is_agent_machine_grader(task: TaskSpec) -> bool:
    return isinstance(task.grader, (ScriptGrader, VerifyitGrader)) and isinstance(task.grader.placement, AgentMachine)


async def _prepare_agent_machine(task: TaskSpec, machine: Machine, request: MachineSpec) -> str | None:
    """Stage task resources and run setup commands; return an error string if setup fails."""
    user = setup_user(request)
    staged = resource_files(task.resources.all + task.resources.worker, "")
    if staged:
        with TemporaryDirectory(prefix="taskcompendium-setup-") as directory:
            archive_path = Path(directory) / "setup.tar"
            write_archive(archive_path, staged, [])
            await machine.upload(archive_path, _SETUP_ARCHIVE)
        for argv, label in (
            (("tar", "-xf", _SETUP_ARCHIVE, "-C", "/"), "unpack task resources"),
            (("rm", "-f", _SETUP_ARCHIVE), "remove setup archive"),
        ):
            outcome = await machine.run(Command(argv, cwd="/", timeout=VERIFIER_TIMEOUT, user=user))
            if outcome.exit_code != 0:
                return f"Could not {label} (exit {outcome.exit_code}): {outcome.stderr}"[:DETAIL_LIMIT]
    for command in setup_commands(task.environment_requirements, request, timeout=VERIFIER_TIMEOUT):
        outcome = await machine.run(command)
        if outcome.exit_code != 0:
            return f"Setup command failed (exit {outcome.exit_code}): {outcome.stderr}"[:DETAIL_LIMIT]
    return None


async def run_one(spec: LoweredSpec, base: str, machines: ShellboxContext) -> LivenessResult:
    """Grade an empty submission in the declared grader environment (or set-up task machine for AgentMachine)."""
    task = spec.task
    if _is_agent_machine_grader(task):
        shape = spec.task_machine
        if shape.gpus:
            return LivenessResult(
                task.id, base, LivenessOutcome.INFRA_ERROR, None, None, "CPU qualification cannot provision GPUs"
            )
        base_request = machine_spec(task.environment_requirements, package_workspace=DEFAULT_MACHINE_WORKDIR)
        request = replace(
            base_request,
            capabilities=base_request.capabilities | required_verifier_capabilities(task),
            network=NetworkPolicy.ALLOW,
            cpus=shape.cpus,
            memory_mb=shape.memory_mb,
            storage_mb=shape.storage_mb,
            startup_timeout=VERIFIER_TIMEOUT,
        )
        try:
            async with machines.allocate_machine(request) as machine:
                setup_error = await _prepare_agent_machine(task, machine, request)
                if setup_error is not None:
                    return LivenessResult(task.id, base, LivenessOutcome.INFRA_ERROR, None, None, setup_error)
                attempt = GradingAttempt(
                    ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content="")))
                )
                result = await grade_in_agent_machine(task, attempt, machine, timeout=VERIFIER_TIMEOUT)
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
        return classify_result(task.id, base, result)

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
    try:
        request = replace(
            machine_spec(requirements, package_workspace=DEFAULT_MACHINE_WORKDIR),
            network=NetworkPolicy.ALLOW,
            cpus=shape.cpus,
            memory_mb=shape.memory_mb,
            storage_mb=shape.storage_mb,
            startup_timeout=VERIFIER_TIMEOUT,
        )
        result = await grade_empty_in_sandbox(task, machines, request, timeout=VERIFIER_TIMEOUT)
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
    return classify_result(task.id, base, result)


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
) -> None:
    async with deployment.context() as machines:
        with output.open("a") as handle:
            for index, task_id in enumerate(task_ids, start=1):
                result = await run_one(specs[task_id], bases.get(task_id, UNKNOWN_BASE), machines)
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
    asyncio.run(run(specs, bases, task_ids, args.output, deployment))


if __name__ == "__main__":
    main()
