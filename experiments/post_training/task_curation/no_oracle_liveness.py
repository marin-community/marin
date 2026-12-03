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

Run it with the RL Daytona credential installed::

    uv run python -m experiments.post_training.task_curation.no_oracle_liveness \
        --lowered /path/to/lowered-tasks.parquet \
        --manifest /path/to/manifest.json \
        --output /path/to/liveness.jsonl \
        --sample-per-base 20

Snapshot names are written beside each result for cleanup; this repository has
no code path that deletes Daytona snapshots (see ``.agents/ops/daytona.md``).
"""

import argparse
import asyncio
import json
import logging
import random
from collections import defaultdict
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from importlib.util import find_spec
from pathlib import Path

import pyarrow.parquet as pq
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.context import ShellboxContext
from shellbox.image import DockerBuildContext, stage_image
from shellbox.machine import DEFAULT_MACHINE_WORKDIR, Backend, Machine, MachineFactory, MachineSpec, NetworkPolicy
from shellbox.requirements import machine_spec
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import grader_environment
from taskcompendium.runtime.environment import Sandbox
from taskcompendium.runtime.grading import grade_empty_in_sandbox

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


@dataclass(frozen=True)
class LivenessResult:
    task_id: str
    base: str
    outcome: LivenessOutcome
    exit_code: int | None
    reward: float | None
    snapshot: str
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


async def run_one(spec: LoweredSpec, base: str, machines: ShellboxContext) -> LivenessResult:
    """Grade an empty submission in the declared grader environment."""
    task = spec.task
    requirements = grader_environment(task.grader)
    if requirements is None:
        return LivenessResult(
            task.id, base, LivenessOutcome.INFRA_ERROR, None, None, "", "Grader declares no sandbox environment"
        )
    shape = spec.verifier_machine
    if shape.gpus:
        return LivenessResult(
            task.id, base, LivenessOutcome.INFRA_ERROR, None, None, "", "CPU qualification cannot provision GPUs"
        )
    snapshot = ""

    async def create(factory: MachineFactory, request: MachineSpec) -> Machine:
        nonlocal snapshot
        if factory.backend is Backend.DAYTONA:
            from shellbox.backends.daytona.snapshot import snapshot_request_for_spec  # noqa: PLC0415

            source = request.source
            if isinstance(source, DockerBuildContext):
                with stage_image(source) as staged:
                    snapshot = snapshot_request_for_spec(replace(request, source=staged)).name
            else:
                snapshot = snapshot_request_for_spec(request).name
        machine = await factory.create(request)
        lifetime.push_async_callback(machine.close)
        return machine

    try:
        async with AsyncExitStack() as lifetime:
            declared = machine_spec(requirements, package_workspace=DEFAULT_MACHINE_WORKDIR)
            request = replace(
                declared,
                network=NetworkPolicy.ALLOW,
                cpus=shape.cpus,
                memory_mb=shape.memory_mb,
                storage_mb=shape.storage_mb,
                startup_timeout=VERIFIER_TIMEOUT,
            )
            result = await grade_empty_in_sandbox(
                task, Sandbox(machines, request), timeout=VERIFIER_TIMEOUT, create=create
            )
    except TimeoutError as error:
        return LivenessResult(task.id, base, LivenessOutcome.TIMEOUT, None, None, snapshot, str(error))
    except Exception as error:
        logger.exception("liveness grading failed for %s", task.id)
        return LivenessResult(
            task.id,
            base,
            LivenessOutcome.INFRA_ERROR,
            None,
            None,
            snapshot,
            f"{type(error).__name__}: {error}"[:DETAIL_LIMIT],
        )
    return classify_result(task.id, base, snapshot, result)


def _liveness_context(cgroup_parent: Path | None) -> ShellboxContext:
    local = LocalMachineFactory(cgroup_parent=cgroup_parent)
    if find_spec("daytona") is None:
        return ShellboxContext((local,))
    from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415

    return ShellboxContext((local, DaytonaMachineFactory()))


def classify_result(task_id: str, base: str, snapshot: str, result: GradeResult) -> LivenessResult:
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
    return LivenessResult(task_id, base, outcome, exit_code, result.reward, snapshot, detail, tests_executed)


async def run(
    specs: dict[str, LoweredSpec],
    bases: dict[str, str],
    task_ids: list[str],
    output: Path,
    cgroup_parent: Path | None = None,
) -> None:
    machines = _liveness_context(cgroup_parent)
    with output.open("a") as handle:
        for index, task_id in enumerate(task_ids, start=1):
            result = await run_one(specs[task_id], bases.get(task_id, UNKNOWN_BASE), machines)
            handle.write(json.dumps(asdict(result)) + "\n")
            handle.flush()
            print(f"[{index}/{len(task_ids)}] {task_id}: {result.outcome}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lowered", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="rebuild manifest naming each task's base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-per-base", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="cap the sample for a pilot run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--cgroup-parent",
        type=Path,
        help="cgroup v2 directory for the local placement when the worker's own cgroup cannot host processes",
    )
    args = parser.parse_args()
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
    asyncio.run(run(specs, bases, task_ids, args.output, args.cgroup_parent))


if __name__ == "__main__":
    main()
