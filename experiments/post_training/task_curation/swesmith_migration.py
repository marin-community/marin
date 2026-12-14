# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qualify a mapped subset of the repaired SWE-smith release for offline replay.

Run python -m experiments.post_training.task_curation.swesmith_migration PLAN.json OUTPUT.
The plan maps released task IDs to inputs for the public SWE-smith converter. Each
value supplies row (a SmithRow object), repository (local Git path), commit,
dataset_revision and incorrect (a path to a patch against the broken checkout).
Paths are resolved from the invocation directory. Optional packages and wheels
describe offline dependencies. Only use reviewed inputs and trusted Docker images.

compatibility.json ranks possible ShellSim gaps by affected tasks and repositories.
Rerun an example with the same plan, a new output directory and --task-id ID.
Examples may reflect task bugs or missing packages. They never determine admission.

OUTPUT contains a control-only tasks.parquet, a per-task report.jsonl and a
summary.json grouped by repository and environment. Keep this separate from
training until the verifier can protect tests from arbitrary worker edits.
"""

import argparse
import asyncio
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field, TypeAdapter
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.image import TaskResource
from shellbox.machine import Backend, GuestPathError, MachineStartupRefused, UnsupportedMachineSpec
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import AgentMachine, ScriptGrader, TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.calibforge_publish import TASKS_FILENAME
from experiments.post_training.task_curation.datasets.campaign_releases import SWESMITH_REPAIRED
from experiments.post_training.task_curation.prebuilt import (
    TASK_SPEC_COLUMN,
    TASK_SPEC_SHA256_COLUMN,
    canonical_cohort,
)
from experiments.post_training.task_curation.swesmith_compatibility import (
    Impact,
    compatibility_report,
    compatibility_signals,
    record_gaps,
)
from experiments.post_training.task_curation.swesmith_shellsim import (
    WORKSPACE,
    Control,
    SnapshotInputs,
    control_edits,
    replay_control,
    shellsim_task,
)

BATCH_ROWS = 16
EXPECTED = {Control.EMPTY: 0.0, Control.ORACLE: 1.0, Control.INCORRECT: 0.0}
SCHEMA = pa.schema([(TASK_SPEC_COLUMN, pa.string()), (TASK_SPEC_SHA256_COLUMN, pa.string())])


class Inputs(SnapshotInputs):
    incorrect: Path


class Verdict(StrEnum):
    MATCH = "match"
    DISAGREE = "disagree"
    BAD_REFERENCE = "bad_reference"
    UNSUPPORTED = "unsupported"
    INFRA = "infra"


class Replay(BaseModel):
    backend: Backend
    control: Control
    status: Outcome
    reward: float | None
    elapsed: float
    error: str | None
    edit_sha256: str
    signals: dict[str, str] = Field(default_factory=dict)


class Assessment(BaseModel):
    verdict: Verdict
    results: list[Replay]
    error: str | None


def verdict(results: list[Replay]) -> Verdict:
    """Require complete binary controls and an independently valid reference."""
    if any(result.status != Outcome.GRADED or result.reward is None for result in results):
        return Verdict.INFRA
    actual = {(r.backend, r.control): r.reward for r in results}
    keys = {(backend, control) for backend in (Backend.DOCKER, Backend.SHELLSIM) for control in EXPECTED}
    if actual.keys() != keys or len(actual) != len(results):
        return Verdict.INFRA
    if any(actual.get((Backend.DOCKER, key)) != value for key, value in EXPECTED.items()):
        return Verdict.BAD_REFERENCE
    if any(actual.get((Backend.SHELLSIM, key)) != value for key, value in EXPECTED.items()):
        return Verdict.DISAGREE
    return Verdict.MATCH


async def _replay(
    task: TaskSpec,
    machines: ShellboxContext,
    backend: Backend,
    control: Control,
    edits: tuple[TaskResource, ...],
    originals: dict[str, bytes],
) -> Replay:
    grade, elapsed = await replay_control(task, machines, edits, originals if backend == Backend.DOCKER else {})
    return Replay(
        backend=backend,
        control=control,
        status=grade.status,
        reward=grade.reward,
        elapsed=elapsed,
        error=grade.error,
        signals=compatibility_signals(grade),
        edit_sha256=canonical_sha256([edit.model_dump(mode="json") for edit in edits]),
    )


async def qualify(
    source: TaskSpec,
    inputs: Inputs,
    machines: dict[Backend, ShellboxContext],
    results: list[Replay],
) -> tuple[Verdict, TaskSpec | None]:
    """Compare identical file replacements in clean instances of both environments."""
    if not isinstance(source.grader, ScriptGrader) or not isinstance(source.grader.placement, AgentMachine):
        raise UnsupportedMachineSpec("Expected a shared workspace script grader")
    environment = source.environment_requirements
    if environment.working_directory != WORKSPACE or "@sha256:" not in (environment.docker_image or ""):
        raise UnsupportedMachineSpec("Expected a digest-pinned Docker image with a /testbed workspace")
    try:
        candidate = shellsim_task(inputs)
        controls = control_edits(candidate, inputs.incorrect)
    except (ValueError, subprocess.CalledProcessError) as error:
        raise UnsupportedMachineSpec(str(error)) from error
    targets = {file.path for file in controls[Control.ORACLE]}
    originals = {file.path: resource_bytes(file) for file in candidate.resources.worker if file.path in targets}
    for backend, task in ((Backend.DOCKER, source), (Backend.SHELLSIM, candidate)):
        for control, edits in controls.items():
            results.append(await _replay(task, machines[backend], backend, control, edits, originals))
    decision = verdict(results)
    if decision != Verdict.MATCH:
        return decision, None
    return decision, candidate.model_copy(
        update={
            "id": source.id,
            "context": source.context,
            "labels": {**candidate.labels, "reference_revision": SWESMITH_REPAIRED.revision},
        }
    )


async def _migrate_task(
    source: TaskSpec,
    inputs: Inputs,
    machines: dict[Backend, ShellboxContext],
    writer: pq.ParquetWriter,
) -> Assessment:
    results: list[Replay] = []
    error = None
    selected = None
    try:
        decision, selected = await qualify(source, inputs, machines, results)
    except (UnsupportedMachineSpec, GuestPathError) as exc:
        decision, error = Verdict.UNSUPPORTED, str(exc.__cause__ or exc)
    except MachineStartupRefused as exc:
        cause = exc.__cause__
        decision = Verdict.UNSUPPORTED if isinstance(cause, UnsupportedMachineSpec) else Verdict.INFRA
        error = str(cause or exc)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        decision, error = Verdict.INFRA, str(exc)

    if selected is not None:
        data = selected.model_dump_json()
        digest = hashlib.sha256(data.encode()).hexdigest()
        writer.write_table(
            pa.Table.from_pydict({TASK_SPEC_COLUMN: [data], TASK_SPEC_SHA256_COLUMN: [digest]}, schema=SCHEMA)
        )
    return Assessment(verdict=decision, results=results, error=error)


def record_compatibility(impacts: dict[str, Impact], task_id: str, repository: str, results: list[Replay]) -> None:
    """Compare each failing ShellSim control to its successful reference replay."""
    references = {
        r.control: r.signals
        for r in results
        if r.backend == Backend.DOCKER and r.status == Outcome.GRADED and r.reward == EXPECTED[r.control]
    }
    for result in results:
        if result.backend != Backend.SHELLSIM or result.control not in references:
            continue
        if result.status == Outcome.GRADED and result.reward == 1:
            continue
        signals = {key: line for key, line in result.signals.items() if key not in references[result.control]}
        record_gaps(impacts, task_id, repository, result.control, signals)


def _summary(counts: dict[tuple[str, str], Counter[Verdict]], unmapped: int) -> dict:
    return dict(
        release=SWESMITH_REPAIRED.repo,
        revision=SWESMITH_REPAIRED.revision,
        unmapped=unmapped,
        groups=[
            dict(repository=repo, environment=env, counts=counter, fraction=counter[Verdict.MATCH] / counter.total())
            for (repo, env), counter in sorted(counts.items())
        ],
    )


async def migrate(cohort: Path, plan: dict[str, Inputs], output: Path) -> None:
    """Stream a validated cohort and write a new selection only after paired replays."""
    remaining = set(plan)
    impacts: dict[str, Impact] = {}
    counts: dict[tuple[str, str], Counter[Verdict]] = defaultdict(Counter)
    output.mkdir(parents=True)
    pending = output / "pending.parquet"
    async with (
        ShellboxConfig(order=(Backend.DOCKER,)).context() as docker,
        ShellboxConfig(order=(Backend.SHELLSIM,)).context() as shellsim,
    ):
        with (
            (output / "report.jsonl").open("w") as report,
            pq.ParquetWriter(pending, SCHEMA) as writer,
            pq.ParquetFile(cohort) as parquet,
        ):
            total = parquet.metadata.num_rows
            machines = {Backend.DOCKER: docker, Backend.SHELLSIM: shellsim}
            for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=SCHEMA.names):
                for row in batch.to_pylist():
                    source = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
                    if source.id not in remaining:
                        continue
                    remaining.remove(source.id)
                    inputs = plan[source.id]
                    group = (inputs.row.repo, canonical_sha256(source.environment_requirements.model_dump(mode="json")))
                    assessment = await _migrate_task(source, inputs, machines, writer)
                    counts[group][assessment.verdict] += 1
                    record_compatibility(impacts, source.id, inputs.row.repo, assessment.results)
                    record = dict(
                        task_id=source.id,
                        source_sha256=row[TASK_SPEC_SHA256_COLUMN],
                        instance=inputs.row.instance_id,
                        repository=group[0],
                        environment=group[1],
                        commit=inputs.commit,
                        dataset_revision=inputs.dataset_revision,
                        **assessment.model_dump(mode="json"),
                    )
                    print(json.dumps(record), file=report, flush=True)
    if remaining:
        raise ValueError(f"Unknown task IDs: {sorted(remaining)}")
    (output / "compatibility.json").write_text(json.dumps(compatibility_report(impacts), indent=2) + "\n")
    pending.rename(output / TASKS_FILENAME)
    summary = _summary(counts, total - len(plan))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task-id", help="Replay one mapped task from the compatibility report")
    args = parser.parse_args()
    plan = TypeAdapter(dict[str, Inputs]).validate_json(args.plan.read_bytes())
    if args.task_id is not None:
        if args.task_id not in plan:
            parser.error(f"Unknown task ID: {args.task_id}")
        plan = {args.task_id: plan[args.task_id]}
    if not plan:
        parser.error("Provide at least one mapping")
    asyncio.run(migrate(Path(canonical_cohort(SWESMITH_REPAIRED)), plan, args.output))


if __name__ == "__main__":
    main()
