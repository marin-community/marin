# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the physics-simulator task families against their real grading environment.

Run this inside a CPU job in the cluster region, never on a workstation: it builds the
``PHYSICS_SIMULATOR_ENVIRONMENT`` lock, converts every task of the selected sources, and grades
four controls per task in the same bubblewrap machine the pipeline uses. The golden control runs
the reference solver and must earn one; a well-formed wrong number, the task's own prompt echoed
back, and an empty submission must each earn zero. A run prints a summary and writes every trial to
``validation.json`` in the output directory::

    uv run python -m experiments.post_training.task_curation.datasets.chip_sim.validate \
        --source mujoco --source pyscf --source openmm --output "$IRIS_OUTPUT_DIR"
"""

import argparse
import json
import logging
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from marin.execution.lazy import run
from rigging.filesystem.storage_path import StoragePath
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TextMessage
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, Controls, RawRow, Reply, TaskSpec

from experiments.post_training.task_curation.datasets.chip_sim.mujoco_control import tasks as mujoco_control
from experiments.post_training.task_curation.datasets.chip_sim.openmm_md import tasks as openmm_md
from experiments.post_training.task_curation.datasets.chip_sim.pyscf_chemistry import tasks as pyscf_chemistry
from experiments.post_training.task_curation.datasets.environments import PHYSICS_SIMULATOR_ENVIRONMENT
from experiments.post_training.task_curation.images.build import environment_artifact
from experiments.post_training.task_curation.pipeline import download_verified

logger = logging.getLogger(__name__)

SOURCES = {"mujoco": mujoco_control, "pyscf": pyscf_chemistry, "openmm": openmm_md}
"""The families this harness validates, keyed by the name ``--source`` takes."""

GOLDEN = "golden"
NEGATIVE = "negative"
ECHO = "echo"
EMPTY = "empty"
EXPECTED_REWARD = {GOLDEN: 1.0, NEGATIVE: 0.0, ECHO: 0.0, EMPTY: 0.0}


@dataclass(frozen=True)
class Trial:
    """One control's outcome on one task."""

    source: str
    task_id: str
    control: str
    status: str
    detail: str
    seconds: float

    @property
    def passed(self) -> bool:
        return self.status == CheckStatus.PASS.value


def simulator_lock() -> str:
    """Build, or reuse, the physics environment artifact and return its lock URL."""
    (built,) = run(environment_artifact(PHYSICS_SIMULATOR_ENVIRONMENT))
    return built.lock_url


def tasks_for(module, lock_url: str) -> Iterator[TaskSpec]:
    """Convert every row of one source's registry into its TaskSpec."""
    environment = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=lock_url)
    context = ConversionContext(inputs={}, grader_environment=environment)
    for task_id, contract in module.registry():
        row = RawRow(
            task_id,
            Source(dataset=module.DATASET, revision=module.WHEEL_SHA256, row=task_id, importer_revision="1"),
            {"id": task_id, "contract": contract},
        )
        yield module.convert(row, context)


def staged_rows(module, directory: Path) -> list[dict]:
    """Download the source's pinned wheel, verify its digest, and read the registry from it."""
    destination = StoragePath(str(directory / module.WHEEL))
    download_verified(module.WHEEL_URL, module.WHEEL_SHA256, destination)
    environment = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=None)
    context = ConversionContext(inputs={}, grader_environment=environment)
    return list(module.read_registry(destination, context))


def _machines() -> ShellboxConfig:
    return ShellboxConfig(order=(Backend.LOCAL,))


def controls_for(module, task: TaskSpec) -> dict[str, Controls]:
    """The four controls one task must pass: its oracle, a wrong number, an echo and nothing."""
    instruction = task.context.events[0]
    assert isinstance(instruction, TextMessage)
    return {
        GOLDEN: module.CONTROLS,
        NEGATIVE: Controls(negative=module.negative),
        ECHO: Controls(negative=lambda _task: Reply(TextMessage(role="assistant", content=instruction.content))),
        EMPTY: Controls(),
    }


def trial(source: str, task: TaskSpec, name: str, controls: Controls) -> Trial:
    """Grade one control of one task in a fresh grading machine."""
    started = time.monotonic()
    report = run_controls(task, controls=controls, machines=_machines().context())
    elapsed = time.monotonic() - started
    checks = report.checks
    if len(checks) != 1:
        raise ValueError(f"{task.id} {name} produced checks {[(check.check, check.status) for check in checks]}")
    check = checks[0]
    return Trial(source, task.id, name, check.status.value, check.detail, round(elapsed, 3))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=sorted(SOURCES), help="family to validate; repeatable")
    parser.add_argument("--limit", type=int, default=0, help="validate at most this many tasks per source")
    parser.add_argument(
        "--skip-download", action="store_true", help="do not fetch each source's pinned wheel before converting"
    )
    parser.add_argument("--output", type=Path, default=Path("validation"), help="directory for validation.json")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    selected = arguments.source or sorted(SOURCES)

    with tempfile.TemporaryDirectory(prefix="chip-sim-stage-") as staging:
        if not arguments.skip_download:
            for name in selected:
                module = SOURCES[name]
                rows = staged_rows(module, Path(staging))
                expected = [task_id for task_id, _ in module.registry()]
                if [row["id"] for row in rows] != expected:
                    raise ValueError(f"{module.DATASET}: the staged pin reads different tasks than the registry")
                logger.info("%s: staged %s with %d tasks", name, module.WHEEL, len(rows))

        lock_url = simulator_lock()
        logger.info("Physics simulator lock: %s", lock_url)
        trials: list[Trial] = []
        counts: dict[str, int] = {}
        for name in selected:
            module = SOURCES[name]
            tasks = list(tasks_for(module, lock_url))
            counts[name] = len(tasks)
            logger.info("%s: %d tasks converted", name, len(tasks))
            for task in tasks[: arguments.limit or len(tasks)]:
                for control_name, controls in controls_for(module, task).items():
                    outcome = trial(name, task, control_name, controls)
                    trials.append(outcome)
                    logger.info(
                        "%s %s %-8s %-6s %6.2fs %s",
                        name,
                        task.id,
                        control_name,
                        outcome.status,
                        outcome.seconds,
                        "" if outcome.passed else outcome.detail[:400],
                    )

    failures = [trial for trial in trials if not trial.passed]
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "validation.json").write_text(
        json.dumps(
            {
                "lock": lock_url,
                "counts": counts,
                "trials": [asdict(item) for item in trials],
                "failures": len(failures),
            },
            indent=2,
        )
    )
    for name in selected:
        family = [trial for trial in trials if trial.source == name]
        logger.info(
            "%s: %d tasks, %d trials, %d failures, slowest %.2fs, mean %.2fs",
            name,
            counts[name],
            len(family),
            sum(1 for trial in family if not trial.passed),
            max((trial.seconds for trial in family), default=0.0),
            sum(trial.seconds for trial in family) / len(family) if family else 0.0,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
