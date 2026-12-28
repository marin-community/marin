# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert both quantum-simulator sources and grade their golden, empty and wrong controls in-region.

The two sources read their exercise text from a pinned GitHub commit archive, convert every catalogued
row, and grade a submitted circuit program inside ``QUANTUM_SIMULATOR_ENVIRONMENT``. This entry point
runs that whole path on one machine without an agent: it stages the declared archives, converts each
source's rows, builds the grader environment's pinned Python, then grades the catalogued reference
(the golden control), an empty reply, and an identity circuit (the wrong control) for every task. A
task fails validation unless the golden control scores one, both failing controls score zero, and
the grader finishes inside ``MAX_TASK_SECONDS``.

Run it on an in-region Iris CPU job with::

    uv run python -m experiments.post_training.task_curation.datasets.chip_sim.quantum_validation \
        --workdir /tmp/quantum-validation --report /tmp/quantum-validation/report.json

``--hash-only`` streams each declared archive and prints its SHA-256, which is how the archive
digests pinned in the source modules are recorded.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow, Source
from taskcompendium.runtime.resources import write_resources

from experiments.post_training.task_curation.datasets.chip_sim.pennylane_demos import tasks as pennylane_demos
from experiments.post_training.task_curation.datasets.chip_sim.qiskit_textbook import tasks as qiskit_textbook
from experiments.post_training.task_curation.datasets.environments import QUANTUM_SIMULATOR_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import download_verified

MAX_TASK_SECONDS = 60.0
REQUEST_TIMEOUT = 600.0
CHUNK_BYTES = 8 * 1024 * 1024
WRONG_PROGRAM = "def build():\n    return []\n"
"""The identity circuit: outside every catalogued target, so it must score zero."""


@dataclass(frozen=True)
class SourceUnderTest:
    """One source module and the recipe facts validation needs."""

    module: Any
    archive_url: str
    archive_sha256: str
    archive_filename: str
    references: dict[str, str]


SOURCES = (
    SourceUnderTest(
        qiskit_textbook,
        qiskit_textbook.ARCHIVE_URL,
        qiskit_textbook.ARCHIVE_SHA256,
        qiskit_textbook.ARCHIVE_FILENAME,
        qiskit_textbook.REFERENCES,
    ),
    SourceUnderTest(
        pennylane_demos,
        pennylane_demos.ARCHIVE_URL,
        pennylane_demos.ARCHIVE_SHA256,
        pennylane_demos.ARCHIVE_FILENAME,
        pennylane_demos.REFERENCES,
    ),
)


def stream_sha256(url: str) -> str:
    """The SHA-256 of the bytes at ``url`` without keeping them."""
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT) as response:
        response.raise_for_status()
        for chunk in response.iter_content(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def build_grader_python(workdir: Path) -> Path:
    """Create the pinned quantum-simulator environment and return its interpreter."""
    environment = workdir / "environment"
    python = environment / "bin" / "python"
    installed = environment / ".installed"
    if installed.exists():
        return python
    subprocess.run(["uv", "venv", "--python", "3.12", str(environment)], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            *QUANTUM_SIMULATOR_ENVIRONMENT.requirements,
        ],
        check=True,
    )
    installed.write_text("")
    return python


def stage_task(task: Any, root: Path) -> Path:
    """Write a converted task's verifier resources beside each other, as ``/tests`` holds them."""
    tests = root / task.id
    write_resources(task.resources.verifier, tests)
    return tests


@dataclass(frozen=True)
class GradeRun:
    """One grader invocation's reward, wall time and diagnostics."""

    reward: float
    seconds: float
    stderr: str


def grade(python: Path, tests: Path, answer: Path) -> GradeRun:
    """Run the task's grader on one submission."""
    started = time.monotonic()
    completed = subprocess.run(
        [str(python), str(tests / "grade.py"), str(answer)],
        capture_output=True,
        text=True,
        check=False,
        timeout=MAX_TASK_SECONDS,
    )
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        raise RuntimeError(f"{tests.name} exited {completed.returncode}: {completed.stderr[-2000:]}")
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{tests.name} printed no reward")
    return GradeRun(float(lines[-1]), elapsed, completed.stderr[-2000:])


def conversion_context() -> ConversionContext:
    """The grader environment a worker-placed source passes to its converter."""
    return ConversionContext(
        inputs={},
        grader_environment=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            packages_lock="file:///quantum-simulator-lock.txt",
        ),
    )


def convert_source(source: SourceUnderTest, workdir: Path) -> list[Any]:
    """Convert every row of one source from its pinned archive."""
    archived = workdir / source.archive_filename
    if not archived.exists():
        download_verified(source.archive_url, source.archive_sha256, StoragePath(str(archived)))
    recipe = source.module.sources()[0].config
    context = conversion_context()
    tasks = []
    for index, row in enumerate(recipe.source.read(StoragePath(str(archived)), context)):
        record = RawRow(
            str(row["id"]),
            Source(dataset=source.archive_filename, revision="pin", row=str(index), importer_revision="validation"),
            row,
        )
        task = recipe.convert(record, context)
        if not hasattr(task, "resources"):
            raise RuntimeError(f"{source.archive_filename}: {row['id']} was rejected: {task}")
        tasks.append(task)
    return tasks


def validate_source(
    source: SourceUnderTest, workdir: Path, python: Path, only: str | None = None
) -> list[dict[str, Any]]:
    """Grade the golden, empty and wrong controls for every converted task in one source."""
    results = []
    for task in convert_source(source, workdir):
        if only is not None and task.id != only:
            continue
        tests = stage_task(task, workdir / "tests")
        answers = workdir / "answers"
        answers.mkdir(exist_ok=True)
        golden = answers / f"{task.id}.golden.txt"
        golden.write_text(source.references[task.id])
        empty = answers / f"{task.id}.empty.txt"
        empty.write_text("")
        wrong = answers / f"{task.id}.wrong.txt"
        wrong.write_text(WRONG_PROGRAM)
        golden_run = grade(python, tests, golden)
        empty_run = grade(python, tests, empty)
        wrong_run = grade(python, tests, wrong)
        record = {
            "task_id": task.id,
            "kind": task.labels["kind"],
            "golden": golden_run.reward,
            "empty": empty_run.reward,
            "wrong": wrong_run.reward,
            "golden_seconds": round(golden_run.seconds, 3),
        }
        results.append(record)
        if golden_run.reward != 1.0 or empty_run.reward != 0.0 or wrong_run.reward != 0.0:
            raise RuntimeError(f"{task.id} failed its controls: {record}\n{golden_run.stderr}")
        if golden_run.seconds > MAX_TASK_SECONDS:
            raise RuntimeError(f"{task.id} took {golden_run.seconds:.1f}s to grade")
        print(json.dumps(record), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--hash-only", action="store_true", help="Print each declared archive's SHA-256")
    parser.add_argument("--task", help="Grade one task id instead of every converted task")
    parser.add_argument("--source", help="Validate one archive filename instead of every source")
    arguments = parser.parse_args()
    arguments.workdir.mkdir(parents=True, exist_ok=True)
    if arguments.hash_only:
        for source in SOURCES:
            print(json.dumps({"source": source.archive_filename, "sha256": stream_sha256(source.archive_url)}))
        return
    python = build_grader_python(arguments.workdir)
    report = {}
    selected = [source for source in SOURCES if arguments.source in (None, source.archive_filename)]
    if not selected:
        raise SystemExit(f"No declared source matches {arguments.source!r}")
    for source in selected:
        results = validate_source(source, arguments.workdir, python, only=arguments.task)
        if not results:
            continue
        report[source.archive_filename] = results
        print(json.dumps({"source": source.archive_filename, "tasks": len(results)}), flush=True)
    if arguments.task is not None and not report:
        raise SystemExit(f"No catalogued task matched {arguments.task!r}")
    if arguments.report is not None:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
