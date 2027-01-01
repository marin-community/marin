# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and replay offline TaskCompendium controls for pure Python SWE-smith rows."""

import argparse
import asyncio
import io
import json
import re
import subprocess
import tarfile
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.path_validation import validate_relative_file_path
from rolloutengine.machines import prepare_machine
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.image import TaskResource
from shellbox.machine import Backend, CommandSemantics, NetworkPolicy, PackageSpec, UnsupportedMachineSpec
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.grading import grade_empty_in_agent_machine
from taskcompendium.runtime.resources import inline_resource, resource_bytes

REVISION = re.compile(r"[0-9a-f]{40}")
CLEANUP_TIMEOUT = 30
REPOSITORY_ROOT = "testbed"
WORKSPACE = f"/{REPOSITORY_ROOT}"
ROOT_PREFIX = f"{REPOSITORY_ROOT}/"
RUNTIME = MachineRuntimeSpec(
    network=NetworkPolicy.DENY,
    cpus=None,
    memory_mb=None,
    storage_mb=None,
    gpus=0,
    startup_timeout=180,
    cleanup_timeout=CLEANUP_TIMEOUT,
)
NODES_FILE = "nodes.json"
# A missing, skipped or uncollectable node makes the comparison inconclusive.
PYTEST_CONTROL = """
import json
import sys
import pytest

nodes = json.loads(open("/tests/" + sys.argv[1]).read())
outcomes = {}

class Results:
    diagnostic_budget = 8192

    def pytest_runtest_logreport(self, report):
        if report.failed and report.when == "call" and self.diagnostic_budget:
            detail = report.longreprtext[-self.diagnostic_budget:]
            print(detail, file=sys.stderr)
            self.diagnostic_budget -= len(detail)
        if report.when == "call" or report.skipped:
            outcomes[report.nodeid] = report.outcome
        elif report.failed:
            raise RuntimeError(report.longreprtext)

# Python-level capture leaves native WASI trap diagnostics on stderr if the interpreter exits abruptly.
args = ["-q", "--capture=sys", "--tb=no", "--disable-warnings", "-o", "addopts=", "--", *nodes]
status = pytest.main(args, plugins=[Results()])
expected = {node for node in nodes if "::" in node}
if status not in (0, 1) or not outcomes or not expected.issubset(outcomes) or "skipped" in outcomes.values():
    sys.exit("Incomplete pytest control")
print(int(status == 0 and all(value == "passed" for value in outcomes.values())))
"""


class SmithRow(BaseModel):
    """Fields from the public SWE-bench/SWE-smith-py split."""

    instance_id: str
    repo: str
    problem_statement: str
    patch: str = Field(min_length=1)
    fail_to_pass: tuple[str, ...] = Field(alias="FAIL_TO_PASS", min_length=1)
    pass_to_pass: tuple[str, ...] = Field(alias="PASS_TO_PASS")


class SnapshotInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row: SmithRow
    repository: Path
    commit: str
    dataset_revision: str
    packages: tuple[str, ...] = ()
    wheels: tuple[Path, ...] = ()


class Control(StrEnum):
    EMPTY = "empty"
    ORACLE = "oracle"
    INCORRECT = "incorrect"


@dataclass(frozen=True)
class SnapshotFile:
    data: bytes
    mode: str

    def resource(self, name: str) -> TaskResource:
        return inline_resource(ROOT_PREFIX + name, self.data).model_copy(update={"mode": self.mode})


def _snapshot(repository: Path, revision: str) -> dict[str, SnapshotFile]:
    if not REVISION.fullmatch(revision):
        raise ValueError("Pin the clean repository to a full Git commit")
    archive = subprocess.check_output(["git", "-C", str(repository), "archive", revision])
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        for entry in tree:
            if entry.isdir():
                continue
            if not entry.isfile() or "__pycache__" in entry.name.split("/") or entry.name.endswith(".pyc"):
                raise ValueError(f"Unsupported snapshot entry: {entry.name}")
            source = tree.extractfile(entry)
            assert source is not None
            files[entry.name] = SnapshotFile(source.read(), "755" if entry.mode & 0o111 else "644")
    return files


def _apply(files: dict[str, bytes], patch: str) -> dict[str, bytes]:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name, content in files.items():
            path = root / validate_relative_file_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        subprocess.run(["git", "apply", "--no-index", "-"], input=patch.encode(), cwd=root, check=True)
        paths = list(root.rglob("*"))
        if any(path.is_symlink() for path in paths):
            raise ValueError("Patches that introduce links are unsupported")
        updated = {path.relative_to(root).as_posix(): path.read_bytes() for path in paths if path.is_file()}
        if updated.keys() != files.keys() or updated == files:
            raise ValueError("Expected a nonempty edit to existing files")
        return updated


def _test_nodes(
    row: SmithRow, test_file: str | None, clean: dict[str, bytes], broken: dict[str, bytes]
) -> tuple[str, ...]:
    nodes = (test_file,) if test_file else (*row.fail_to_pass, *row.pass_to_pass)
    if not test_file and any("::" not in node for node in nodes):
        raise ValueError("Full controls require pytest node IDs")
    tests = sorted({node.partition("::")[0] for node in nodes})
    if not set(tests).issubset(clean):
        raise ValueError("Graded test files are missing from the pinned snapshot")
    if any(clean[path] != broken[path] for path in tests):
        raise ValueError("Mutation changes a graded test")
    return nodes


def shellsim_task(inputs: SnapshotInputs, *, test_file: str | None = None) -> TaskSpec:
    """Apply the source mutation before staging. Only the oracle receives clean changed files."""
    row = inputs.row
    if not REVISION.fullmatch(inputs.dataset_revision):
        raise ValueError("Pin the dataset to a full revision")
    snapshot = _snapshot(inputs.repository, inputs.commit)
    clean = {name: file.data for name, file in snapshot.items()}
    broken = _apply(clean, row.patch)
    nodes = _test_nodes(row, test_file, clean, broken)
    wheels = inputs.wheels
    variables = {"PYTHONDONTWRITEBYTECODE": "1"}
    worker = [SnapshotFile(data, snapshot[name].mode).resource(name) for name, data in sorted(broken.items())]
    if wheels:
        paths = []
        for wheel in wheels:
            if not wheel.name.endswith("-none-any.whl"):
                raise ValueError(f"Expected a pure Python wheel: {wheel.name}")
            paths.append(f"/opt/{wheel.name}")
            worker.append(inline_resource(f"opt/{wheel.name}", wheel.read_bytes()))
        variables["PYTHONPATH"] = ":".join(paths)
    return TaskSpec(
        id=f"swesmith-shellsim:{row.instance_id}" + (f":diagnostic:{test_file}" if test_file else ""),
        tags=("control-only",),
        source=Source(
            dataset="SWE-bench/SWE-smith-py",
            revision=inputs.dataset_revision,
            row=row.instance_id,
            importer_revision="shellsim-v1",
        ),
        labels={"repository": row.repo, "commit": inputs.commit},
        context=ConversationInput(events=(TextMessage(role="user", content=row.problem_statement),)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.SHELL_SIMULATOR,
            package_spec=PackageSpec(pypi_packages=("pytest", *inputs.packages)),
            working_directory=WORKSPACE,
            network=NetworkPolicy.DENY,
            environment_variables=variables,
        ),
        resources=ResourceGroups(
            worker=tuple(worker),
            oracle=tuple(snapshot[name].resource(name) for name, data in clean.items() if broken[name] != data),
            verifier=(inline_resource(NODES_FILE, json.dumps(nodes).encode()),),
        ),
        grader=ScriptGrader(
            placement=AgentMachine(), cwd=WORKSPACE, answer_path=None, argv=("python", "-c", PYTEST_CONTROL, NODES_FILE)
        ),
    )


@dataclass(frozen=True)
class Controls:
    edits: dict[Control, tuple[TaskResource, ...]]
    originals: dict[str, bytes]


def control_edits(task: TaskSpec, incorrect: Path | None) -> Controls:
    """Build the same workspace edits for every backend."""
    controls: dict[Control, tuple[TaskResource, ...]] = {Control.EMPTY: (), Control.ORACLE: task.resources.oracle}
    originals = {}
    if incorrect:
        workers = {
            file.path.removeprefix(ROOT_PREFIX): file
            for file in task.resources.worker
            if file.path.startswith(ROOT_PREFIX)
        }
        broken = {name: resource_bytes(file) for name, file in workers.items()}
        wrong = _apply(broken, incorrect.read_text())
        targets = {resource.path for resource in task.resources.oracle}
        originals = {path: broken[path.removeprefix(ROOT_PREFIX)] for path in targets}
        edits = tuple(
            inline_resource(workers[name].path, data).model_copy(update={"mode": workers[name].mode})
            for name, data in wrong.items()
            if data != broken[name]
        )
        if any(edit.path not in targets for edit in edits):
            raise ValueError("Negative controls must edit only the mutated files")
        controls[Control.INCORRECT] = edits
    return Controls(controls, originals)


async def replay_control(
    task: TaskSpec, machines: ShellboxContext, edits: tuple[TaskResource, ...], originals: dict[str, bytes]
) -> tuple[GradeResult, float]:
    """Return the control grade and elapsed seconds including setup and cleanup."""
    start = time.monotonic()
    environment = task.environment_requirements
    runtime = RUNTIME.model_copy(update={"network": environment.network or RUNTIME.network})
    async with prepare_machine(
        environment, task.resources.all + task.resources.worker, machines, runtime, cleanup_timeout=CLEANUP_TIMEOUT
    ) as machine:
        if originals:
            with TemporaryDirectory() as directory:
                for path, expected in originals.items():
                    local = Path(directory) / "original"
                    await machine.download_file("/" + path, local)
                    if local.read_bytes() != expected:
                        raise UnsupportedMachineSpec(f"Different starting contents for {path}")
                    local.unlink()
        for edit in edits:
            await machine.upload_resource(edit)
        grade = await grade_empty_in_agent_machine(task, machine)
    return grade, time.monotonic() - start


async def replay(task: TaskSpec, *, image: str | None, incorrect: Path | None) -> None:
    """Replay controls in independent workspaces and report the outcome for each backend."""
    environments = {Backend.SHELLSIM: task.environment_requirements}
    if image:
        environments[Backend.DOCKER] = EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=image,
            working_directory=WORKSPACE,
            network=NetworkPolicy.DENY,
            environment_variables={"PATH": "/opt/miniconda3/envs/testbed/bin:/usr/local/bin:/usr/bin:/bin"},
        )
    controls = control_edits(task, incorrect)
    for backend, environment in environments.items():
        worker = tuple(
            file for file in task.resources.worker if backend == Backend.SHELLSIM or file.path.startswith(ROOT_PREFIX)
        )
        resources = task.resources.model_copy(update={"worker": worker})
        target = task.model_copy(update={"environment_requirements": environment, "resources": resources})
        async with ShellboxConfig(order=(backend,)).context() as machines:
            for control, edits in controls.edits.items():
                result, elapsed = await replay_control(target, machines, edits, {})
                print(
                    json.dumps(
                        dict(
                            task=task.id,
                            backend=backend,
                            control=control,
                            status=result.status,
                            reward=result.reward,
                            elapsed=elapsed,
                            diagnostics=result.diagnostics if result.reward is None else None,
                        )
                    ),
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", type=Path)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--package", action="append", default=[])
    parser.add_argument("--wheel", type=Path, action="append", default=[], help="A zip-importable pure Python wheel")
    parser.add_argument("--test-file", help="Diagnostic only: run a single test file instead of the source selection")
    parser.add_argument("--image")
    parser.add_argument("--incorrect", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = SnapshotInputs(
        row=SmithRow.model_validate_json(args.row.read_bytes()),
        repository=args.repository,
        commit=args.commit,
        dataset_revision=args.dataset_revision,
        packages=tuple(args.package),
        wheels=tuple(args.wheel),
    )
    task = shellsim_task(inputs, test_file=args.test_file)
    if args.output:
        args.output.write_text(task.model_dump_json())
    asyncio.run(replay(task, image=args.image, incorrect=args.incorrect))


if __name__ == "__main__":
    main()
