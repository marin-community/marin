# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive executable selections from released harness-graded training wrappers.

A harness-graded training row carries a native Harbor package behind a ``NoGrader``:
nothing reads a ``NoGrader`` task's workspace, so the runtime would skip the row rather
than grade it. The conversion lowers each package through its own ``task.toml`` and
``tests/`` into a native ``ScriptGrader`` task — the package's images, setup and
verifier bytes stay authoritative — and rewrites the selection's summary so the result
carries no harness-graded datasets.

Each supported dataset registers a :class:`HarnessTrainingSpec` binding the deployment
its rows were released against: the machine the episode runs on and the job settings
``lower_package`` passes. Package image references that already carry ``@sha256``
digests pass through pinning unresolved; unpinned ones resolve through
``image_digests``.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.strata import SelectionDefinition, SelectionParent, SelectionTaskRow, read_selection_manifest
from marin.execution.lazy import OUT, ArtifactStep, apply
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy
from rolloutengine.models import MachineRuntimeSpec
from taskcompendium.identity import canonical_sha256
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import AgentMachine, FileReward, NoGrader, ScriptGrader, TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT
from experiments.post_training.task_curation.selection import (
    PARQUET_BATCH_ROWS,
    SUMMARY_FILENAME,
    TASK_MANIFEST_FILENAME,
    TASK_MANIFEST_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    GraderKind,
    task_backend_counts,
)


@dataclass(frozen=True)
class HarnessTrainingSpec:
    """One dataset's released harness packages and the deployment they lower onto."""

    dataset: str
    """The ``source.dataset`` every released row carries."""

    machine: MachineRuntimeSpec
    """The episode's machine; the lowered row's declared resources must match it."""

    job: JobSettings
    """The deployment ``lower_package`` passes; it must match each package's declarations."""

    image_digests: Mapping[str, str] = MappingProxyType({})
    """Digests for unpinned package image references; pinned references skip this."""

    verify_agent_lock: tuple[str, str, str] | None = None
    """The ``(path, package, version)`` an agent-based package must lock, or ``None``."""

    def __post_init__(self) -> None:
        # A mapping proxy has no canonical fingerprint form; a plain dict does.
        object.__setattr__(self, "image_digests", dict(self.image_digests))


def _verify_agent_lock(spec: HarnessTrainingSpec, task: TaskSpec, package: Path) -> None:
    if spec.verify_agent_lock is None:
        return
    path, name, version = spec.verify_agent_lock
    lock = json.loads((package / path).read_text())
    locked = lock.get("packages", {}).get(name, {}).get("version")
    if locked != version:
        raise ValueError(f"{spec.dataset} package does not lock agent version {version}: {task.id}")


def lower_harness_task(spec: HarnessTrainingSpec, task: TaskSpec) -> TaskSpec:
    """Lower one released package using its own bootstrap, image, and verifier."""
    if task.source.dataset != spec.dataset or not isinstance(task.grader, NoGrader) or "harbor" not in task.tags:
        raise ValueError(f"Expected a released {spec.dataset} task wrapper: {task.id}")
    with TemporaryDirectory(prefix="harness-package-") as directory:
        package = Path(directory) / "task"
        for resource in task.resources.verifier:
            path = package / resource.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resource_bytes(resource))
            if resource.mode is not None:
                path.chmod(int(resource.mode, 8))
        _verify_agent_lock(spec, task, package)
        lowered = lower_package(
            package,
            task_id=task.id,
            source=task.source,
            rule=PackageTests(),
            image_digests=dict(spec.image_digests),
            job=spec.job,
        )
    native = lowered.task
    if native.environment_requirements.setup_commands[1:] != task.environment_requirements.setup_commands:
        raise ValueError(f"Archived setup does not match the admitted {spec.dataset} setup: {task.id}")
    requirements = native.environment_requirements
    if any(
        declared is not None and pinned is not None and declared != pinned
        for declared, pinned in (
            (requirements.network, spec.machine.network),
            (requirements.cpus, spec.machine.cpus),
            (requirements.memory_mb, spec.machine.memory_mb),
            (requirements.storage_mb, spec.machine.storage_mb),
        )
    ):
        raise ValueError(f"{spec.dataset} package resources differ from the dataset deployment: {task.id}")
    if not isinstance(native.grader, ScriptGrader) or not isinstance(native.grader.placement, AgentMachine):
        raise ValueError(f"{spec.dataset} requires a shared package verifier: {task.id}")
    # The package's scorer writes a binary reward file; only a reward strictly above
    # zero passes, so pass metrics read one bit while the training signal stays the value.
    reward = native.grader.reward
    assert isinstance(reward, FileReward)
    grader = native.grader.model_copy(update={"reward": reward.model_copy(update={"pass_above": 0.0})})
    return native.model_copy(update={"tags": task.tags, "labels": task.labels, "grader": grader})


def _convert_training(
    spec: HarnessTrainingSpec, source: StoragePath, destination: StoragePath, manifest: dict[str, SelectionTaskRow]
) -> int:
    converted = 0
    with (source / TRAIN_FILENAME).open("rb") as stream, (destination / TRAIN_FILENAME).open("wb") as output:
        training = pq.ParquetFile(stream)
        schema = training.schema_arrow
        index = schema.get_field_index(TASK_SPEC_COLUMN)
        with pq.ParquetWriter(output, schema) as writer:
            for batch in training.iter_batches(batch_size=PARQUET_BATCH_ROWS):
                table = pa.Table.from_batches([batch])
                columns = table[TASK_SPEC_COLUMN].to_pylist()
                for row_index, serialized in enumerate(columns):
                    document = json.loads(serialized)
                    if document["source"]["dataset"] != spec.dataset:
                        continue
                    task = TaskSpec.model_validate(document)
                    row = manifest[task.id]
                    if row.references or row.task_digest != canonical_sha256(document):
                        raise ValueError(f"{spec.dataset} task has reference scores or a stale digest: {task.id}")
                    native = lower_harness_task(spec, task)
                    columns[row_index] = native.model_dump_json()
                    manifest[task.id] = row.model_copy(
                        update={
                            "task_digest": canonical_sha256(json.loads(columns[row_index])),
                            "grader_kind": GraderKind.IMAGE,
                        }
                    )
                    converted += 1
                writer.write_table(
                    table.set_column(index, schema.field(index), pa.array(columns, type=schema.field(index).type))
                )
    return converted


def _derive_selection(spec: HarnessTrainingSpec, selection: str, output: str, selection_name: str) -> None:
    source, destination = StoragePath(selection), StoragePath(output)
    summary = json.loads((source / SUMMARY_FILENAME).read_text())
    if set(summary.get("harness_graded_datasets", ())) != {spec.dataset}:
        raise ValueError(f"Selection must contain only the {spec.dataset} harness-graded dataset: {selection}")
    counts = summary["grader_kind_counts"]["train"]
    definition = SelectionDefinition.model_validate(summary["selection_strata"])
    with (source / TASK_MANIFEST_FILENAME).open("rb") as stream:
        rows = [SelectionTaskRow.model_validate(row) for row in pq.read_table(stream).to_pylist()]
    manifest = {row.task_id: row for row in rows}
    if len(manifest) != len(rows):
        raise ValueError(f"Selection contains duplicate manifest IDs: {selection}")
    destination.mkdirs()
    converted = _convert_training(spec, source, destination, manifest)
    if converted == 0 or converted != counts[GraderKind.HARNESS]:
        raise ValueError(f"Expected {counts[GraderKind.HARNESS]} {spec.dataset} wrappers, converted {converted}")
    for filename in set((*definition.task_files, *definition.active_files)) - {TRAIN_FILENAME}:
        copy(str(source / filename), str(destination / filename))
    with (destination / TASK_MANIFEST_FILENAME).open("wb") as stream:
        pq.write_table(
            pa.Table.from_pylist([row.model_dump(mode="json") for row in manifest.values()], TASK_MANIFEST_SCHEMA),
            stream,
        )
    counts[GraderKind.HARNESS] = 0
    counts[GraderKind.IMAGE] += converted
    del summary["harness_graded_datasets"]
    summary["required_backend_counts"] = {
        filename.removesuffix(".parquet"): task_backend_counts(destination / filename)
        for filename in set((*definition.task_files, *definition.active_files))
    }
    summary["selection_strata"] = definition.model_copy(
        update={
            "name": selection_name,
            "parent": SelectionParent(root=selection, name=definition.name, version=definition.version),
        }
    ).model_dump(mode="json")
    (destination / SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    read_selection_manifest(output)


def native_harness_selection(
    spec: HarnessTrainingSpec, selection: ArtifactStep, *, name_suffix: str = "-native"
) -> ArtifactStep:
    """Build a native selection with the parent selection's exact membership and task IDs."""
    name = f"{selection.name}{name_suffix}"
    step = apply(
        name,
        _derive_selection,
        version=selection.version,
        spec=spec,
        selection=selection,
        output=OUT,
        selection_name=name.rsplit("/", 1)[-1],
    )
    return replace(step, output_path_prefix=CANONICAL_ARTIFACT_ROOT)
