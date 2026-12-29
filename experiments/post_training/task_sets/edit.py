# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Disable or fix single tasks of a locked training set.

An edit belongs to the task's source, so it also applies to the other sets that hold the task. A training run
gets the latest edits when it is launched.

    edit show big-mochi TASK_ID
    edit disable big-mochi TASK_ID --reason "the text does not fix the area ratio"
    edit replace big-mochi TASK_ID --set grader.parameters.expected=15 --reason "the answer is 15"
"""

import json
from dataclasses import dataclass
from functools import reduce
from pathlib import Path

import click
import pyarrow.parquet as pq
from pydantic import JsonValue
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT
from experiments.post_training.task_curation.selection import (
    PARQUET_BATCH_ROWS,
    SELECTION_PREFIX,
    SUMMARY_FILENAME,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
)
from experiments.post_training.task_curation.task_edits import (
    TASK_EDITS_PREFIX,
    TaskEdit,
    TaskEdits,
    current_edits,
    field_changes,
    update_field,
)
from experiments.post_training.task_sets import TASK_SETS_DIRECTORY, read_lock, training_source_ids


@dataclass(frozen=True)
class LockedSet:
    name: str
    root: StoragePath
    source_ids: dict[str, str]

    @classmethod
    def read(cls, name: str, artifact_root: str, directory: Path) -> "LockedSet":
        lock = read_lock(name, directory)
        if lock.kind != "selection":
            raise click.ClickException(f"{name} is not a training set")
        root = StoragePath(artifact_root) / SELECTION_PREFIX / name / lock.version
        recipe = json.loads((root / SUMMARY_FILENAME).read_text())["recipe"]
        return cls(name, root, training_source_ids(name, recipe, directory))

    def find(self, task_id: str) -> tuple[str, TaskSpec]:
        """Return the task and its source ID."""
        with (self.root / TRAIN_FILENAME).open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(PARQUET_BATCH_ROWS, columns=[TASK_SPEC_COLUMN, "source"]):
                for row in batch.to_pylist():
                    if task_id not in row[TASK_SPEC_COLUMN]:
                        continue
                    task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
                    if task.id != task_id:
                        continue
                    if (source_id := self.source_ids.get(row["source"])) is None:
                        raise click.ClickException(
                            f"The definition of {self.name} gives no source ID to {row['source']}"
                        )
                    return source_id, task
        raise click.ClickException(f"{self.name} holds no training task {task_id}")


@dataclass(frozen=True)
class EditContext:
    artifact_root: str
    directory: Path

    @property
    def edits_root(self) -> str:
        return str(StoragePath(self.artifact_root) / TASK_EDITS_PREFIX)

    def locked(self, name: str) -> LockedSet:
        return LockedSet.read(name, self.artifact_root, self.directory)


def with_value(document: JsonValue, assignment: str) -> JsonValue:
    """Set one existing field from ``PATH=VALUE``. A field that holds text takes VALUE as it is, others as JSON."""
    path, separator, raw = assignment.partition("=")
    if not separator:
        raise click.BadParameter("expected PATH=VALUE", param_hint="--set")
    keys = [int(part) if part.isdecimal() else part for part in path.split(".")]
    try:
        return update_field(document, keys, lambda old: raw if isinstance(old, str) else json.loads(raw))
    except (LookupError, ValueError) as error:
        raise click.BadParameter(f"{assignment!r} does not set an existing field", param_hint="--set") from error


def describe(edit: TaskEdit) -> str:
    changes = "".join(
        f"\n  {'.'.join(map(str, change.path))}: {json.dumps(change.old)} -> {json.dumps(change.new)}"
        for change in field_changes(edit)
    )
    return f"{edit.action} {edit.task_id} by {edit.author} at {edit.edited_at}: {edit.reason}{changes}"


@click.group(help=__doc__)
@click.option("--artifact-root", default=CANONICAL_ARTIFACT_ROOT, show_default=True)
@click.option("--directory", type=click.Path(path_type=Path), default=TASK_SETS_DIRECTORY, hidden=True)
@click.pass_context
def main(context: click.Context, artifact_root: str, directory: Path) -> None:
    configure_coreweave_s3()
    context.obj = EditContext(artifact_root, directory)


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.pass_obj
def show(edits_context: EditContext, name: str, task_id: str) -> None:
    """Print a task as the locked set holds it, then its edit."""
    source_id, task = edits_context.locked(name).find(task_id)
    click.echo(task.model_dump_json(indent=2))
    for edit in current_edits(edits_context.edits_root, (source_id,)):
        if edit.task_id == task_id:
            click.echo(describe(edit))


@main.command("list")
@click.argument("name")
@click.pass_obj
def list_edits(edits_context: EditContext, name: str) -> None:
    """Print the active edits of a task set's sources."""
    for edit in current_edits(edits_context.edits_root, edits_context.locked(name).source_ids.values()):
        click.echo(describe(edit))


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.option("--reason", required=True)
@click.pass_obj
def disable(edits_context: EditContext, name: str, task_id: str, reason: str) -> None:
    """Leave a task out of training."""
    source_id, task = edits_context.locked(name).find(task_id)
    with TaskEdits.open(edits_context.edits_root) as edits:
        click.echo(describe(edits.disable(source_id, task, reason=reason)))


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.option("--set", "assignments", multiple=True, required=True, metavar="PATH=VALUE")
@click.option("--reason", required=True)
@click.pass_obj
def replace(edits_context: EditContext, name: str, task_id: str, assignments: tuple[str, ...], reason: str) -> None:
    """Replace fields of a task."""
    source_id, task = edits_context.locked(name).find(task_id)

    def fix(current: TaskSpec) -> TaskSpec:
        return TaskSpec.model_validate(reduce(with_value, assignments, current.model_dump(mode="json")))

    with TaskEdits.open(edits_context.edits_root) as edits:
        click.echo(describe(edits.replace(source_id, task, fix, reason=reason)))


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.option("--reason", required=True)
@click.pass_obj
def withdraw(edits_context: EditContext, name: str, task_id: str, reason: str) -> None:
    """Return a task to what the locked set holds."""
    source_id, task = edits_context.locked(name).find(task_id)
    with TaskEdits.open(edits_context.edits_root) as edits:
        click.echo(describe(edits.withdraw(source_id, task, reason=reason)))


if __name__ == "__main__":
    main()
