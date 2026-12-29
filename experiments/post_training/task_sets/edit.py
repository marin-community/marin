# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Disable or fix single tasks of a task set's sources.

An edit belongs to the task's source, so every set that reads the source gets it at its next ``lock``.

    edit show big-mochi TASK_ID
    edit disable big-mochi TASK_ID --reason "the text does not fix the area ratio"
    edit replace big-mochi TASK_ID --set grader.parameters.expected=15 --reason "the answer is 15"
"""

import json
from collections.abc import Iterator
from functools import reduce
from pathlib import Path

import click
from pydantic import JsonValue
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT
from experiments.post_training.task_curation.selection import ReleasedSource, SelectionInput, TaskSource
from experiments.post_training.task_curation.task_edits import (
    TASK_EDITS_PREFIX,
    TaskEdit,
    TaskEdits,
    current_edits,
    field_changes,
    update_field,
)
from experiments.post_training.task_sets import TASK_SETS_DIRECTORY, read_lock


def set_sources(name: str, directory: Path) -> Iterator[TaskSource]:
    """The locked sources of a task set."""
    lock = read_lock(name, directory)
    definition = json.loads((directory / f"{name}.json").read_text())
    for release in definition.get("released", ()):
        yield ReleasedSource.model_validate(release)
    for source_id, pin in lock.sources.items():
        yield SelectionInput(source_id, definition["sources"][source_id], pin.root)


def find_task(name: str, task_id: str, directory: Path) -> tuple[str, TaskSpec]:
    """Return the source ID and the unedited task."""
    for source in set_sources(name, directory):
        for task, _ in source.records():
            if task.id == task_id:
                return source.source_id, task
    raise click.ClickException(f"No source of {name} holds {task_id}")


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
    context.obj = (str(StoragePath(artifact_root) / TASK_EDITS_PREFIX), directory)


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.pass_obj
def show(obj: tuple[str, Path], name: str, task_id: str) -> None:
    """Print a task as its source publishes it, then its edit."""
    root, directory = obj
    source_id, task = find_task(name, task_id, directory)
    click.echo(task.model_dump_json(indent=2))
    for edit in current_edits(root, (source_id,)):
        if edit.task_id == task_id:
            click.echo(describe(edit))


@main.command("list")
@click.argument("name")
@click.pass_obj
def list_edits(obj: tuple[str, Path], name: str) -> None:
    """Print the active edits of a task set's sources."""
    root, directory = obj
    for edit in current_edits(root, [source.source_id for source in set_sources(name, directory)]):
        click.echo(describe(edit))


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.option("--reason", required=True)
@click.pass_obj
def disable(obj: tuple[str, Path], name: str, task_id: str, reason: str) -> None:
    """Leave a task out of every set that reads its source."""
    root, directory = obj
    source_id, task = find_task(name, task_id, directory)
    with TaskEdits.open(root) as edits:
        click.echo(describe(edits.disable(source_id, task, reason=reason)))


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.option("--set", "assignments", multiple=True, required=True, metavar="PATH=VALUE")
@click.option("--reason", required=True)
@click.pass_obj
def replace(obj: tuple[str, Path], name: str, task_id: str, assignments: tuple[str, ...], reason: str) -> None:
    """Replace fields of a task."""
    root, directory = obj
    source_id, task = find_task(name, task_id, directory)

    def fix(current: TaskSpec) -> TaskSpec:
        return TaskSpec.model_validate(reduce(with_value, assignments, current.model_dump(mode="json")))

    with TaskEdits.open(root) as edits:
        click.echo(describe(edits.replace(source_id, task, fix, reason=reason)))


@main.command()
@click.argument("name")
@click.argument("task_id")
@click.option("--reason", required=True)
@click.pass_obj
def withdraw(obj: tuple[str, Path], name: str, task_id: str, reason: str) -> None:
    """Return a task to what its source publishes."""
    root, directory = obj
    source_id, task = find_task(name, task_id, directory)
    with TaskEdits.open(root) as edits:
        click.echo(describe(edits.withdraw(source_id, task, reason=reason)))


if __name__ == "__main__":
    main()
