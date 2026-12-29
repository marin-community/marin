# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Store fixes to single tasks and match them to the tasks of a training set.

A locked task set never changes. An edit is one row in a FineStore table that names a task by where its raw
row came from, and either disables the task or replaces some of its fields:

    with TaskEdits.open(root) as edits:
        edits.replace(source_id, task, fix_answer, reason="the smallest n is 100000")
        edits.disable(source_id, other, reason="the text does not fix the area ratio")

A task has at most one edit. A later edit supersedes it, so disabling a replaced task withdraws a bad fix.
``pin_edits`` fixes the edits a training run reads, and ``MatchedEdits`` applies them.
"""

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

import pyarrow as pa
from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.store import DataStore, RowConflict
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from rigging.provenance import launch_user
from rigging.timing import ExponentialBackoff, retry_with_backoff
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, TextMessage

TASK_EDITS_PREFIX = "rl-data/task-edits"
TASK_EDITS_TABLE = "task_edits"
# Joins a locked set's name and the hash of its edits in the name of the edited set.
EDITED_SET_MARKER = "-edited-"
PRIMARY_KEY = ("source_id", "source_revision", "source_row")
WRITE_ATTEMPTS = 20
_WRITE_BACKOFF = ExponentialBackoff(initial=0.05, maximum=2.0, factor=2.0, jitter=0.25)


class EditAction(StrEnum):
    DISABLE = "disable"
    REPLACE = "replace"
    # FineStore has no row delete, so a withdrawn edit stays as a row that does nothing.
    WITHDRAWN = "withdrawn"


class EditOutcome(StrEnum):
    """What happened to one edit when a training set was read."""

    REPLACED = "replaced"
    DISABLED = "disabled"
    # The task is disabled, but its source changed it after the edit. The defect may be gone.
    DISABLED_CHANGED_TASK = "disabled_changed_task"
    # The set already holds every new value, so the edit can be withdrawn.
    ALREADY_FIXED = "already_fixed"
    # The source changed an edited field to a third value. The task is left out.
    CONFLICT = "conflict"
    # The set holds no such task, or more than one task with its prompt.
    NOT_IN_SET = "not_in_set"


class TaskEdit(BaseModel):
    """The current edit of one task, with the task as the editor saw it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    source_revision: str
    source_row: str
    task_id: str
    action: EditAction
    # Complete TaskSpec JSON. ``fixed`` is set only for a replacement.
    original: str
    fixed: str | None = None
    reason: str
    author: str
    edited_at: str


TASK_EDITS_SCHEMA = pa.schema([pa.field(name, pa.string(), nullable=name == "fixed") for name in TaskEdit.model_fields])


class TaskEditsPin(BaseModel):
    """The edits one training run reads: a FineStore commit and the hash of the rows for its sources.

    ``commit_id`` also advances for edits to other sources and for FineStore maintenance, so ``sha256``
    identifies the edits and ``commit_id`` only locates them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    root: str
    commit_id: str
    sha256: str


class EditConflict(ValueError):
    """The task holds neither the old nor the new value of an edited field."""


@dataclass(frozen=True)
class FieldChange:
    path: tuple[str | int, ...]
    old: JsonValue
    new: JsonValue

    def replace(self, current: JsonValue) -> JsonValue:
        if current not in (self.old, self.new):
            raise EditConflict(f"{self.path}: expected {self.old!r}, found {current!r}")
        return self.new


def _changes(old: JsonValue, new: JsonValue, path: tuple[str | int, ...] = ()) -> Iterator[FieldChange]:
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
        for key in old:
            yield from _changes(old[key], new[key], (*path, key))
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for index, (before, after) in enumerate(zip(old, new, strict=True)):
            yield from _changes(before, after, (*path, index))
    elif old != new:
        yield FieldChange(path, old, new)


def update_field(document: JsonValue, path: Sequence[str | int], update: Callable[[JsonValue], JsonValue]) -> JsonValue:
    """Return the document with ``update`` applied to the existing field at ``path``."""
    if not path:
        return update(document)
    key, rest = path[0], path[1:]
    if isinstance(document, dict) and isinstance(key, str) and key in document:
        return {**document, key: update_field(document[key], rest, update)}
    if isinstance(document, list) and isinstance(key, int) and key < len(document):
        return [*document[:key], update_field(document[key], rest, update), *document[key + 1 :]]
    raise LookupError(f"no field {key!r}")


def field_changes(edit: TaskEdit) -> tuple[FieldChange, ...]:
    """The fields a replacement changes."""
    if edit.fixed is None:
        return ()
    documents = (TaskSpec.model_validate_json(raw).model_dump(mode="json") for raw in (edit.original, edit.fixed))
    return tuple(_changes(*documents))


def apply_replacement(edit: TaskEdit, task: TaskSpec) -> TaskSpec:
    """Move a replacement onto the current task. Fields the edit does not change keep the task's values."""
    document: JsonValue = task.model_dump(mode="json")
    try:
        for change in field_changes(edit):
            document = update_field(document, change.path, change.replace)
        return TaskSpec.model_validate(document)
    except (LookupError, ValidationError) as error:
        raise EditConflict(f"The edit of {task.id} does not apply to its current version") from error


class TaskEdits:
    """Write task edits. Each call commits one edit, and concurrent edits to one task do not lose fields."""

    def __init__(self, store: DataStore) -> None:
        self._store = store
        store.table(
            TASK_EDITS_TABLE, primary_key=PRIMARY_KEY, schema=TASK_EDITS_SCHEMA, on_conflict=OnConflict.SUPERSEDE
        )

    @classmethod
    def open(cls, root: str) -> "TaskEdits":
        return cls(DataStore.open(root))

    def __enter__(self) -> "TaskEdits":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._store.close()

    def disable(self, source_id: str, task: TaskSpec, *, reason: str) -> TaskEdit:
        """Leave the task out of the training runs that pin their edits after this."""
        return self._write(source_id, task, EditAction.DISABLE, reason, lambda _: None)

    def replace(self, source_id: str, task: TaskSpec, fix: Callable[[TaskSpec], TaskSpec], *, reason: str) -> TaskEdit:
        """Replace the task with ``fix(task)``.

        ``task`` is the task in the locked set. ``fix`` receives it with an earlier replacement applied, and
        runs again when another writer edits the task first, so it must be safe to repeat.
        """

        def fixed(existing: TaskEdit | None) -> str:
            replaced = existing is not None and existing.action == EditAction.REPLACE
            current = apply_replacement(existing, task) if replaced else task
            result = TaskSpec.model_validate(fix(current).model_dump(mode="json"))
            if (result.id, result.source) != (task.id, task.source):
                raise ValueError(f"A fix cannot change the id or source of {task.id}")
            if result == current:
                raise ValueError(f"The fix does not change {task.id}")
            return result.model_dump_json()

        return self._write(source_id, task, EditAction.REPLACE, reason, fixed)

    def withdraw(self, source_id: str, task: TaskSpec, *, reason: str) -> TaskEdit:
        """Return the task to what the locked set holds."""
        return self._write(source_id, task, EditAction.WITHDRAWN, reason, lambda _: None)

    def _write(
        self,
        source_id: str,
        task: TaskSpec,
        action: EditAction,
        reason: str,
        fixed: Callable[[TaskEdit | None], str | None],
    ) -> TaskEdit:
        if not reason:
            raise ValueError("An edit requires a reason")
        key = (source_id, task.source.revision, task.source.row)
        if (author := launch_user()) is None:
            raise ValueError("An edit requires an author, and no launch user is set")

        def attempt() -> TaskEdit:
            with self._store.transaction(message=f"{action} {task.id}: {reason}", author=author) as transaction:
                row = transaction.read(TASK_EDITS_TABLE, [key]).get(key)
                edit = TaskEdit(
                    source_id=source_id,
                    source_revision=task.source.revision,
                    source_row=task.source.row,
                    task_id=task.id,
                    action=action,
                    original=task.model_dump_json(),
                    fixed=fixed(TaskEdit.model_validate(row) if row is not None else None),
                    reason=reason,
                    author=author,
                    edited_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
                transaction.table(TASK_EDITS_TABLE).add(edit.model_dump(mode="json"))
            return edit

        return retry_with_backoff(
            attempt,
            retryable=lambda error: isinstance(error, RowConflict),
            max_attempts=WRITE_ATTEMPTS,
            backoff=_WRITE_BACKOFF,
            operation=f"edit {task.id}",
        )


def _read(view: ReadView, source_ids: Iterable[str]) -> tuple[TaskEdit, ...]:
    if TASK_EDITS_TABLE not in view.table_names():
        return ()
    rows = view.iter_rows(
        TASK_EDITS_TABLE, columns=list(TaskEdit.model_fields), where=[("source_id", "in", sorted(source_ids))]
    )
    edits = (TaskEdit.model_validate(row) for row in rows)
    return tuple(edit for edit in edits if edit.action != EditAction.WITHDRAWN)


def _edits_sha256(edits: Iterable[TaskEdit]) -> str:
    return canonical_sha256({"edits": [edit.model_dump(mode="json") for edit in edits]})


def current_edits(root: str, source_ids: Iterable[str]) -> tuple[TaskEdit, ...]:
    """The active edits of the given sources at this moment."""
    return _read(ReadView(root), source_ids)


def pin_edits(root: str, source_ids: Iterable[str], commit_id: str | None = None) -> TaskEditsPin | None:
    """Pin the active edits of the given sources at a commit, or at this moment when it is ``None``.

    Returns ``None`` when the sources have no active edit.
    """
    view = ReadView(root) if commit_id is None else ReadView.at(root, commit_id)
    edits = _read(view, source_ids)
    if not edits:
        return None
    return TaskEditsPin(root=root, commit_id=view.token.commit_id, sha256=_edits_sha256(edits))


def pinned_edits(pin: TaskEditsPin, source_ids: Iterable[str]) -> tuple[TaskEdit, ...]:
    edits = _read(ReadView.at(pin.root, pin.commit_id), source_ids)
    if _edits_sha256(edits) != pin.sha256:
        raise ValueError(f"The task edits at {pin.commit_id} in {pin.root} differ from their pin")
    return edits


def statement_sha256(task: TaskSpec) -> str | None:
    """Hash the last user message with its whitespace normalized, or return ``None`` when there is none."""
    users = [event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"]
    return hashlib.sha256(" ".join(users[-1].split()).encode()).hexdigest() if users else None


@dataclass(frozen=True)
class MatchedEdits:
    """The edits whose tasks a training set holds, by task ID, and the task IDs of the other edits."""

    by_task_id: Mapping[str, TaskEdit]
    not_in_set: tuple[str, ...] = ()

    @classmethod
    def match(cls, edits: Iterable[TaskEdit], tasks: Iterable[tuple[str, TaskSpec]]) -> "MatchedEdits":
        """Find each edit's task among ``(source ID, task)`` pairs.

        A row of the same source revision is the same raw row, so it matches directly. In a new revision the row
        number means nothing, and the edit matches the only task of its source with its old or new prompt.
        """
        by_row = {(edit.source_id, edit.source_revision, edit.source_row): edit for edit in edits}
        by_task_id: dict[str, TaskEdit] = {}
        statements: dict[tuple[str, str], list[str]] = defaultdict(list)
        for source_id, task in tasks:
            if (edit := by_row.pop((source_id, task.source.revision, task.source.row), None)) is not None:
                by_task_id[task.id] = edit
            elif (digest := statement_sha256(task)) is not None:
                statements[source_id, digest].append(task.id)
        not_in_set = []
        for edit in by_row.values():
            versions = [TaskSpec.model_validate_json(raw) for raw in (edit.original, edit.fixed) if raw is not None]
            candidates = {
                task_id
                for task in versions
                for task_id in statements.get((edit.source_id, statement_sha256(task) or ""), ())
            }
            if len(candidates) == 1 and (task_id := candidates.pop()) not in by_task_id:
                by_task_id[task_id] = edit
            else:
                not_in_set.append(edit.task_id)
        return cls(by_task_id, tuple(not_in_set))

    def apply(self, task: TaskSpec) -> tuple[EditOutcome, TaskSpec | None]:
        """Apply the edit of a matched task. ``None`` leaves the task out of the set."""
        edit = self.by_task_id[task.id]
        if edit.action == EditAction.DISABLE:
            original = TaskSpec.model_validate_json(edit.original)
            unchanged = task.model_copy(update={"id": original.id, "source": original.source}) == original
            return EditOutcome.DISABLED if unchanged else EditOutcome.DISABLED_CHANGED_TASK, None
        try:
            fixed = apply_replacement(edit, task)
        except EditConflict:
            return EditOutcome.CONFLICT, None
        return EditOutcome.ALREADY_FIXED if fixed == task else EditOutcome.REPLACED, fixed
