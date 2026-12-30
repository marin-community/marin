# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Store fixes to single tasks and match them to the tasks of a training set.

A locked task set never changes. An edit is one row in a FineStore table that names a task by where its raw
row came from, and either disables the task or replaces some of its fields:

    with TaskEdits.open(root) as edits:
        edits.replace(source_id, task, fix_answer, reason="the smallest n is 100000")
        edits.disable(source_id, other, reason="the text does not fix the area ratio")

The latest edit of a task wins, also when an earlier one names the task in another source revision. Disabling a
replaced task thus withdraws a bad fix.
``pin_edits`` fixes the edits a training run reads, and ``MatchedEdits`` applies them.
"""

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from operator import itemgetter

import pyarrow as pa
from finestore.layout import OnConflict, SystemColumns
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
    # A later edit names the same task in another source revision.
    SUPERSEDED = "superseded"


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

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source_id, self.source_revision, self.source_row)


TASK_EDITS_SCHEMA = pa.schema([pa.field(name, pa.string(), nullable=name == "fixed") for name in TaskEdit.model_fields])


def _key(source_id: str, task: TaskSpec) -> tuple[str, str, str]:
    return (source_id, task.source.revision, task.source.row)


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

        ``task`` is the task in the locked set. ``fix`` receives it with its current replacement applied, also when
        that replacement names an earlier source revision. ``fix`` runs again when another writer edits the task
        first, so it must be safe to repeat.
        """

        def fixed(existing: TaskEdit | None) -> str:
            current = self._inherited(source_id, task, existing)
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

    def _inherited(self, source_id: str, task: TaskSpec, own: TaskEdit | None) -> TaskSpec:
        """The task with its current replacement applied. ``own`` is the edit of its row in the open transaction."""
        edits = list(stored_edits(self._store.root, (source_id,)))
        if own is not None and own not in edits:
            # Another writer committed it after that read.
            edits = [*(edit for edit in edits if edit.key != own.key), own]
        matched = MatchedEdits.match(edits, [(source_id, task)])
        if task.id not in matched.by_task_id:
            return task
        _, current = matched.apply(task)
        return current if current is not None else task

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
        key = _key(source_id, task)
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
        TASK_EDITS_TABLE,
        columns=[*TaskEdit.model_fields, SystemColumns.COMMIT],
        where=[("source_id", "in", sorted(source_ids))],
    )
    # Writers' clocks can disagree, so the order of the commits decides which edit is the latest.
    committed = sorted(((row.pop(SystemColumns.COMMIT), row) for row in rows), key=itemgetter(0))
    return tuple(TaskEdit.model_validate(row) for _, row in committed)


def stored_edits(root: str, source_ids: Iterable[str], commit_id: str | None = None) -> tuple[TaskEdit, ...]:
    """The edits of the given sources at a commit, or at this moment when it is ``None``.

    The earliest commit comes first. Withdrawn edits are included.
    """
    return _read(_view(root, commit_id), source_ids)


def _view(root: str, commit_id: str | None) -> ReadView:
    return ReadView(root) if commit_id is None else ReadView.at(root, commit_id)


def pin_edits(root: str, source_ids: Iterable[str], commit_id: str | None = None) -> TaskEditsPin | None:
    """Pin the edits of the given sources at a commit, or at this moment when it is ``None``.

    Returns ``None`` when the sources have no active edit.
    """
    view = _view(root, commit_id)
    edits = _read(view, source_ids)
    if all(edit.action == EditAction.WITHDRAWN for edit in edits):
        return None
    sha256 = canonical_sha256({"edits": [edit.model_dump(mode="json") for edit in edits]})
    return TaskEditsPin(root=root, commit_id=view.token.commit_id, sha256=sha256)


def statement_sha256(task: TaskSpec) -> str | None:
    """Hash the last user message with its whitespace normalized, or return ``None`` when there is none."""
    users = [event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"]
    return hashlib.sha256(" ".join(users[-1].split()).encode()).hexdigest() if users else None


@dataclass(frozen=True)
class MatchedEdits:
    """The edit of each edited task in a training set, by task ID, and the task IDs of the edits that do not apply."""

    by_task_id: Mapping[str, TaskEdit]
    not_in_set: tuple[str, ...] = ()
    superseded: tuple[str, ...] = ()

    @classmethod
    def match(cls, edits: Iterable[TaskEdit], tasks: Iterable[tuple[str, TaskSpec]]) -> "MatchedEdits":
        """Find each edit's task among ``(source ID, task)`` pairs. ``edits`` are in commit order.

        In the edit's own source revision, only its row matches. In another revision the row number means nothing,
        and the edit matches the only task of its source with its old or new prompt. When several edits match one
        task, the latest one wins.
        """
        edits = tuple(edits)
        order = {edit.key: index for index, edit in enumerate(edits)}
        by_row = {edit.key: edit for edit in edits}
        matches: dict[str, list[TaskEdit]] = defaultdict(list)
        statements: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        for source_id, task in tasks:
            if (edit := by_row.pop(_key(source_id, task), None)) is not None:
                matches[task.id].append(edit)
            if (digest := statement_sha256(task)) is not None:
                statements[source_id, digest].append((task.source.revision, task.id))
        not_in_set = []
        for edit in by_row.values():
            versions = [TaskSpec.model_validate_json(raw) for raw in (edit.original, edit.fixed) if raw is not None]
            candidates = {
                task_id
                for task in versions
                for revision, task_id in statements.get((edit.source_id, statement_sha256(task) or ""), ())
                if revision != edit.source_revision
            }
            if len(candidates) == 1:
                matches[candidates.pop()].append(edit)
            elif edit.action != EditAction.WITHDRAWN:
                not_in_set.append(edit.task_id)
        by_task_id, superseded = {}, []
        for task_id, competing in matches.items():
            *earlier, latest = sorted(competing, key=lambda edit: order[edit.key])
            superseded += [edit.task_id for edit in earlier if edit.action != EditAction.WITHDRAWN]
            if latest.action != EditAction.WITHDRAWN:
                by_task_id[task_id] = latest
        return cls(by_task_id, tuple(not_in_set), tuple(superseded))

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
