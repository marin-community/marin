# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rollout summaries and on-demand text matches for a pinned FineStore snapshot."""

import json
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, NotRequired, TypedDict, cast

import pyarrow as pa
import pyarrow.compute as pc
from finestore.commit import read_snapshot_at, validate_archive
from finestore.layout import FORMAT_VERSION, FineStoreLayout, FormatVersionError, HeadMetadata
from finestore.merge import newest_rows
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    RolloutAttempt,
    RolloutConversation,
    RolloutRecord,
)
from rigging.filesystem.storage_path import StoragePath

from .query_contract import RolloutSort, RolloutTaskSort

INDEX_IDLE_TIMEOUT = 30 * 60
INDEX_MAX_PAGES = 393_216  # 1.5 GiB at SQLite's 4 KiB page size.
SEARCH_COUNT = 3
_CONVERSATION_BATCH_SIZE = 64
_CONVERSATION_READERS = 4
_CONVERSATION_SHARD_BUFFER_BYTES = 32 * 1024 * 1024
SNIPPET_CONTEXT = 55
_CLOUD_BUCKET = re.compile(r"[a-z0-9][a-z0-9._-]+")
_MESSAGE_PREFIX = "messages.list.element."
_COUNT_COLUMNS = (
    _MESSAGE_PREFIX + "generation.response_token_ids",
    _MESSAGE_PREFIX + "message.tool_calls.list.element.id",
)
_TEXT_COLUMNS = tuple(
    _MESSAGE_PREFIX + field
    for field in (
        "message.content",
        "message.content_json",
        "message.tool_calls.list.element.name",
        "message.tool_calls.list.element.arguments_json",
        "generation.response_text",
        "invalid_message_json",
    )
)
_SCHEMA = """
CREATE TABLE attempts (
    id INTEGER PRIMARY KEY,
    attempt_id TEXT NOT NULL, rollout_id TEXT NOT NULL, task_id TEXT NOT NULL,
    phase TEXT NOT NULL, evaluation TEXT, step INTEGER, outcome TEXT NOT NULL, reward REAL,
    harness TEXT NOT NULL, retry_index INTEGER NOT NULL, stop_reason TEXT NOT NULL, finished_at_ms INTEGER NOT NULL,
    group_id TEXT NOT NULL, repetition_index INTEGER NOT NULL, error_type TEXT, conversation_seconds REAL,
    generated_tokens INTEGER NOT NULL DEFAULT 0, longest_response_tokens INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0
);
CREATE VIEW task_attempts AS
    SELECT *, dense_rank() OVER (
        PARTITION BY task_id, phase, evaluation ORDER BY attempt_id, group_id, repetition_index
    ) AS sample FROM attempts;
"""

type JsonPath = tuple[str | int, ...]
type SearchField = tuple[JsonPath, str]
type RunLookup = tuple[str, str | None, str | None]


class TaskKey(NamedTuple):
    task_id: str
    phase: str
    evaluation: str | None


@dataclass(frozen=True)
class RolloutCounts:
    generated_tokens: int
    longest_response_tokens: int
    tool_calls: int


class RolloutMatch(TypedDict):
    conversation_index: int
    path: list[str | int]
    snippet: str


class _SearchCall(TypedDict, total=False):
    name: str
    arguments_json: str


class _SearchMessage(TypedDict, total=False):
    content: str | None
    content_json: str | None
    tool_calls: list[_SearchCall] | None


class _SearchGeneration(TypedDict, total=False):
    response_text: str | None


class _SearchEntry(TypedDict, total=False):
    message: _SearchMessage | None
    generation: _SearchGeneration | None
    invalid_message_json: str | None


class SearchHit(NamedTuple):
    attempt_id: str
    rollout_id: str
    conversation_index: int
    path: str
    snippet: str


class RolloutRow(TypedDict):
    attempt_id: str
    rollout_id: str
    task_id: str
    phase: str
    evaluation: str | None
    step: int | None
    outcome: str
    reward: float | None
    harness: str
    retry_index: int
    sample: int | None
    error_type: str | None
    conversation_seconds: float | None
    stop_reason: str
    finished_at_ms: int
    generated_tokens: int
    longest_response_tokens: int
    tool_calls: int
    match: NotRequired[RolloutMatch]


class RolloutPage(TypedDict):
    state: Literal["ready"]
    total: int
    rows: list[RolloutRow]


class TaskRow(TypedDict):
    task_id: str
    phase: str
    evaluation: str | None
    samples: int
    retries: int
    attempts: int
    failures: int
    longest_response_tokens: int
    conversation_seconds: float | None
    measured: int


class TaskPage(TypedDict):
    state: Literal["ready"]
    total: int
    rows: list[TaskRow]


def archive_path(value: object) -> StoragePath | None:
    """Parse a GCS or S3 archive root, returning None for unsupported paths."""
    if not isinstance(value, str):
        return None
    if any(char.isspace() or ord(char) < 32 or char in "%?#\\" for char in value) or "::" in value:
        return None
    path = StoragePath(value)
    if (
        path.scheme not in ("gs", "s3")
        or not _CLOUD_BUCKET.fullmatch(path.bucket)
        or not path.segments
        or {".", ".."}.intersection(path.segments)
    ):
        return None
    return path


def _require_archive_member(root: StoragePath, uri: str) -> None:
    path = archive_path(uri)
    if path is None or path == root or str(path) != uri or not path.is_relative_to(root):
        raise ValueError("FineStore reference must be inside the selected archive.")


def open_archive(root: StoragePath, *, commit_id: str | None = None) -> ReadView | None:
    """Pin a snapshot and check that its files belong to the selected archive."""
    layout = FineStoreLayout(str(root))
    head = None
    if commit_id is None:
        try:
            head = HeadMetadata.model_validate_json(StoragePath(layout.head_path).read_bytes())
        except FileNotFoundError:
            validate_archive(layout)
            return None
        if head.format_version != FORMAT_VERSION:
            raise FormatVersionError(layout.root, found=head.format_version)
        commit_id = head.commit_id
    manifest_path = layout.manifest_path(commit_id)
    if head is not None and head.manifest_path != manifest_path:
        raise ValueError("FineStore HEAD must reference the manifest for its commit.")
    _require_archive_member(root, manifest_path)
    snapshot = read_snapshot_at(layout, commit_id)
    if snapshot.manifest.commit_id != commit_id or (head is not None and snapshot.manifest.sequence != head.sequence):
        raise ValueError("FineStore manifest does not match the selected commit.")
    for table in snapshot.manifest.tables.values():
        _require_archive_member(root, table.metadata_path)
        for shard in table.shards:
            _require_archive_member(root, shard.path)
    return ReadView(layout.root, snapshot)


def read_rollout(view: ReadView, *, attempt_id: str, rollout_id: str) -> RolloutRecord | None:
    """Read one rollout from the given snapshot."""
    attempt = view.point(ROLLOUT_ATTEMPTS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id)
    if attempt is None:
        return None
    where = [("attempt_id", "==", attempt_id), ("rollout_id", "==", rollout_id)]
    with closing(view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE, where=where)) as rows:
        return RolloutRecord(
            RolloutAttempt.model_validate(attempt),
            tuple(RolloutConversation.model_validate(row) for row in rows),
        )


def rollout_counts(conversations: Sequence[RolloutConversation]) -> RolloutCounts:
    """Derive detail counters from the assembled conversations."""
    tokens = longest = calls = 0
    for conversation in conversations:
        for entry in conversation.messages:
            if entry.generation is not None:
                length = len(entry.generation.response_token_ids)
                tokens += length
                longest = max(longest, length)
            if entry.message is not None and entry.message.tool_calls:
                calls += len(entry.message.tool_calls)
    return RolloutCounts(tokens, longest, calls)


def _json_search_text(text: str) -> Iterator[str]:
    # SkyRL wraps provider argument strings in another layer of JSON.
    if text.startswith('"'):
        try:
            text = json.loads(text)
        except ValueError:
            pass
    yield text
    if "\\" not in text:
        return

    # Decode escapes in structured content so a quoted command can match as written.
    try:
        values = [json.loads(text)]
    except (ValueError, RecursionError):
        return
    while values:
        match values.pop():
            case str(value):
                yield value
            case dict() as obj:
                values.extend(obj.values())
            case list() as items:
                values.extend(items)


def _search_fields(messages: Sequence[_SearchEntry]) -> Iterator[SearchField]:
    for index, entry in enumerate(messages):
        path = ("messages", index)
        if message := entry.get("message"):
            if content := message.get("content"):
                yield (*path, "message", "content"), content
            if content_json := message.get("content_json"):
                for text in _json_search_text(content_json):
                    yield (*path, "message", "content_json"), text
            for call_index, call in enumerate(message.get("tool_calls") or ()):
                call_path = (*path, "message", "tool_calls", call_index)
                if name := call.get("name"):
                    yield (*call_path, "name"), name
                if arguments := call.get("arguments_json"):
                    for text in _json_search_text(arguments):
                        yield (*call_path, "arguments_json"), text
        if (generation := entry.get("generation")) and (text := generation.get("response_text")):
            yield (*path, "generation", "response_text"), text
        if invalid := entry.get("invalid_message_json"):
            for text in _json_search_text(invalid):
                yield (*path, "invalid_message_json"), text


def conversation_seconds(attempt: RolloutAttempt) -> float | None:
    """Return the measured span of model calls, including gaps between turns."""
    return next((metric.value for metric in attempt.metrics if metric.name == "timing/conversation"), None)


def _index_attempt(db: sqlite3.Connection, attempt: RolloutAttempt) -> int:
    row_id = db.execute(
        """INSERT INTO attempts (
            attempt_id, rollout_id, task_id, phase, evaluation, step, outcome, reward,
            harness, retry_index, stop_reason, finished_at_ms, group_id, repetition_index,
            error_type, conversation_seconds
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            attempt.attempt_id,
            attempt.rollout_id,
            attempt.task_id,
            attempt.phase,
            attempt.evaluation,
            attempt.evaluation_step if attempt.phase == "eval" else attempt.policy_step,
            attempt.outcome.status,
            attempt.outcome.reward,
            attempt.harness,
            attempt.retry_index,
            attempt.stop_reason,
            attempt.finished_at_ms,
            attempt.group_id,
            attempt.repetition_index,
            attempt.failure.exception_type if attempt.failure else None,
            conversation_seconds(attempt),
        ),
    ).lastrowid
    assert row_id is not None
    return row_id


def _nested_list_lengths(messages: pa.Array, fields: tuple[str, ...]) -> list[int]:
    values = messages
    for field in fields:
        if not pa.types.is_struct(values.type) or values.type.get_field_index(field) < 0:
            return [0] * len(messages)
        values = pc.struct_field(values, field)
    return pc.fill_null(pc.list_value_length(values), 0).to_pylist()


def _conversation_counts(rows: pa.RecordBatch) -> pa.RecordBatch:
    totals = [0] * rows.num_rows
    longest = [0] * rows.num_rows
    tool_counts = [0] * rows.num_rows
    if "messages" in rows.column_names:
        lists = rows["messages"]
        messages = pc.list_flatten(lists)
        parents = pc.list_parent_indices(lists).to_pylist()
        responses = _nested_list_lengths(messages, ("generation", "response_token_ids"))
        tools = _nested_list_lengths(messages, ("message", "tool_calls"))
        for parent, response, calls in zip(parents, responses, tools, strict=True):
            totals[parent] += response
            longest[parent] = max(longest[parent], response)
            tool_counts[parent] += calls
    return pa.record_batch(
        {
            "generated_tokens": pa.array(totals, type=pa.int64()),
            "longest_response_tokens": pa.array(longest, type=pa.int64()),
            "tool_calls": pa.array(tool_counts, type=pa.int64()),
        }
    )


def _summarize_conversations(
    view: ReadView, columns: Sequence[str], summarize: Callable[[pa.RecordBatch], pa.RecordBatch]
) -> pa.Table | None:
    fragments = view.projected_fragments(
        ROLLOUT_CONVERSATIONS_TABLE,
        columns=columns,
        batch_size=_CONVERSATION_BATCH_SIZE,
        max_shard_buffer_bytes=_CONVERSATION_SHARD_BUFFER_BYTES,
    )

    def summarize_fragment(fragment: Generator[tuple[pa.RecordBatch, pa.RecordBatch], None, None]) -> pa.Table | None:
        compact = []
        with closing(fragment):
            for rows, identity in fragment:
                values = summarize(rows)
                compact.append(
                    pa.record_batch(
                        [*identity.columns, *values.columns], names=[*identity.column_names, *values.column_names]
                    )
                )
        return pa.Table.from_batches(compact) if compact else None

    with ThreadPoolExecutor(max_workers=_CONVERSATION_READERS) as executor:
        parts = [part for part in executor.map(summarize_fragment, fragments) if part is not None]
    if not parts:
        return None
    return newest_rows(
        pa.concat_tables(parts, promote_options="permissive"), view.primary_key(ROLLOUT_CONVERSATIONS_TABLE)
    )


def _build_summary(view: ReadView, db: sqlite3.Connection) -> None:
    db.execute("PRAGMA page_size = 4096")
    db.execute(f"PRAGMA max_page_count = {INDEX_MAX_PAGES}")
    db.executescript(_SCHEMA)
    conversations = _summarize_conversations(view, _COUNT_COLUMNS, _conversation_counts)
    with db:
        ids = {
            (row["attempt_id"], row["rollout_id"]): _index_attempt(db, RolloutAttempt.model_validate(row))
            for row in view.iter_rows(ROLLOUT_ATTEMPTS_TABLE)
        }
        if conversations is not None:
            db.executemany(
                """UPDATE attempts SET generated_tokens = generated_tokens + ?,
                   longest_response_tokens = max(longest_response_tokens, ?), tool_calls = tool_calls + ?
                   WHERE id = ?""",
                (
                    (row["generated_tokens"], row["longest_response_tokens"], row["tool_calls"], row_id)
                    for row in conversations.to_pylist()
                    if (row_id := ids.get((row["attempt_id"], row["rollout_id"]))) is not None
                ),
            )


def _snippet(text: str, term: str) -> str:
    folded = text.casefold()
    start = folded.index(term)
    end = start + len(term)
    if len(folded) != len(text):
        # Case folding can expand one character, such as ß into ss.
        offset = 0
        first = start
        for index, char in enumerate(text):
            stop = offset + len(char.casefold())
            if offset <= start < stop:
                first = index
            if offset < end <= stop:
                start, end = first, index + 1
                break
            offset = stop
    left, right = max(0, start - SNIPPET_CONTEXT), min(len(text), end + SNIPPET_CONTEXT)
    return ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")


def _conversation_matches(rows: pa.RecordBatch, term: str) -> pa.RecordBatch:
    paths: list[str | None] = []
    snippets: list[str | None] = []
    conversations = (
        cast(list[list[_SearchEntry]], rows["messages"].to_pylist())
        if "messages" in rows.column_names
        else [[] for _ in range(rows.num_rows)]
    )
    for messages in conversations:
        match = next(((path, body) for path, body in _search_fields(messages) if term in body.casefold()), None)
        if match is None:
            paths.append(None)
            snippets.append(None)
        else:
            path, body = match
            paths.append(json.dumps(path))
            snippets.append(_snippet(body, term).encode("utf-8", errors="backslashreplace").decode("utf-8"))
    return pa.record_batch({"path": pa.array(paths, type=pa.string()), "snippet": pa.array(snippets, type=pa.string())})


def _find_rollout_matches(view: ReadView, term: str) -> tuple[SearchHit, ...]:
    conversations = _summarize_conversations(view, _TEXT_COLUMNS, lambda rows: _conversation_matches(rows, term))
    if conversations is None:
        return ()
    matches: dict[tuple[str, str], SearchHit] = {}
    for row in conversations.to_pylist():
        if row["path"] is not None:
            key = (row["attempt_id"], row["rollout_id"])
            previous = matches.get(key)
            if previous is None or row["conversation_index"] < previous.conversation_index:
                matches[key] = SearchHit(*key, row["conversation_index"], row["path"], row["snippet"])
    return tuple(matches.values())


def _rollout_row(hit: sqlite3.Row, searched: bool) -> RolloutRow:
    row = RolloutRow(
        attempt_id=hit["attempt_id"],
        rollout_id=hit["rollout_id"],
        task_id=hit["task_id"],
        phase=hit["phase"],
        evaluation=hit["evaluation"],
        step=hit["step"],
        outcome=hit["outcome"],
        reward=hit["reward"],
        harness=hit["harness"],
        retry_index=hit["retry_index"],
        sample=hit["sample"],
        error_type=hit["error_type"],
        conversation_seconds=hit["conversation_seconds"],
        stop_reason=hit["stop_reason"],
        finished_at_ms=hit["finished_at_ms"],
        generated_tokens=hit["generated_tokens"],
        longest_response_tokens=hit["longest_response_tokens"],
        tool_calls=hit["tool_calls"],
    )
    if searched:
        row["match"] = RolloutMatch(
            conversation_index=hit["conversation_index"], path=json.loads(hit["path"]), snippet=hit["snippet"]
        )
    return row


def task_page(
    path: Path, *, term: str, sort: RolloutTaskSort, order: Literal["asc", "desc"], offset: int, limit: int
) -> TaskPage:
    """Rank tasks across the snapshot. Each sample keeps its number through retries."""
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.create_function("casefold", 1, str.casefold)
        groups = """WHERE (? = '' OR instr(casefold(task_id), ?)) GROUP BY task_id, phase, evaluation"""
        terms = (term, term.casefold())
        [total] = db.execute(f"SELECT count(*) FROM (SELECT 1 FROM attempts {groups})", terms).fetchone()
        selected = db.execute(
            f"""SELECT task_id, phase, evaluation, max(sample) AS samples, count(*) AS attempts,
                       sum(retry_index > 0) AS retries, sum(outcome != 'graded' OR error_type IS NOT NULL) AS failures,
                       max(longest_response_tokens) AS longest_response_tokens,
                       max(conversation_seconds) AS conversation_seconds, count(conversation_seconds) AS measured
                FROM task_attempts {groups}
                ORDER BY {sort.value} {order} NULLS LAST, task_id, phase, evaluation LIMIT ? OFFSET ?""",
            (*terms, limit, offset),
        )
        return {"state": "ready", "total": total, "rows": [cast(TaskRow, dict(row)) for row in selected]}


def rollout_page(
    path: Path,
    *,
    matches: tuple[SearchHit, ...] | None,
    sort: RolloutSort,
    order: Literal["asc", "desc"],
    offset: int,
    limit: int,
    task: TaskKey | None = None,
) -> RolloutPage:
    """Page the summary or its text matches in a stable sort order."""
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        joins = ""
        extra_columns = ""
        if matches is not None:
            db.execute(
                """CREATE TEMP TABLE hits (
                    attempt_id TEXT, rollout_id TEXT, conversation_index INTEGER, path TEXT, snippet TEXT,
                    PRIMARY KEY (attempt_id, rollout_id)
                ) WITHOUT ROWID"""
            )
            db.executemany("INSERT INTO hits VALUES (?, ?, ?, ?, ?)", matches)
            joins = "JOIN hits USING (attempt_id, rollout_id)"
            extra_columns = ", hits.conversation_index, hits.path, hits.snippet"
        source = "attempts"
        where = ""
        if task is not None:
            source = "task_attempts"
            where = "WHERE task_id = ? AND phase = ? AND evaluation IS ?"
        else:
            extra_columns += ", NULL AS sample"
        filters = task or ()
        [total] = db.execute(f"SELECT count(*) FROM {source} {joins} {where}", filters).fetchone()
        selected = db.execute(
            f"""SELECT a.* {extra_columns} FROM {source} AS a {joins} {where}
                ORDER BY {sort.value} {order} NULLS LAST, a.retry_index, a.id LIMIT ? OFFSET ?""",
            (*filters, limit, offset),
        )
        return {"state": "ready", "total": total, "rows": [_rollout_row(hit, matches is not None) for hit in selected]}


class RolloutSummary:
    """Keep a pinned snapshot, its compact summary, and recent search matches."""

    def __init__(self, view: ReadView):
        self.view = view
        assert view.token is not None
        self.commit_id = view.token.commit_id
        self.directory = TemporaryDirectory(prefix="hublot-rollouts-")
        self.path = Path(self.directory.name) / "index.sqlite3"
        self._search_lock = threading.Lock()
        self._searches: OrderedDict[str, Future[tuple[SearchHit, ...]]] = OrderedDict()
        try:
            with closing(sqlite3.connect(self.path)) as db:
                _build_summary(view, db)
                self.has_timing = (
                    db.execute("SELECT 1 FROM attempts WHERE conversation_seconds IS NOT NULL LIMIT 1").fetchone()
                    is not None
                )
        except BaseException:
            self.directory.cleanup()
            raise

    def start_search(self, term: str, executor: ThreadPoolExecutor) -> tuple[Future[tuple[SearchHit, ...]], bool]:
        """Return the active search and whether it answers this term."""
        with self._search_lock:
            if term in self._searches:
                self._searches.move_to_end(term)
                return self._searches[term], True
            for future in self._searches.values():
                if not future.done():
                    return future, False
            if len(self._searches) >= SEARCH_COUNT:
                self._searches.popitem(last=False)
            future = executor.submit(_find_rollout_matches, self.view, term)
            self._searches[term] = future
            return future, True

    def forget_search(self, term: str, started: Future[tuple[SearchHit, ...]]) -> None:
        with self._search_lock:
            if self._searches.get(term) is started:
                self._searches.pop(term)


@dataclass
class _IndexBuild:
    key: RunLookup
    future: Future[RolloutSummary | None]
    accessed: float

    def prepared(self) -> RolloutSummary | None:
        if self.future.done() and self.future.exception() is None:
            return self.future.result()
        return None

    def matches(self, key: RunLookup) -> bool:
        if self.key == key:
            return True
        # A list opened at HEAD gains a pinned URL as soon as the first page arrives.
        if self.key[:2] == key[:2] and key[2] is not None:
            index = self.prepared()
            return index is not None and index.commit_id == key[2]
        return False


class RolloutIndexes:
    """Share a single summary across lists, task rankings and details for the same snapshot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hublot-rollouts")
        self.search_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hublot-rollout-search")
        self._current: _IndexBuild | None = None

    def start(
        self, key: RunLookup, build: Callable[[], RolloutSummary | None]
    ) -> tuple[Future[RolloutSummary | None], bool]:
        """Return the active future and whether it belongs to the requested snapshot."""
        with self._lock:
            now = time.monotonic()
            current = self._current
            if current is not None:
                if not current.future.done():
                    return current.future, current.key == key
                if now - current.accessed < INDEX_IDLE_TIMEOUT and current.matches(key):
                    current.accessed = now
                    return current.future, True
            self._current = _IndexBuild(key, self._executor.submit(build), now)
            return self._current.future, True

    def prepared_view(self, key: RunLookup) -> ReadView | None:
        with self._lock:
            current = self._current
            if current and time.monotonic() - current.accessed < INDEX_IDLE_TIMEOUT and current.matches(key):
                if index := current.prepared():
                    return index.view
        return None

    def forget(self, started: Future[RolloutSummary | None]) -> None:
        with self._lock:
            if self._current and self._current.future is started:
                self._current = None
