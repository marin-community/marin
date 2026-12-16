# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rollout summaries and on-demand text matches for a pinned FineStore snapshot."""

import json
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, NotRequired, TypedDict, cast

import pyarrow as pa
import pyarrow.compute as pc
from finestore.merge import newest_rows
from finestore.reader import ReadView, ShardBatch
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, ROLLOUT_CONVERSATIONS_TABLE, RolloutAttempt

from .archive import before_compaction
from .query_contract import RolloutSort, RolloutTaskSort

MAX_READY_INDEXES = 2
INDEX_IDLE_TIMEOUT = 30 * 60
INDEX_MAX_PAGES = 393_216  # 1.5 GiB at SQLite's 4 KiB page size.
SEARCH_COUNT = 3
_BATCH_SIZE = 64
_SHARD_READERS = 4
SNIPPET_CONTEXT = 55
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
        PARTITION BY task_id, phase, evaluation ORDER BY step, attempt_id, group_id, repetition_index
    ) AS sample FROM attempts;
"""

type JsonPath = tuple[str | int, ...]
type SearchField = tuple[JsonPath, str]


class RunLookup(NamedTuple):
    run: str
    date: str | None
    commit_id: str | None


class TaskKey(NamedTuple):
    task_id: str
    phase: str
    evaluation: str | None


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
    submission_failures: int
    longest_response_tokens: int
    conversation_seconds: float | None
    measured: int


class TaskPage(TypedDict):
    state: Literal["ready"]
    total: int
    rows: list[TaskRow]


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
    """Insert the attempt and return its SQLite row ID for the conversation counts."""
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


class ArchiveTables:
    """Projected rows and their snapshot for incremental refresh."""

    view: ReadView
    commit_id: str
    tables: dict[str, pa.Table | None]


def summary_rows(
    view: ReadView,
    table: str,
    columns: Sequence[str],
    summarize: Callable[[pa.RecordBatch], pa.RecordBatch],
    previous: ArchiveTables | None = None,
    *,
    attempt_id: str | None = None,
) -> pa.Table | None:
    # Compaction preserves row versions. A newer shard can contain corrections
    # alongside old rows, so include the cached winners in the same version merge.
    parts = []
    through = -1
    if previous is not None:
        old = previous.view.table_content_version(table)
        new = view.table_content_version(table)
        if replace(old, row_commit_upper_bound=new.row_commit_upper_bound) == new and (
            old.row_commit_upper_bound <= new.row_commit_upper_bound
        ):
            prior = previous.tables[table]
            if old == new:
                return prior
            if prior is not None:
                parts.append(prior)
            through = old.row_commit_upper_bound

    def changed_shards(source: ReadView, after: int) -> Iterator[Generator[ShardBatch]]:
        batches = source.shard_batches(table, columns=columns, batch_size=_BATCH_SIZE)
        for shard, batch in zip(source.list_shards(table), batches, strict=True):
            if shard.row_commit_upper_bound > after:
                yield batch

    def summarize_shard(shard: Generator[ShardBatch]) -> pa.Table | None:
        compact = []
        with closing(shard):
            for batch in shard:
                rows, identity = batch.rows, batch.identity
                if attempt_id is not None:
                    owned = pc.equal(identity["attempt_id"], attempt_id)
                    identity = identity.filter(owned)
                    if not identity.num_rows:
                        continue
                    rows = rows.filter(owned)
                values = summarize(rows)
                compact.append(
                    pa.record_batch(
                        [*identity.columns, *values.columns], names=[*identity.column_names, *values.column_names]
                    )
                )
        return pa.Table.from_batches(compact) if compact else None

    with ThreadPoolExecutor(max_workers=_SHARD_READERS) as executor:
        earlier = before_compaction(view, table, through)
        if earlier is not None:
            middle = earlier.table_content_version(table)
            end = view.table_content_version(table)
            if (
                through < middle.row_commit_upper_bound <= end.row_commit_upper_bound
                and replace(middle, row_commit_upper_bound=end.row_commit_upper_bound) == end
            ):
                try:
                    updates = list(filter(None, executor.map(summarize_shard, changed_shards(earlier, through))))
                except FileNotFoundError:
                    # The compacted snapshot can outlive its input files.
                    updates = None
                if updates is not None:
                    parts.extend(updates)
                    through = middle.row_commit_upper_bound
        parts.extend(filter(None, executor.map(summarize_shard, changed_shards(view, through))))
    if not parts:
        return None
    return newest_rows(pa.concat_tables(parts, promote_options="permissive"), view.primary_key(table))


def _build_summary(tables: dict[str, pa.Table | None], db: sqlite3.Connection) -> None:
    db.execute("PRAGMA page_size = 4096")
    db.execute(f"PRAGMA max_page_count = {INDEX_MAX_PAGES}")
    db.executescript(_SCHEMA)
    attempts = tables[ROLLOUT_ATTEMPTS_TABLE]
    conversations = tables[ROLLOUT_CONVERSATIONS_TABLE]
    if attempts is None:
        return
    with db:
        ids = {
            (row["attempt_id"], row["rollout_id"]): _index_attempt(db, RolloutAttempt.model_validate(row))
            for batch in attempts.to_batches(max_chunksize=_BATCH_SIZE)
            for row in batch.to_pylist()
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


def _find_rollout_matches(view: ReadView, term: str, attempt_id: str | None) -> tuple[SearchHit, ...]:
    conversations = summary_rows(
        view,
        ROLLOUT_CONVERSATIONS_TABLE,
        _TEXT_COLUMNS,
        lambda rows: _conversation_matches(rows, term),
        attempt_id=attempt_id,
    )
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
                       sum(retry_index > 0) AS retries,
                       sum(error_type IS NOT NULL OR outcome IN (
                           'submission_failure', 'invalid_task', 'infra_error'
                       )) AS failures,
                       sum(outcome = 'submission_failure') AS submission_failures,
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


class RolloutSummary(ArchiveTables):
    """Keep a pinned snapshot, its compact summary, and recent search matches."""

    def __init__(self, view: ReadView, previous: "RolloutSummary | None" = None, *, attempt_id: str | None = None):
        self.view = view
        self.attempt_id = attempt_id
        assert view.token is not None
        self.commit_id = view.token.commit_id
        attempt_fields = [
            name
            for name in RolloutAttempt.model_fields
            if name not in ("attempt_id", "rollout_id", "input_row", "grades", "artifacts")
        ]
        self.tables = {
            ROLLOUT_ATTEMPTS_TABLE: summary_rows(
                view, ROLLOUT_ATTEMPTS_TABLE, attempt_fields, lambda rows: rows, previous, attempt_id=attempt_id
            ),
            ROLLOUT_CONVERSATIONS_TABLE: summary_rows(
                view, ROLLOUT_CONVERSATIONS_TABLE, _COUNT_COLUMNS, _conversation_counts, previous, attempt_id=attempt_id
            ),
        }
        self.directory = TemporaryDirectory(prefix="hublot-rollouts-")
        self.path = Path(self.directory.name) / "index.sqlite3"
        self._search_lock = threading.Lock()
        self._searches: OrderedDict[str, Future[tuple[SearchHit, ...]]] = OrderedDict()
        try:
            with closing(sqlite3.connect(self.path)) as db:
                _build_summary(self.tables, db)
                self.latest_finish_ms, timing = db.execute(
                    "SELECT max(finished_at_ms), count(conversation_seconds) FROM attempts"
                ).fetchone()
                self.has_timing = timing > 0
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
            future = executor.submit(_find_rollout_matches, self.view, term, self.attempt_id)
            self._searches[term] = future
            return future, True

    def forget_search(self, term: str, started: Future[tuple[SearchHit, ...]]) -> None:
        with self._search_lock:
            if self._searches.get(term) is started:
                self._searches.pop(term)


@dataclass
class _IndexBuild[T: ArchiveTables]:
    key: RunLookup
    future: Future[T | None]
    accessed: float

    def prepared(self) -> T | None:
        if self.future.done() and self.future.exception() is None:
            return self.future.result()
        return None

    def matches(self, key: RunLookup) -> bool:
        if self.key == key:
            return True
        # A list opened at HEAD gains a pinned URL as soon as the first page arrives.
        if self.key[:2] == key[:2] and key.commit_id is not None:
            index = self.prepared()
            return index is not None and index.commit_id == key.commit_id
        return False


class RolloutIndexes[T: ArchiveTables]:
    """Share recent snapshots so a second viewer can page without evicting the live table."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hublot-rollouts")
        self.search_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hublot-rollout-search")
        self._pending: _IndexBuild[T] | None = None
        self._ready: OrderedDict[RunLookup, _IndexBuild[T]] = OrderedDict()

    def _cached(self, key: RunLookup, now: float) -> _IndexBuild[T] | None:
        for item in reversed(self._ready.values()):
            if now - item.accessed < INDEX_IDLE_TIMEOUT and item.matches(key):
                item.accessed = now
                self._ready.move_to_end(item.key)
                return item
        return None

    def start(self, key: RunLookup, build: Callable[[T | None], T | None]) -> tuple[Future[T | None], bool]:
        """Return the active future and whether it belongs to the requested snapshot."""
        with self._lock:
            now = time.monotonic()
            current = self._cached(key, now)
            if current and key.commit_id is not None:
                return current.future, True
            if current is None and key.commit_id is not None:
                current = self._cached(key._replace(commit_id=None), now)
            previous = current.prepared() if current else None
            if self._pending is not None:
                return self._pending.future, self._pending.key == key
            self._pending = _IndexBuild(key, self._executor.submit(build, previous), now)
            return self._pending.future, True

    def finish(self, started: Future[T | None]) -> None:
        """Keep the last successful index available through slow or failed refreshes."""
        with self._lock:
            if self._pending and self._pending.future is started:
                if started.exception() is None and started.result() is not None:
                    key = self._pending.key
                    self._ready[key] = self._pending
                    self._ready.move_to_end(key)
                    if len(self._ready) > MAX_READY_INDEXES:
                        self._ready.popitem(last=False)
                self._pending = None

    def prepared_view(self, key: RunLookup) -> ReadView | None:
        with self._lock:
            current = self._cached(key, time.monotonic())
            if current and (index := current.prepared()):
                return index.view
        return None
