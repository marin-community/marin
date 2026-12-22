# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only Hublot API served behind Marina's named-app authentication."""

import logging
import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Hashable, Iterator
from concurrent.futures import wait
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import partial
from typing import Annotated, Any, Literal, Protocol, TypedDict, cast

from botocore.exceptions import BotoCoreError, ClientError
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from fastapi import Body, Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from finelog.client import LogClient, StatsError
from finelog.client.log_client import LOG_NAMESPACE
from finelog.errors import NamespaceNotFoundError, SchemaValidationError
from finestore.reader import ReadView
from marina.apps import Services
from marina.finelog_auth import finelog_auth_cache_key, finelog_jwt_interceptors, finelog_url_from_env
from marina.process_cache import process_cache
from pydantic import StrictInt
from rigging.connect import parse_transport
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from . import archive, output, performance, queries, rollouts
from .project import driver_facts, response_activity, run_facts, telemetry_rows
from .queries import Execution, Window
from .query_contract import (
    BACKGROUND_READ_PAUSE_MS,
    BUCKET_MS,
    COUNTER_MARGIN_MS,
    DETAIL_NAMES,
    DETAIL_SERIES_COUNTS,
    DISPATCH_DETAIL_CARD,
    FLEET_CARD,
    INFERENCE_TAB_GROUPS,
    MAX_OVERVIEW_MS,
    MAX_WINDOW_ROWS,
    METRIC_POINTS,
    MIN_SUMMARY_BUCKET_MS,
    MIN_WINDOW_MS,
    RAW_METRIC_WINDOW_MS,
    ROLLOUT_CARD,
    ROLLOUT_PAGE_SIZE,
    ROLLOUT_SEARCH_MAX_LENGTH,
    SAMPLE_BATCH_SIZE,
    SAMPLE_SLICE_MS,
    SPAN_LOOKAHEAD_MS,
    RolloutSort,
    RolloutTaskSort,
)

logger = logging.getLogger(__name__)

MINUTE_MS = 60_000
DAY_MS = 24 * 60 * MINUTE_MS
LOOKBACK_DAYS = 7
ATTEMPT_HISTORY_START_MS = int(datetime(2026, 6, 1, tzinfo=UTC).timestamp() * 1000)
ATTEMPT_MARGIN_MS = 5 * MINUTE_MS
ARCHIVE_CATALOG_MARGIN_MS = 60 * MINUTE_MS
ARCHIVE_STARTUP_WINDOW_MS = 20 * MINUTE_MS
INDEX_WAIT = 20
MAX_ROLLOUT_ID_LENGTH = 1024
MAX_ROLLOUT_PAGE_SIZE = 100
BUFFER_PAGE_SIZE = 2048
MAX_SAFE_INTEGER = 2**53 - 1
# Finelog reserves negative sequence numbers for migrated telemetry.
MIN_SEQ = -(2**63)
MAX_SEQ = 2**63 - 1
SUMMARY_SCAN_MS = 4 * 60 * MINUTE_MS
BACKGROUND_SUMMARY_SCAN_MS = 60 * MINUTE_MS
INFERENCE_TAB_FIRST_PAGE_MS = 20 * MINUTE_MS
INFERENCE_TAB_SCAN_MS = 120 * MINUTE_MS
MAX_PAGE_QUERIES = 24
MAX_RESPONSE_BYTES = 24 * 1024 * 1024
# Leave time for Marina to encode the response before Cloud Run's 60-second deadline.
READ_BUDGET = 50
RPC_TIMEOUT = 22
NO_STORE = {"Cache-Control": "private, no-store"}
MISSING_FINELOG_URL_ERROR = "Finelog URL is not configured; set HUBLOT_FINELOG_URL or MARINA_FINELOG_URL"

type RunChoice = dict[str, str | int | None]


class ReadRows(Protocol):
    def __call__(self, sql: str, max_rows: int, *, reserve_seconds: int = 0) -> list[dict[str, Any]]: ...


class SummaryRow(TypedDict):
    bucket_start: int
    name: str
    reason: str | None
    value: float
    requests: float | None
    engines: int | None


class StartupLogRow(TypedDict):
    log_key: str
    line: str


class ReadPace(TypedDict):
    next_start: float


@dataclass(frozen=True)
class TelemetryRead:
    rows: list[dict[str, Any]]
    next_phase: str | None = None


@dataclass(frozen=True)
class RunArchive:
    """The archive owned by a sidecar's Iris task."""

    execution: Execution
    root: StoragePath
    available_at_ms: int
    run_id: str | None = None
    attempt_id: str | None = None

    def match(self, run: str) -> "RunMatch":
        execution = self.execution
        if run not in (execution.uid, execution.job, execution.link_id, self.run_id):
            raise RunError(404, f"This Hublot serves rollouts only for {execution.uid} of {execution.job}.")
        return RunMatch(
            execution.cluster,
            execution.uid,
            execution.job,
            self.run_id,
            self.available_at_ms,
            int(time.time() * 1000),
            None,
            None,
        )


@dataclass(frozen=True)
class RunMatch:
    cluster: str
    execution_uid: str
    job_id: str
    run_id: str | None
    first_ms: int
    last_ms: int
    start_ms: int | None
    end_ms: int | None
    observations: int | None = None
    cursor_seq: int | None = None
    appended: int | None = None
    changed_ms: int | None = None

    @property
    def execution(self) -> Execution:
        return Execution(self.cluster, self.execution_uid, self.job_id)

    def choice(self) -> RunChoice:
        return {
            "id": self.execution.link_id,
            "cluster": self.cluster,
            "execution_uid": self.execution_uid,
            "job_id": self.job_id,
            "run_id": self.run_id,
            "last_ms": self.last_ms,
        }


class RunError(Exception):
    def __init__(
        self, status: int, message: str, *, choices: list[RunChoice] | None = None, retry_after: int | None = None
    ):
        super().__init__(message)
        self.status = status
        self.choices = choices
        self.retry_after = retry_after


def _connect(
    url: str,
    timeout_ms: int = RPC_TIMEOUT * 1000,
    *,
    jwt_interceptors: tuple = (),
) -> LogClient:
    if url.startswith("cf-access+https://"):
        parsed = parse_transport(url)
        return LogClient.connect(
            url.removeprefix("cf-access+"), timeout_ms=timeout_ms, interceptors=parsed.auth.interceptors()
        )
    return LogClient.connect(url, timeout_ms=timeout_ms, interceptors=jwt_interceptors)


def _requested_window(start: str | None, end: str | None) -> Window | None:
    if start is None and end is None:
        return None
    if start is not None and end is not None and re.fullmatch(r"[0-9]{13}", start) and re.fullmatch(r"[0-9]{13}", end):
        window = Window(int(start), int(end))
        if MIN_WINDOW_MS <= window.end - window.start <= MAX_OVERVIEW_MS:
            return window
    raise RunError(
        400, f"Enter two UTC times {MIN_WINDOW_MS // 1000} seconds to {MAX_OVERVIEW_MS // DAY_MS} days apart."
    )


def _validated_run_lookup(run: str) -> str:
    run = run.strip()
    if not run or len(run) > 1024 or re.search(r"[\x00-\x1f\x7f]", run):
        raise RunError(400, "Enter an exact Finelog run ID, Iris job path, or execution UID.")
    return run


def _rollout_lookup(
    run: str = "",
    date: str | None = None,
    commit_id: str | None = Query(None, min_length=1, max_length=MAX_ROLLOUT_ID_LENGTH),
) -> rollouts.RunLookup:
    return rollouts.RunLookup(_validated_run_lookup(run), date, commit_id)


def _metrics_scope(
    run: str, start: str | None, end: str | None, card: str | None, run_archive: RunArchive | None
) -> tuple[Execution, Window]:
    execution = Execution.from_link_id(_validated_run_lookup(run))
    visible = _requested_window(start, end)
    if execution is None or visible is None:
        raise RunError(400, "Open a run before loading its metrics.")
    if run_archive is not None and execution != run_archive.execution:
        raise RunError(404, "This Hublot serves metrics only for its own Iris execution.")
    if card is not None and card not in DETAIL_NAMES:
        raise RunError(400, "Unknown metrics card.")
    return execution, visible


def _search_window(date_hint: str | None) -> Window:
    now = int(time.time() * 1000)
    if date_hint is None:
        return Window(now - LOOKBACK_DAYS * DAY_MS, now)
    try:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date_hint):
            raise ValueError("expected an ISO date")
        day = int(datetime.fromisoformat(date_hint).replace(tzinfo=UTC).timestamp() * 1000)
    except ValueError as error:
        raise RunError(400, "Enter the UTC date when the run started.") from error
    if day >= now:
        raise RunError(400, "Enter a run start date up to today.")
    return Window(day, min(now, day + DAY_MS + MAX_OVERVIEW_MS))


def _lifecycle_matches(read: ReadRows, run: str, search: Window) -> list[RunMatch]:
    return [RunMatch(**row) for row in read(queries.lifecycle_sql(run, search), queries.CHOICE_LIMIT + 1)]


def _older_attempt_windows(read: ReadRows, run: str, recent: Window) -> tuple[Window, ...]:
    history = Window(ATTEMPT_HISTORY_START_MS, recent.end)
    # Allow the recent activity read if the archive fails.
    [bounds] = read(queries.attempt_bounds_sql(run, history), 1, reserve_seconds=RPC_TIMEOUT + 1)
    started, finished = bounds["start_ms"], bounds["end_ms"]
    if started is None or started - ATTEMPT_MARGIN_MS >= recent.start:
        return ()
    # The archive locates the attempt. SkyRL records supply the chart bounds.
    start = started - ATTEMPT_MARGIN_MS
    search_end = finished if finished is not None else started + MAX_OVERVIEW_MS
    end = min(recent.end, search_end + ATTEMPT_MARGIN_MS)
    if start >= end:
        return ()
    tail = Window(max(start, end - MAX_OVERVIEW_MS - 2 * ATTEMPT_MARGIN_MS), end)
    if tail.start == start:
        return (tail,)
    # Keep the recorded start of a long run whose chart covers its last seven days.
    return Window(start, min(start + DAY_MS, tail.start)), tail


def _merge_runs(earlier: list[RunMatch], later: list[RunMatch]) -> list[RunMatch]:
    matches = {match.execution: match for match in earlier}
    for match in later:
        if previous := matches.get(match.execution):
            starts = [stamp for stamp in (previous.start_ms, match.start_ms) if stamp is not None]
            ends = [stamp for stamp in (previous.end_ms, match.end_ms) if stamp is not None]
            match = replace(
                match,
                run_id=match.run_id or previous.run_id,
                first_ms=min(previous.first_ms, match.first_ms),
                last_ms=max(previous.last_ms, match.last_ms),
                start_ms=min(starts, default=None),
                end_ms=max(ends, default=None),
            )
        matches[match.execution] = match
    return sorted(matches.values(), key=lambda match: match.last_ms, reverse=True)


def _matches_with_activity(
    read: ReadRows, run: str, search: Window, lifecycle: list[RunMatch], after_seq: int = 0
) -> list[RunMatch]:
    if len(lifecycle) > 1:
        return lifecycle
    if lifecycle:
        [match] = lifecycle
        if match.start_ms is not None and match.end_ms is not None:
            return lifecycle
        run = match.execution.link_id
        if match.start_ms is not None:
            search = Window(max(search.start, match.start_ms), search.end)
    activity = [RunMatch(**row) for row in read(queries.activity_sql(run, search, after_seq), queries.CHOICE_LIMIT + 1)]
    return _merge_runs(lifecycle, activity) if lifecycle else activity


def _matches_with_archive(
    read: ReadRows, run: str, recent: Window, lifecycle: list[RunMatch], after_seq: int
) -> list[RunMatch]:
    try:
        windows = _older_attempt_windows(read, run, recent)
    except (StatsError, ConnectError, OSError, RuntimeError, RunError) as error:
        matches = _matches_with_activity(read, run, recent, lifecycle, after_seq)
        if not matches:
            raise
        logger.warning("Hublot archive lookup failed (%s). Using recent SkyRL records.", type(error).__name__)
        return matches
    if not windows:
        return []
    historical: list[RunMatch] = []
    for window in windows:
        historical = _merge_runs(historical, _lifecycle_matches(read, run, window))
    matches = _matches_with_activity(read, run, windows[-1], _merge_runs(historical, lifecycle), after_seq)
    if len(matches) == 1 and matches[0].end_ms is None and windows[-1].end < recent.end:
        matches = _matches_with_activity(read, run, recent, matches, after_seq)
    return matches


def _resolve_execution(read: ReadRows, run: str, search: Window, date_hint: str | None, after_seq: int = 0) -> RunMatch:
    exact = queries.is_execution_id(run)
    if exact and date_hint and search.end - search.start > DAY_MS:
        # A run that ended on its start date needs only one day of records.
        day = Window(search.start, search.start + DAY_MS)
        matches = _lifecycle_matches(read, run, day)
        if len(matches) == 1:
            [match] = matches
            if match.start_ms is not None and match.end_ms is not None:
                return match

    lifecycle = _lifecycle_matches(read, run, search) if exact else []
    matches: list[RunMatch] = []
    if exact and date_hint is None and (not lifecycle or (len(lifecycle) == 1 and lifecycle[0].start_ms is None)):
        matches = _matches_with_archive(read, run, search, lifecycle, after_seq)
    if not matches:
        matches = _matches_with_activity(read, run, search, lifecycle, after_seq)

    if not matches:
        if date_hint:
            raise RunError(404, f"No matching run starting near {date_hint} UTC.")
        if exact:
            raise RunError(404, "No matching execution in recent Finelog records or retained Iris history.")
        raise RunError(404, f"No matching run in the last {LOOKBACK_DAYS} days.")
    if len(matches) > 1:
        choices = [match.choice() for match in matches[: queries.CHOICE_LIMIT]]
        raise RunError(409, "This ID matches more than one execution. Choose one.", choices=choices)
    return matches[0]


def _window_too_large() -> RunError:
    return RunError(422, "This window has too many records. Load a shorter window.")


def _read_timeout() -> RunError:
    return RunError(504, "Finelog took too long. Try again or load a shorter window.")


def _phase_cursor(value: str, visible: Window) -> tuple[int, int]:
    match = re.fullmatch(r"([0-9]{13}):(-?[0-9]{1,19})", value)
    if match:
        timestamp, seq = map(int, match.groups())
        if (
            MIN_SEQ <= seq <= MAX_SEQ
            and visible.start - COUNTER_MARGIN_MS <= timestamp < visible.end + SPAN_LOOKAHEAD_MS
        ):
            return timestamp, seq
    raise RunError(400, "Use Hublot's next phase cursor to continue reading the timeline.")


def _trim_page(rows: list[dict[str, Any]], size: int) -> tuple[int, int] | None:
    """Drop the extra row and return the last included row's cursor when more follow."""
    if len(rows) <= size:
        return None
    rows.pop()
    return rows[-1]["timestamp_ms"], rows[-1]["seq"]


def _read_telemetry(
    read: ReadRows, execution: Execution, visible: Window, card: str | None, after: tuple[int, int] | None = None
) -> TelemetryRead:
    page_size = queries.PAGE_ROWS
    rows: list[dict[str, Any]] = []
    for _ in range(MAX_PAGE_QUERIES):
        remaining = MAX_WINDOW_ROWS - len(rows)
        # Read one extra row to distinguish a complete result from a full page.
        limit = min(page_size, remaining) + 1
        try:
            samples = read(queries.telemetry_sql(execution, visible, card=card, limit=limit, after=after), limit)
        except StatsError as error:
            cause = error.__cause__
            if not (
                isinstance(cause, ConnectError)
                and cause.code == Code.RESOURCE_EXHAUSTED
                and "message limit" in str(cause)
            ):
                raise
            if limit <= 2:
                raise _window_too_large() from error
            page_size = (limit - 1) // 2
            continue
        if len(samples) > remaining:
            raise _window_too_large()
        after = _trim_page(samples, limit - 1)
        rows.extend(samples)
        if after is None:
            return TelemetryRead(rows)
        if card == queries.PHASES_VIEW:
            return TelemetryRead(rows, f"{after[0]}:{after[1]}")
    raise _window_too_large()


def _read_driver(
    read: ReadRows, execution: Execution, visible: Window, start: int | None, end: int | None
) -> list[dict[str, Any]] | None:
    """Return timing facts, or None if the Finelog read failed or hit its limit.

    An empty list means the window has no usable timing facts from a single attempt.
    """
    if execution.cluster == "local" or not execution.job.startswith("/") or start is None:
        return []
    search_end = visible.end + SPAN_LOOKAHEAD_MS
    start = max(start, visible.start - SPAN_LOOKAHEAD_MS)
    window = Window(start, min(end, search_end) if end is not None else search_end)
    if window.end <= window.start:
        return []
    try:
        rows = read(queries.driver_sql(execution, window), queries.DRIVER_LIMIT)
    except (StatsError, ConnectError, OSError, RunError) as error:
        logger.warning("Finelog did not return driver timing facts (%s)", type(error).__name__)
        return None
    if len(rows) == queries.DRIVER_LIMIT:
        return None
    if len({row["key"] for row in rows}) != 1:
        return []
    return driver_facts(rows)


def _run_metadata(resolved: RunMatch, read: ReadRows | None = None) -> dict[str, Any]:
    execution = resolved.execution
    start, end = resolved.start_ms, resolved.end_ms
    first = start if start is not None else resolved.first_ms
    if end is not None and end < first:
        end = None
    newest = (end if end is not None else resolved.last_ms) + 1
    earliest = max(first, newest - MAX_OVERVIEW_MS)
    visible = Window(earliest, max(newest, earliest + MIN_WINDOW_MS))
    activity = None
    if read is not None and end is None:
        now = int(time.time() * 1000)
        recent = Window(now - 5 * MINUTE_MS, now)
        try:
            activity = response_activity(read(queries.response_activity_sql(execution, recent), 1))
        except (StatsError, ConnectError, OSError, RunError) as error:
            logger.warning("Could not read worker activity (%s)", type(error).__name__)
            activity = {"unavailable": True}
    return {
        "latest_ms": newest - 1,
        "activity": activity,
        "cursor": str(resolved.cursor_seq) if resolved.cursor_seq is not None else None,
        "observations": resolved.observations,
        "appended": resolved.appended,
        "changed_ms": resolved.changed_ms,
        "deployment": "marin",
        "namespace": queries.NAMESPACE,
        "window": visible.as_dict(),
        "run": {
            "id": execution.link_id,
            "cluster": execution.cluster,
            "execution_uid": execution.uid,
            "job_id": execution.job,
            "run_id": resolved.run_id,
            "start_ms": start,
            "end_ms": end,
        },
    }


def _optional_archive_rows(
    read: ReadRows, sql: str, namespace: str, limit: int, *, reserve_seconds: int = 0
) -> list[dict[str, Any]]:
    try:
        return read(sql, limit, reserve_seconds=reserve_seconds)
    except NamespaceNotFoundError:
        return []
    except SchemaValidationError as error:
        # A missing SQL table is reported as a planning error.
        if f"table 'datafusion.public.{namespace}' not found" not in str(error):
            raise
        return []


def _rollout_archive_path(read: ReadRows, match: RunMatch, now_ms: int) -> StoragePath | None:
    execution = match.execution
    start = match.start_ms if match.start_ms is not None else match.first_ms
    stop = match.end_ms if match.end_ms is not None else now_ms
    catalog_window = Window(start - ATTEMPT_MARGIN_MS, min(now_ms, stop + ARCHIVE_CATALOG_MARGIN_MS))
    catalog = _optional_archive_rows(
        read,
        queries.rollout_catalog_sql(execution, catalog_window),
        queries.ROLLOUT_CATALOG,
        queries.ARCHIVE_MATCH_LIMIT,
    )
    if len(catalog) == 1 and (path := archive.archive_path(catalog[0]["uri"])):
        return path

    if execution.cluster == "local" or not execution.job.startswith("/"):
        return None
    startup_window = Window(start - ATTEMPT_MARGIN_MS, min(stop + 1, start + ARCHIVE_STARTUP_WINDOW_MS))
    startup = _optional_archive_rows(
        read,
        queries.rollout_startup_sql(execution, startup_window),
        LOG_NAMESPACE,
        queries.ARCHIVE_MATCH_LIMIT,
        reserve_seconds=2,
    )
    if path := _startup_archive_path(cast("list[StartupLogRow]", startup), execution.job):
        return path

    # A queued controller can start well after its coordinator printed the archive URI.
    attempts = _optional_archive_rows(
        read,
        queries.rollout_submission_sql(execution, catalog_window),
        queries.CONTROLLER_TASK_ATTEMPT_NAMESPACE,
        1,
        reserve_seconds=10,
    )
    if not attempts or (submitted := attempts[0]["submitted_ms"]) is None or submitted <= 0:
        return None
    launch_window = Window(submitted - ARCHIVE_STARTUP_WINDOW_MS, min(stop + 1, submitted + ATTEMPT_MARGIN_MS))
    if launch_window.start >= startup_window.start:
        return None
    launch = _optional_archive_rows(
        read,
        queries.rollout_startup_sql(execution, launch_window),
        LOG_NAMESPACE,
        queries.ARCHIVE_MATCH_LIMIT,
        reserve_seconds=1,
    )
    return _startup_archive_path(cast("list[StartupLogRow]", launch), execution.job)


def _startup_archive_path(rows: list[StartupLogRow], job: str) -> StoragePath | None:
    if len(rows) == queries.ARCHIVE_MATCH_LIMIT:
        return None
    child = job + queries.TASK_ZERO_SUFFIX
    child_name = job.rsplit("/", 1)[1]
    direct: set[StoragePath] = set()
    launched: set[StoragePath] = set()
    launch_names: dict[str, str] = {}
    for row in rows:
        key, line = row["log_key"], row["line"]
        _, marker, label = line.partition(queries.ARCHIVE_JOB_MARKER)
        if marker:
            # The coordinator prints the leaf name with its local user prefix.
            launch_names[key] = label.strip().rsplit("/", 1)[-1]
            continue
        if (root := archive.archive_path(line.partition(queries.ARCHIVE_LOG_MARKER)[2].strip())) is None:
            continue
        if key.startswith(child):
            direct.add(root)
        elif launch_names.get(key) == child_name:
            launched.add(root)
    roots = direct or launched
    return next(iter(roots)) if len(roots) == 1 else None


@contextmanager
def _archive_errors() -> Iterator[None]:
    try:
        yield
    except (PermissionError, BotoCoreError, ClientError) as error:
        logger.warning("Hublot rollout archive access failed (%s)", type(error).__name__)
        raise RunError(502, "Hublot could not access the rollout archive. Check its storage credentials.") from error
    except (OSError, ValueError, sqlite3.Error) as error:
        logger.warning("Hublot rollout read failed (%s)", type(error).__name__)
        raise RunError(502, "Hublot could not read or index the rollout archive.") from error


def _window_response(payload: dict[str, Any]) -> JSONResponse:
    response = JSONResponse(payload, headers=NO_STORE)
    if len(response.body) > MAX_RESPONSE_BYTES:
        raise _window_too_large()
    return response


def _summary_rows(read: ReadRows, sql: str, max_rows: int) -> list[SummaryRow]:
    return [
        cast(SummaryRow, row)
        for row in read(sql, max_rows)
        if math.isfinite(row["value"]) and (row["requests"] is None or math.isfinite(row["requests"]))
    ]


def _read_metrics(
    read: ReadRows,
    execution: Execution,
    visible: Window,
    card: str,
    after: int | None,
    *,
    background: bool,
    since: int | None,
) -> JSONResponse:
    duration = visible.end - visible.start
    summary_only = card == FLEET_CARD or card in INFERENCE_TAB_GROUPS
    if card == DISPATCH_DETAIL_CARD or (not summary_only and duration <= RAW_METRIC_WINDOW_MS and after is None):
        try:
            result = _read_telemetry(read, execution, Window(since, visible.end) if since is not None else visible, card)
            return _window_response({"rows": telemetry_rows(result.rows)})
        except RunError as error:
            if card != ROLLOUT_CARD or error.status != 422:
                raise

    bucket_ms = max(MIN_SUMMARY_BUCKET_MS, math.ceil(duration / (METRIC_POINTS * BUCKET_MS)) * BUCKET_MS)
    start = visible.start if after is None else after
    if not visible.start <= start < visible.end or (start - visible.start) % bucket_ms:
        raise RunError(400, "Use Hublot's next time range to continue loading metrics.")
    # Finish on a bucket boundary so adjacent requests can share counter samples.
    scan_limit = BACKGROUND_SUMMARY_SCAN_MS if background else SUMMARY_SCAN_MS
    if card == ROLLOUT_CARD:
        scan_limit = BACKGROUND_SUMMARY_SCAN_MS
    elif card in INFERENCE_TAB_GROUPS:
        # A short first page lets charts draw while the remaining pages load.
        first_long_page = after is None and duration > INFERENCE_TAB_SCAN_MS
        scan_limit = INFERENCE_TAB_FIRST_PAGE_MS if first_long_page else INFERENCE_TAB_SCAN_MS
    scan_ms = max(1, scan_limit // bucket_ms) * bucket_ms
    end = min(start + scan_ms, visible.end)
    page = Window(start, end)
    if card == ROLLOUT_CARD:
        sql = queries.rollout_summary_sql(execution, page, visible, bucket_ms)
        rows = [row for row in read(sql, MAX_WINDOW_ROWS) if math.isfinite(row["value"])]
        return _window_response({"buckets": rows, "bucketMs": bucket_ms, "next": end if end < visible.end else None})
    else:
        sql = queries.detail_summary_sql(execution, page, card, bucket_ms)
        rows = _summary_rows(read, sql, METRIC_POINTS * DETAIL_SERIES_COUNTS[card])
    return _window_response({"buckets": rows, "bucketMs": bucket_ms, "next": end if end < visible.end else None})


def create_api(_services: Services) -> FastAPI:
    url = finelog_url_from_env("HUBLOT_FINELOG_URL")
    jwt_interceptors = finelog_jwt_interceptors()
    auth_key = finelog_auth_cache_key()
    connect = partial(_connect, url, jwt_interceptors=jwt_interceptors) if url else None
    return hublot_api(connect, finelog_key=(url, auth_key) if url else None)


def hublot_api(
    connect: Callable[[int], LogClient] | None,
    *,
    finelog_key: Hashable = None,
    run_archive: RunArchive | None = None,
) -> FastAPI:
    """Build the Hublot API.

    Args:
        connect: Opens a Finelog client with the given RPC timeout in milliseconds.
        finelog_key: Names the Finelog deployment that ``connect`` opens; process caches share
            clients and read pacing per deployment.
        run_archive: Serves rollouts only for this archive's execution, from its archive, instead
            of finding each run's archive through Finelog. A sidecar that serves one run sets it.
    """
    configure_coreweave_s3()
    api = FastAPI(openapi_url=None)
    client = (
        process_cache.get_or_create("hublot.finelog.v1", (finelog_key, RPC_TIMEOUT), lambda: connect(RPC_TIMEOUT * 1000))
        if connect is not None
        else None
    )
    slot = process_cache.get_or_create("hublot.read_slot", (), lambda: threading.BoundedSemaphore(1))
    # Keep a plain, typed record that all loaded app revisions can share.
    pace = process_cache.get_or_create("hublot.sample_pace", (finelog_key,), lambda: ReadPace(next_start=0.0))
    indexes = process_cache.get_or_create(
        "hublot.rollout_indexes.v5", (finelog_key, run_archive), rollouts.RolloutIndexes
    )

    @contextmanager
    def finelog_reader(*, background: bool = False) -> Iterator[ReadRows]:
        if not slot.acquire(blocking=False):
            raise RunError(503, "Hublot is reading another window. Try again in a moment.", retry_after=1)
        started = time.monotonic()
        deadline = started + READ_BUDGET

        def read(sql: str, max_rows: int, *, reserve_seconds: int = 0) -> list[dict[str, Any]]:
            remaining = deadline - time.monotonic()
            timeout = min(RPC_TIMEOUT, math.floor(remaining - reserve_seconds)) if reserve_seconds else RPC_TIMEOUT
            if timeout <= 0 or timeout > remaining:
                raise _read_timeout()
            try:
                if connect is None or client is None:
                    raise RuntimeError(MISSING_FINELOG_URL_ERROR)
                connection = closing(connect(timeout * 1000)) if timeout < RPC_TIMEOUT else nullcontext(client)
                with connection as query_client:
                    return query_client.query(sql, max_rows=max_rows).to_pylist()
            except TimeoutError as error:
                raise _read_timeout() from error
            except StatsError as error:
                cause = error.__cause__
                if isinstance(cause, ConnectError) and cause.code == Code.DEADLINE_EXCEEDED:
                    raise _read_timeout() from error
                raise

        admitted = False
        try:
            if background:
                remaining = pace["next_start"] - started
                if remaining > 0:
                    raise RunError(429, "Hublot is pacing background reads.", retry_after=math.ceil(remaining))
            admitted = True
            yield read
        except (StatsError, ConnectError, OSError, RuntimeError) as error:
            logger.warning("Hublot Finelog read failed (%s)", type(error).__name__)
            raise RunError(502, "Finelog could not complete the read.") from error
        finally:
            if background and admitted:
                pace["next_start"] = time.monotonic() + BACKGROUND_READ_PAUSE_MS / 1000
            slot.release()

    @api.exception_handler(RunError)
    def run_error(_request: Request, error: RunError) -> JSONResponse:
        payload: dict[str, object] = {"error": str(error)}
        if error.choices is not None:
            payload["choices"] = error.choices
        headers = NO_STORE if error.retry_after is None else {**NO_STORE, "Retry-After": str(error.retry_after)}
        return JSONResponse(payload, error.status, headers=headers)

    @api.get("/run")
    def get_run(
        run: str = "", date: str | None = None, after_seq: int = Query(0, ge=MIN_SEQ, le=MAX_SEQ), overview: bool = False
    ) -> JSONResponse:
        run = _validated_run_lookup(run)
        if run_archive is not None:
            match = run_archive.match(run)
            if not overview:
                return JSONResponse(_run_metadata(match), headers=NO_STORE)
            try:
                with finelog_reader() as read:
                    window = Window(match.first_ms, match.last_ms + 1)
                    [match] = _matches_with_activity(read, run, window, [match], after_seq)
                    return JSONResponse(_run_metadata(match, read), headers=NO_STORE)
            except RunError:
                # The sidecar can still open its own archive while Finelog is unavailable.
                return JSONResponse({**_run_metadata(match), "activity": {"unavailable": True}}, headers=NO_STORE)
        search = _search_window(date)
        with finelog_reader() as read:
            match = _resolve_execution(read, run, search, date, after_seq)
            return JSONResponse(_run_metadata(match, read if overview else None), headers=NO_STORE)

    def resolve_archive_view(lookup: rollouts.RunLookup) -> ReadView | None:
        run, date, commit_id = lookup
        if run_archive is not None:
            run_archive.match(run)
            return archive.open_archive(run_archive.root, commit_id=commit_id)
        with finelog_reader() as read:
            match = _resolve_execution(read, run, _search_window(date), date)
        with finelog_reader() as read:
            root = _rollout_archive_path(read, match, int(time.time() * 1000))
        return archive.open_archive(root, commit_id=commit_id) if root is not None else None

    def prepare_rollouts(lookup: rollouts.RunLookup, known_commit: str | None) -> rollouts.RolloutSummary | JSONResponse:
        def build(previous: rollouts.RolloutSummary | None) -> rollouts.RolloutSummary | None:
            with _archive_errors():
                if previous is None:
                    view = resolve_archive_view(lookup)
                else:
                    view = archive.open_archive(
                        StoragePath(previous.view.root), commit_id=lookup.commit_id, previous=previous.view
                    )
                    if view is previous.view:
                        return previous
                attempt_id = run_archive.attempt_id if run_archive is not None else None
                return rollouts.RolloutSummary(view, previous, attempt_id=attempt_id) if view is not None else None

        pending, selected = indexes.start(lookup, build)
        # Keep CPU available to the index builder on request-billed Marina instances.
        done, _ = wait([pending], timeout=INDEX_WAIT)
        if done:
            indexes.finish(pending)
        if not selected or not done:
            return JSONResponse({"state": "loading"}, status_code=202, headers=NO_STORE)
        index = pending.result()
        if index is None:
            return JSONResponse({"state": "absent"}, headers=NO_STORE)
        if known_commit == index.commit_id:
            return JSONResponse({"state": "unchanged"}, headers=NO_STORE)
        return index

    def rollout_response(index: rollouts.RolloutSummary, page: rollouts.RolloutPage | rollouts.TaskPage) -> JSONResponse:
        return JSONResponse(
            {
                **page,
                "commit_id": index.commit_id,
                "has_timing": index.has_timing,
                "latest_finish_ms": index.latest_finish_ms,
            },
            headers=NO_STORE,
        )

    @api.get("/failed-submissions")
    def failed_submissions(
        lookup: Annotated[rollouts.RunLookup, Depends(_rollout_lookup)],
        start: str | None = Query(None, alias="from"),
        end: str | None = Query(None, alias="to"),
    ) -> JSONResponse:
        _, visible = _metrics_scope(lookup.run, start, end, None, run_archive)
        index = prepare_rollouts(lookup, None)
        if isinstance(index, JSONResponse):
            return index
        with _archive_errors(), closing(sqlite3.connect(f"{index.path.as_uri()}?mode=ro", uri=True)) as db:
            # A shared archive can contain several writers. Never assign a completion
            # to a particular training batch from its policy step.
            count, tokens, longest = db.execute(
                """SELECT count(*), sum(generated_tokens), max(generated_tokens)
                   FROM attempts WHERE phase = 'train' AND outcome = 'submission_failure'
                   AND finished_at_ms >= ? AND finished_at_ms < ?""",
                (visible.start, visible.end),
            ).fetchone()
            return _window_response({"count": count, "tokens": tokens, "longest": longest})

    @api.get("/performance")
    def performance_evidence(
        run: str = "",
        start: str | None = Query(None, alias="from"),
        end: str | None = Query(None, alias="to"),
    ) -> JSONResponse:
        execution, visible = _metrics_scope(run, start, end, None, run_archive)
        with finelog_reader() as read:
            payload = performance.evidence(read, execution, visible)
            steps = payload["steps"]
            if execution.job.startswith("/") and any(s["loss"] and s["nonzero"] is None for s in steps):
                logs = Window(payload["history"], visible.end)
                try:
                    performance.match_metrics(
                        steps, read(performance.mirror_sql(execution, logs), performance.STEP_LIMIT + 1)
                    )
                except (StatsError, ConnectError, OSError, RunError) as error:
                    logger.warning("Hublot could not read trainer metrics (%s)", type(error).__name__)
            return _window_response(payload)

    @api.get("/rollout-tasks")
    def get_rollout_tasks(
        lookup: Annotated[rollouts.RunLookup, Depends(_rollout_lookup)],
        known_commit: str | None = Query(None, min_length=1, max_length=MAX_ROLLOUT_ID_LENGTH),
        q: str = Query("", max_length=ROLLOUT_SEARCH_MAX_LENGTH),
        sort: RolloutTaskSort = RolloutTaskSort.FAILURES,
        order: Literal["asc", "desc"] = "desc",
        offset: int = Query(0, ge=0, le=MAX_SAFE_INTEGER),
        limit: int = Query(ROLLOUT_PAGE_SIZE, ge=1, le=MAX_ROLLOUT_PAGE_SIZE),
    ) -> JSONResponse:
        index = prepare_rollouts(lookup, known_commit)
        if isinstance(index, JSONResponse):
            return index
        with _archive_errors():
            page = rollouts.task_page(index.path, term=q, sort=sort, order=order, offset=offset, limit=limit)
            return rollout_response(index, page)

    @api.get("/rollouts")
    def get_rollouts(
        lookup: Annotated[rollouts.RunLookup, Depends(_rollout_lookup)],
        task: str | None = None,
        phase: Literal["train", "eval"] = "train",
        evaluation: str | None = None,
        known_commit: str | None = Query(None, min_length=1, max_length=MAX_ROLLOUT_ID_LENGTH),
        q: str = Query("", max_length=ROLLOUT_SEARCH_MAX_LENGTH),
        sort: RolloutSort = RolloutSort.FINISHED_AT_MS,
        order: Literal["asc", "desc"] = "desc",
        offset: int = Query(0, ge=0, le=MAX_SAFE_INTEGER),
        limit: int = Query(ROLLOUT_PAGE_SIZE, ge=1, le=MAX_ROLLOUT_PAGE_SIZE),
    ) -> JSONResponse:
        index = prepare_rollouts(lookup, known_commit)
        if isinstance(index, JSONResponse):
            return index
        with _archive_errors():
            matches = None
            if term := q.casefold():
                search, selected = index.start_search(term, indexes.search_executor)
                wait([search], timeout=INDEX_WAIT)
                if not selected or not search.done():
                    return JSONResponse({"state": "loading", "stage": "search"}, status_code=202, headers=NO_STORE)
                if search.exception() is not None:
                    index.forget_search(term, search)
                matches = search.result()
            selected_task = rollouts.TaskKey(task, phase, evaluation) if task is not None else None
            page = rollouts.rollout_page(
                index.path, matches=matches, sort=sort, order=order, offset=offset, limit=limit, task=selected_task
            )
            return rollout_response(index, page)

    def rollout_view(lookup: rollouts.RunLookup, attempt: str) -> ReadView:
        if run_archive is not None and run_archive.attempt_id not in (None, attempt):
            raise RunError(404, "This rollout was not found in the selected archive.")
        view = indexes.prepared_view(lookup) or resolve_archive_view(lookup)
        if view is None:
            raise RunError(404, "No FineStore rollout archive was found for this run.")
        return view

    @api.post("/decode")
    def decode_output(
        lookup: Annotated[rollouts.RunLookup, Depends(_rollout_lookup)],
        ids: Annotated[list[StrictInt], Body(min_length=1, max_length=262_144)],
        attempt: str = Query(min_length=1, max_length=MAX_ROLLOUT_ID_LENGTH),
    ) -> JSONResponse:
        if lookup.commit_id is None:
            raise RunError(400, "Decode output from a saved snapshot.")
        # Reuse the IDs already in the browser instead of rereading a whole conversation.
        with _archive_errors():
            view = rollout_view(lookup, attempt)
            try:
                text = output.decode(view, attempt, ids)
            except output.DecodeError as error:
                raise RunError(422, str(error)) from error
            return JSONResponse({"text": text}, headers=NO_STORE)

    @api.get("/rollout")
    def get_rollout(
        lookup: Annotated[rollouts.RunLookup, Depends(_rollout_lookup)],
        attempt: str = Query(min_length=1, max_length=MAX_ROLLOUT_ID_LENGTH),
        rollout: str = Query(min_length=1, max_length=MAX_ROLLOUT_ID_LENGTH),
    ) -> JSONResponse:
        with _archive_errors():
            view = rollout_view(lookup, attempt)
            record = archive.read_rollout(view, attempt_id=attempt, rollout_id=rollout)
            if record is None:
                raise RunError(404, "This rollout was not found in the selected archive.")
            assert view.token is not None
            return JSONResponse(
                {
                    "commit_id": view.token.commit_id,
                    "record": {
                        "attempt": record.attempt.model_dump(mode="json"),
                        "conversations": [chat.model_dump(mode="json") for chat in record.conversations],
                    },
                    "counts": asdict(archive.rollout_counts(record.conversations)),
                    "conversation_seconds": rollouts.conversation_seconds(record.attempt),
                },
                headers=NO_STORE,
            )

    @api.get("/buffer")
    def get_buffer(
        run: str = "",
        start: str | None = Query(None, alias="from"),
        end: str | None = Query(None, alias="to"),
        cursor: str | None = None,
    ) -> JSONResponse:
        execution, visible = _metrics_scope(run, start, end, None, run_archive)
        after = _phase_cursor(cursor, visible) if cursor is not None else None
        with finelog_reader() as read:
            page = read(queries.buffer_sql(execution, visible, BUFFER_PAGE_SIZE + 1, after), BUFFER_PAGE_SIZE + 1)
        following = _trim_page(page, BUFFER_PAGE_SIZE)
        return _window_response(
            {
                "rows": [row["body_json"] for row in page if not row["ended"]],
                "through": page[-1]["timestamp_ms"] if page else None,
                "next": f"{following[0]}:{following[1]}" if following else None,
                "ended": any(row["ended"] for row in page),
            }
        )

    @api.get("/window")
    def get_window(
        run: str = "",
        start: str | None = Query(None, alias="from"),
        end: str | None = Query(None, alias="to"),
        card: str | None = None,
        after: int | None = None,
        since: int | None = None,
        run_start: int | None = None,
        run_end: int | None = None,
        background: bool = False,
        view: Literal["overview", "phases"] = "overview",
        phase_cursor: str | None = None,
    ) -> JSONResponse:
        execution, visible = _metrics_scope(run, start, end, card, run_archive)
        if since is not None and not visible.start <= since < visible.end:
            raise RunError(400, "Refresh from inside the selected window.")
        with finelog_reader(background=background) as read:
            if card is not None:
                return _read_metrics(read, execution, visible, card, after, background=background, since=since)
            phases = view == queries.PHASES_VIEW
            cursor = _phase_cursor(phase_cursor, visible) if phases and phase_cursor is not None else None
            tail = Window(since, visible.end) if since is not None else visible
            result = _read_telemetry(read, execution, tail, view if phases else None, cursor)
            payload: dict[str, Any] = {"rows": telemetry_rows(result.rows)}
            if phases:
                payload["nextPhase"] = result.next_phase
            if cursor is None:
                payload.update(run_facts(read(queries.settings_sql(execution, visible), queries.SETTINGS_LIMIT)))
                payload["driverRows"] = _read_driver(read, execution, visible, run_start, run_end)
            return _window_response(payload)

    @api.get("/samples")
    def get_samples(
        run: str = "",
        start: str | None = Query(None, alias="from"),
        end: str | None = Query(None, alias="to"),
        card: str = "",
        until: str = "",
    ) -> JSONResponse:
        execution, visible = _metrics_scope(run, start, end, card, run_archive)
        if card in (ROLLOUT_CARD, DISPATCH_DETAIL_CARD):
            raise RunError(400, "Load rollout metrics through the window endpoint.")
        times = until.split(",")
        if len(times) > SAMPLE_BATCH_SIZE or any(re.fullmatch(r"[0-9]{13}", time) is None for time in times):
            raise RunError(400, "Choose sample times within the selected range.")
        ends = sorted(set(map(int, times)))
        if ends[0] <= visible.start or ends[-1] > visible.end:
            raise RunError(400, "Choose sample times within the selected range.")
        windows = [Window(max(visible.start, sample_end - SAMPLE_SLICE_MS), sample_end) for sample_end in ends]
        with finelog_reader(background=True) as read:
            rows = _summary_rows(
                read,
                queries.sampled_summary_sql(execution, windows, card, SAMPLE_SLICE_MS),
                len(windows) * DETAIL_SERIES_COUNTS[card],
            )
        return _window_response({"buckets": rows, "samples": [window.as_dict() for window in windows]})

    return api
