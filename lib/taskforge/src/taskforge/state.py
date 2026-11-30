# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fenced compare-and-swap publication of a workpiece's format-2 ``state.json`` head."""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Coroutine
from dataclasses import dataclass
from functools import partial
from typing import Annotated

from pydantic import Field, TypeAdapter
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_errors import OBJECT_STORE_ERRORS
from rigging.filesystem.storage_path import prefix_join

from taskforge.effects.cache import STORAGE_ATTEMPTS, cas_write, is_transient_storage_error, retry_storage
from taskforge.effects.issues import CorruptState, LogFailure, PublicationFailed, Superseded, UnsupportedFormat
from taskforge.models import Stage, Terminal, Workpiece

logger = logging.getLogger(__name__)

STATE_FORMAT = 2
STATE_FILE = "state.json"
LEGACY_JOURNAL_FILE = "journal.json"
FORMAT_1_FILES = frozenset({"events.jsonl", "events.jsonl.parts", "status.json", "workpiece.json"})
_LEGACY_STATE_FILES = (LEGACY_JOURNAL_FILE, "status.json", "workpiece.json", "events.jsonl")


@dataclass(frozen=True, slots=True)
class RunStatus:
    stage: Stage | None = None
    round: int = 0
    terminal: Terminal | None = None

    @property
    def finished(self) -> bool:
        return self.terminal is not None and self.terminal is not Terminal.HELD


@dataclass(frozen=True, slots=True)
class StateHead:
    format: int
    writer: str
    status: RunStatus
    workpiece: Workpiece
    trace_chunks: tuple[Annotated[str, Field(pattern=r"^[0-9a-f]{64}\.jsonl$")], ...] = ()
    published_at: float = 0.0


STATE_HEAD = TypeAdapter(StateHead)


@dataclass(frozen=True, slots=True)
class StateRecord:
    destination: str
    head: StateHead
    version: str


def read_state(destination: str) -> StateRecord | None:
    """Read ``<destination>/state.json``; fail closed on legacy formats or corrupt data."""
    head_obj = conditional_object(prefix_join(destination, STATE_FILE))
    current = retry_storage(head_obj.read, f"read {head_obj.path}")
    if current is None:
        for marker in _LEGACY_STATE_FILES:
            legacy = conditional_object(prefix_join(destination, marker))
            if retry_storage(legacy.version, f"stat {legacy.path}") is not None:
                raise UnsupportedFormat(f"{destination}/{marker} uses a legacy state format")
        return None
    try:
        raw = json.loads(current.data)
        found = raw.get("format") if isinstance(raw, dict) else None
        if type(found) is not int:
            raise ValueError(f"format {found!r} is not an integer")
        if found != STATE_FORMAT:
            raise UnsupportedFormat(f"{destination}/{STATE_FILE} has state format {found}, not {STATE_FORMAT}")
        head = STATE_HEAD.validate_json(current.data)
    except UnsupportedFormat:
        raise
    except (ValueError, AttributeError) as error:
        raise CorruptState(f"{destination}/{STATE_FILE} failed to decode: {error}") from error
    return StateRecord(destination, head, current.version)


async def _drained(work: Coroutine[object, object, None]) -> None:
    task = asyncio.create_task(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class StateWriter:
    """Single-writer fenced CAS publisher for ``<destination>/state.json``."""

    def __init__(self, destination: str, *, writer: str | None = None) -> None:
        self.destination = destination
        self.writer = writer or uuid.uuid4().hex
        self._head = conditional_object(prefix_join(destination, STATE_FILE))
        self._lock = asyncio.Lock()
        self._pending_chunks: list[str] = []
        self.stopped: LogFailure | None = None

    def _successor(self, found: bytes) -> Superseded | None:
        try:
            other = STATE_HEAD.validate_json(found).writer
        except ValueError:
            return Superseded(f"Another writer replaced {self.destination}/{STATE_FILE}")
        return Superseded(f"Writer {other} advanced {self.destination}/{STATE_FILE}") if other != self.writer else None

    def _swap(self, head: StateHead, expected: str | None) -> str:
        payload = json.dumps(STATE_HEAD.dump_python(head, mode="json"), allow_nan=True).encode()
        return cas_write(self._head, payload, expected, self._successor)

    def claim(self, existing: StateRecord | None, initial_workpiece: Workpiece) -> StateHead:
        """Claim ownership of ``state.json`` via CAS against ``existing``'s version."""
        if existing is not None and existing.head.format != STATE_FORMAT:
            raise UnsupportedFormat(f"{self.destination}/{STATE_FILE} has format {existing.head.format}")
        wp = existing.head.workpiece if existing is not None else initial_workpiece
        chunks = existing.head.trace_chunks if existing is not None else ()
        head = StateHead(STATE_FORMAT, self.writer, RunStatus(), wp, chunks, time.time())
        try:
            retry_storage(partial(self._swap, head, existing.version if existing else None), f"claim {self.destination}")
        except (Superseded, CorruptState) as error:
            self.stopped = error
            raise
        except OBJECT_STORE_ERRORS as error:
            self.stopped = PublicationFailed(f"Cannot claim {self.destination}: {error!r}")
            raise self.stopped from error
        return head

    def _publish_sync(self, status: RunStatus, workpiece: Workpiece, pending_chunks: tuple[str, ...]) -> None:
        current = self._head.read()
        if current is None:
            raise Superseded(f"{self.destination}/{STATE_FILE} disappeared; writer {self.writer} stops")
        try:
            head = STATE_HEAD.validate_json(current.data)
        except ValueError as error:
            raise CorruptState(f"{self.destination}/{STATE_FILE} failed to decode: {error}") from error
        if head.writer != self.writer:
            raise Superseded(f"{self.destination}/{STATE_FILE} is owned by writer {head.writer}, not {self.writer}")
        chunks = (*head.trace_chunks, *(chunk for chunk in pending_chunks if chunk not in head.trace_chunks))
        self._swap(StateHead(STATE_FORMAT, self.writer, status, workpiece, chunks, time.time()), current.version)

    async def publish(
        self, status: RunStatus, workpiece: Workpiece, *, trace_chunk: str | None = None, final: bool = False
    ) -> None:
        """Publish an updated ``state.json`` head under the writer fence."""
        async with self._lock:
            if self.stopped is not None:
                raise self.stopped
            if trace_chunk and trace_chunk not in self._pending_chunks:
                self._pending_chunks.append(trace_chunk)
            pending = tuple(self._pending_chunks)
            work = asyncio.to_thread(
                retry_storage,
                partial(self._publish_sync, status, workpiece, pending),
                f"publish {self.destination}",
                STORAGE_ATTEMPTS if final else 1,
            )
            try:
                await _drained(work)
            except (Superseded, CorruptState) as error:
                self.stopped = error
                logger.error("%s", error)
                raise
            except OBJECT_STORE_ERRORS as error:
                if not final and is_transient_storage_error(error):
                    logger.warning("Checkpoint publish to %s failed; continuing: %r", self.destination, error)
                    return
                self.stopped = PublicationFailed(f"Cannot publish {self.destination}: {error!r}")
                logger.error("%s", self.stopped)
                raise self.stopped from error
            del self._pending_chunks[: len(pending)]
