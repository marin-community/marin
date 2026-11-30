# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize published Taskforge workpiece states, token usage, and latency quantiles."""

import asyncio
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import PurePosixPath
from types import MappingProxyType

from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.storage_path import prefix_join

from taskforge.effects.cache import TRACE_DIR, TRACE_ROW, TraceRow
from taskforge.effects.events import Billing
from taskforge.effects.issues import UnsupportedFormat
from taskforge.legacy_report import read_legacy_root
from taskforge.models import Stage, Terminal
from taskforge.state import FORMAT_1_FILES, LEGACY_JOURNAL_FILE, STATE_FILE, read_state

EVENT_GAPS: Mapping[str, str] = MappingProxyType(
    {
        "env.run": "RunCommand",
        "env.write": "WriteFile",
        "inference.request": "InferenceRequest",
    }
)
"""Effect kinds whose wall-clock gaps are reported for dashboards."""


def _reason_class(reason: str) -> str:
    if reason.startswith("bug:"):
        pattern = r"(?m)^\s*(?:[|+]\s*)*(?:\w+\.)*([A-Z]\w*)(?=:|$)"
        types = re.findall(pattern, reason.removeprefix("bug:").strip())
        types = [name for name in types if name not in {"Traceback", "ExceptionGroup", "BaseExceptionGroup"}]
        return "bug:" + (types[0] if types else "unknown")
    return reason.split(":", 1)[0].split(" <- ", 1)[0].strip()


def _read_trace_rows(directory: str, chunks: tuple[str, ...]) -> list[TraceRow]:
    rows: list[TraceRow] = []
    for name in chunks:
        with open_url(prefix_join(directory, f"{TRACE_DIR}/{name}"), "rb") as source:
            for line in source:
                if line.strip():
                    rows.append(TRACE_ROW.validate_json(line))
    return rows


async def report(root: str, since_hours: float | None = None) -> tuple[str, ...]:
    """Summarize all format-2 ``state.json`` and legacy format 8-16 roots under ``root``."""
    if since_hours is not None and (not math.isfinite(since_hours) or since_hours <= 0):
        raise ValueError("since-hours must be finite and positive")
    now = time.time()
    cutoff = now - since_hours * 3600 if since_hours is not None else -math.inf
    fs, prefix = url_to_fs(root.rstrip("/"))

    state_roots: list[PurePosixPath] = []
    legacy_journal_roots: list[PurePosixPath] = []
    format_1_roots: set[PurePosixPath] = set()
    for path in map(PurePosixPath, await asyncio.to_thread(fs.find, prefix)):
        if path.name == STATE_FILE:
            state_roots.append(path.parent)
        elif path.name == LEGACY_JOURNAL_FILE:
            legacy_journal_roots.append(path.parent)
        elif path.name in FORMAT_1_FILES:
            format_1_roots.add(path.parent)
        elif path.parent.name in FORMAT_1_FILES:
            format_1_roots.add(path.parent.parent)
    known = set(state_roots) | set(legacy_journal_roots)
    format_1_roots -= known
    named_legacy = ", ".join(sorted(map(str, format_1_roots))[:5]) + (
        f" and {len(format_1_roots) - 5} more" if len(format_1_roots) > 5 else ""
    )
    if not state_roots and not legacy_journal_roots:
        found = f"; it holds {len(format_1_roots)} journal format 1 roots ({named_legacy})" if format_1_roots else ""
        raise ValueError(f"No workpiece states at {root}{found}")

    counts: Counter[str] = Counter()
    reasons: Counter[tuple[str, str]] = Counter()
    tokens: dict[str, Counter[str]] = defaultdict(Counter)
    durations: dict[str, list[float]] = defaultdict(list)
    accepted: list[float] = []
    unsupported: list[str] = []
    gate = asyncio.Semaphore(32)

    async def collect_state(path: PurePosixPath) -> None:
        async with gate:
            directory = fs.unstrip_protocol(str(path))
            try:
                record = await asyncio.to_thread(read_state, directory)
            except UnsupportedFormat as error:
                unsupported.append(str(error))
                return
            if record is None:
                return
            head = record.head
            rows = await asyncio.to_thread(_read_trace_rows, directory, head.trace_chunks)
            latest = rows[-1].wall_time if rows else -math.inf
            if max(latest, head.published_at) < cutoff:
                return
            status = head.status
            terminal = str(status.terminal or "running")
            counts[terminal] += 1
            if status.terminal in (Terminal.HELD, Terminal.ABANDONED):
                last = head.workpiece.decisions[-1] if head.workpiece.decisions else None
                for reason in {_reason_class(value) for value in getattr(last, "reasons", ())} or {"unknown"}:
                    reasons[terminal, reason] += 1
            if status.terminal is Terminal.ACCEPTED:
                accepted.append(head.published_at)
            previous = rows[0].wall_time if rows else head.published_at
            for row in rows:
                stamp = row.wall_time
                if row.kind == "scope.exit" and row.name in Stage and row.duration is not None and stamp >= cutoff:
                    durations[f"stage={row.name}"].append(max(0.0, row.duration))
                elif not row.replayed and stamp >= cutoff:
                    if label := EVENT_GAPS.get(row.kind):
                        durations[f"event_gap={label}"].append(max(0.0, stamp - previous))
                    if row.prompt_tokens or row.cached_tokens or row.completion_tokens:
                        payer = str(row.billed or Billing.UNATTRIBUTED)
                        tokens[payer]["prompt_tokens"] += row.prompt_tokens
                        tokens[payer]["cached_tokens"] += row.cached_tokens
                        tokens[payer]["completion_tokens"] += row.completion_tokens
                previous = stamp

    async def collect_legacy(path: PurePosixPath) -> None:
        async with gate:
            directory = fs.unstrip_protocol(str(path))
            try:
                summary = await asyncio.to_thread(read_legacy_root, directory, cutoff)
            except UnsupportedFormat as error:
                unsupported.append(str(error))
                return
            if summary is None:
                return
            counts[summary.terminal] += 1
            if summary.terminal in (Terminal.HELD, Terminal.ABANDONED):
                for reason in {_reason_class(value) for value in summary.reasons} or {"unknown"}:
                    reasons[summary.terminal, reason] += 1
            if summary.terminal == Terminal.ACCEPTED and summary.accepted_time is not None:
                accepted.append(summary.accepted_time)
            for payer, usage in summary.tokens.items():
                tokens[payer].update(usage)
            for key, values in summary.durations.items():
                durations[key].extend(values)

    await asyncio.gather(
        *(collect_state(path) for path in sorted(state_roots)),
        *(collect_legacy(path) for path in sorted(legacy_journal_roots)),
    )

    lines = [f"workpieces={sum(counts.values())} since_hours={since_hours if since_hours is not None else 'all'}"]
    if format_1_roots:
        lines.append(f"skipped journal_format=1 count={len(format_1_roots)} roots={named_legacy}")
    lines += [f"skipped unsupported_format {error}" for error in sorted(unsupported)]
    lines += [f"terminal={terminal} count={counts[terminal]}" for terminal in ("running", *Terminal)]
    lines += [
        f"terminal={terminal} reason={reason} count={count}" for (terminal, reason), count in sorted(reasons.items())
    ]
    for hours in (1, 6, 24):
        count = sum(max(cutoff, now - hours * 3600) <= stamp <= now for stamp in accepted)
        rate = count / min(hours, since_hours or hours)
        lines.append(f"accepted_per_hour window_hours={hours} count={count} rate={rate:.3f}")
    for role in [r for r in Billing if r is not Billing.UNATTRIBUTED or r in tokens]:
        usage = " ".join(f"{name}={tokens[role][name + '_tokens']}" for name in ("prompt", "cached", "completion"))
        lines.append(f"tokens role={role} {usage}")
    for key in (
        *[f"stage={stage}" for stage in Stage],
        *[f"event_gap={label}" for label in EVENT_GAPS.values()],
    ):
        values = sorted(durations[key])
        quantiles = [f"{values[math.ceil(len(values) * q) - 1]:.3f}" if values else "n/a" for q in (0.5, 0.9)]
        lines.append(f"{key} n={len(values)} p50_seconds={quantiles[0]} p90_seconds={quantiles[1]}")
    return tuple(lines)
