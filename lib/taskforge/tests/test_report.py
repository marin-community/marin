# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest

from taskforge.effects.cache import ObjectTraceSink, TraceRow
from taskforge.effects.events import Billing
from taskforge.models import Abandon, Incomplete, Stage, Terminal, Workpiece
from taskforge.proposal import TaskProposal
from taskforge.report import _reason_class, report
from taskforge.state import RunStatus, StateWriter


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("Restart: unavailable <- ConnectError: pool full", "Restart"),
        ("author stopped: generation limit after 4 turns", "author stopped"),
        ("bug: ValueError: bad", "bug:ValueError"),
        ("bug: shellbox.machine.MachineUnavailable: down", "bug:MachineUnavailable"),
        (
            "bug: Traceback\nconnectrpc.errors.ConnectError: pool full\ncaused by\nRuntimeError: wrapped",
            "bug:ConnectError",
        ),
        ("bug: ExceptionGroup: bad\n  | KeyError: missing", "bug:KeyError"),
    ],
)
def test_report_reason_class(reason: str, expected: str) -> None:
    assert _reason_class(reason) == expected


async def test_report_summarizes_format2_and_legacy_journal_roots(
    tmp_path: Path, proposal: TaskProposal, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_000_000.0
    monkeypatch.setattr("taskforge.report.time.time", lambda: now)

    # 1. Format-2 accepted root with trace chunk (including a replayed row that must not double-bill).
    accepted_dir = tmp_path / "accepted"
    t0 = now - 1800.0
    monkeypatch.setattr("taskforge.state.time.time", lambda: t0 + 34.0)
    trace = ObjectTraceSink(str(accepted_dir))
    for row in (
        TraceRow(1, t0, "scope.enter", name="author"),
        TraceRow(
            2,
            t0 + 10,
            "inference.request",
            billed=Billing.AUTHOR,
            prompt_tokens=100,
            cached_tokens=20,
            completion_tokens=10,
        ),
        TraceRow(
            3,
            t0 + 11,
            "inference.request",
            billed=None,
            replayed=True,
            prompt_tokens=100,
            cached_tokens=20,
            completion_tokens=10,
        ),
        TraceRow(4, t0 + 20, "scope.exit", name="author", failed=False, duration=20.0),
        TraceRow(5, t0 + 21, "env.run", duration=1.0),
        TraceRow(6, t0 + 24, "env.write", duration=0.1),
        TraceRow(
            7,
            t0 + 30,
            "inference.request",
            billed=Billing.ADVERSARY,
            prompt_tokens=50,
            cached_tokens=5,
            completion_tokens=8,
        ),
        TraceRow(
            8, t0 + 32, "rollout.solver", billed=Billing.SOLVER, prompt_tokens=40, cached_tokens=15, completion_tokens=7
        ),
    ):
        trace.record(row)
    chunk = await trace.flush()
    w = StateWriter(str(accepted_dir))
    wp_ok = Workpiece(proposal, terminal=Terminal.ACCEPTED)
    w.claim(None, wp_ok)
    await w.publish(RunStatus(Stage.REVIEW, 0, Terminal.ACCEPTED), wp_ok, trace_chunk=chunk, final=True)

    # 2. Format-2 held + abandoned roots.
    for name, terminal, decision in (
        ("held", Terminal.HELD, Incomplete(("Restart: transport",))),
        ("abandoned", Terminal.ABANDONED, Abandon(("author stopped: generation limit",))),
    ):
        monkeypatch.setattr("taskforge.state.time.time", lambda: now - 100.0)
        d = tmp_path / name
        writer = StateWriter(str(d))
        wp = Workpiece(proposal, terminal=terminal, decisions=(decision,))
        writer.claim(None, wp)
        await writer.publish(RunStatus(Stage.REVIEW, 0, terminal), wp, final=True)

    # 3. Legacy format-12 journal.json accepted root (8 hours old) via legacy_report.py.
    legacy_dir = tmp_path / "legacy_old"
    (legacy_dir / "chunks").mkdir(parents=True)
    legacy_t = now - 8 * 3600.0
    legacy_row = {
        "sequence": 1,
        "wall_time": legacy_t,
        "billed": "author",
        "event": {"type": "stage.completed", "payload": {"terminal": "accepted"}},
    }
    chunk_bytes = (json.dumps(legacy_row) + "\n").encode()
    chunk_name = hashlib.sha256(chunk_bytes).hexdigest() + ".jsonl"
    (legacy_dir / "chunks" / chunk_name).write_bytes(chunk_bytes)
    (legacy_dir / "journal.json").write_text(
        json.dumps(
            {
                "format": 12,
                "writer": "old",
                "chunks": [chunk_name],
                "size": len(chunk_bytes),
                "status": {"stage": "review", "round": 0, "terminal": "accepted"},
                "workpiece": None,
                "published_at": legacy_t,
            }
        )
    )

    # 4. Format-1 root skipped cleanly.
    f1 = tmp_path / "f1_root"
    f1.mkdir()
    (f1 / "status.json").write_text("{}")

    lines = await report(str(tmp_path))
    assert "workpieces=4 since_hours=all" in lines
    assert any(line.startswith("skipped journal_format=1 count=1") for line in lines)
    assert "terminal=accepted count=2" in lines
    assert "terminal=held reason=Restart count=1" in lines
    assert "terminal=abandoned reason=author stopped count=1" in lines
    assert "accepted_per_hour window_hours=1 count=1 rate=1.000" in lines
    assert "accepted_per_hour window_hours=24 count=2 rate=0.083" in lines
    assert "tokens role=author prompt=100 cached=20 completion=10" in lines
    assert "tokens role=adversary prompt=50 cached=5 completion=8" in lines
    assert "tokens role=solver prompt=40 cached=15 completion=7" in lines
    assert "stage=author n=1 p50_seconds=20.000 p90_seconds=20.000" in lines
    assert "event_gap=WriteFile n=1 p50_seconds=3.000 p90_seconds=3.000" in lines
    assert "terminal=accepted count=1" in await report(str(tmp_path), 1)


async def test_report_empty_root_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No workpiece"):
        await report(str(tmp_path))
