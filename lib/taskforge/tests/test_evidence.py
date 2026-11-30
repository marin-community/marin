# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the read-only solve-review evidence index and tools."""

import json
import re
from collections.abc import Mapping
from functools import partial

import pytest
from rolloutengine.test_support import arithmetic_task
from taskcompendium.models import CommandSemantics, DockerBuildContext, EnvironmentRequirements, ResourceGroups
from taskcompendium.runtime.resources import inline_resource

from taskforge.effects.cache import MemoryTraceSink
from taskforge.effects.context import Context
from taskforge.harness.protocol import ReturnRequest, Tool, ToolResult
from taskforge.harness.tools import evidence as ev
from taskforge.models import Citation, FindingKind, ReviewEnd, ReviewFinding, SolveReview

OUTPUT_CHARS = 320
LONG_PART = "".join(f"step {n}: carry the remainder. " for n in range(40))


async def _text(tool: Tool[object], args: Mapping[str, object]) -> str:
    outcome = await tool(Context(), json.dumps(dict(args)))
    assert isinstance(outcome, ToolResult)
    return outcome.content


def _sample_evidence() -> ev.Evidence:
    sources = (
        ev.Source("trial/0", "trial/0: graded reward=1.0; parts=2", ("assistant: answer is 12.", "grader: 1.0")),
        ev.Source("trial/1", "trial/1: graded reward=0.0; parts=3", (LONG_PART, "assistant: I answer 9.", "grader: 0")),
        ev.text_source("task/prompt.md", "Compute six plus six.\nReturn an integer."),
        ev.Source("resource/all/blob.bin", "resource/all/blob.bin: binary (not UTF-8), not readable as text", ()),
    )
    return ev.Evidence.build(sources, frozenset({1}), OUTPUT_CHARS)


def _cite(source: str, start: int, end: int, quote: str) -> dict[str, object]:
    return {"source": source, "start": start, "end": end, "quote": quote}


def _finding(
    *citations: dict[str, object], kind: str = "ambiguous_prompt", desc: str = "d", edit: str = "e"
) -> dict[str, object]:
    return {"kind": kind, "description": desc, "edit": edit, "citations": list(citations)}


async def _collect_pages(tool: Tool[object], base_args: Mapping[str, object], marker: str, cap: int) -> list[str]:
    pages: list[str] = []
    start = 0
    offset = 0
    while True:
        page = await _text(tool, {**base_args, "start": start, "offset": offset})
        assert len(page) <= cap
        pages.append(page)
        if (match := re.search(marker, page)) is None:
            return pages
        next_pos = (int(match.group(1)), int(match.group(2)) if match.lastindex and match.lastindex >= 2 else 0)
        assert next_pos > (start, offset)
        start, offset = next_pos


def test_evidence_build_version_and_resource_sources() -> None:
    index = _sample_evidence()
    assert index.version == _sample_evidence().version
    extra = (*index.sources.values(), ev.text_source("task/x.md", "x"))
    assert ev.Evidence.build(extra, frozenset({1}), OUTPUT_CHARS).version != index.version
    with pytest.raises(ValueError, match="output_chars"):
        ev.Evidence.build((), frozenset(), ev.MIN_OUTPUT_CHARS - 1)
    with pytest.raises(ValueError, match="Duplicate"):
        ev.Evidence.build((ev.text_source("task/a", "x"), ev.text_source("task/a", "y")), frozenset(), 240)

    files = (inline_resource("Dockerfile", b"FROM alpine"), inline_resource("setup.sh", b"echo hi"))
    resources = ResourceGroups(all=(inline_resource("notes.txt", b"a\nb"), inline_resource("raw.bin", b"\xff\xfe")))
    env = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, docker_build=DockerBuildContext(files=files)
    )
    task = arithmetic_task().model_copy(update={"resources": resources, "environment_requirements": env})
    by_name = {s.name: s for s in ev.resource_sources(task)}
    assert by_name["resource/all/notes.txt"].parts == ("a", "b")
    assert by_name["resource/all/raw.bin"].parts == () and "binary" in by_name["resource/all/raw.bin"].summary
    assert by_name["resource/actor_build/setup.sh"].parts == ("echo hi",)


async def test_list_read_and_search_evidence_paginate_and_validate() -> None:
    many = tuple(ev.Source(f"trial/{i}", f"trial/{i}: " + "x" * 60, ("ok",)) for i in range(4))
    list_tool = ev.ListTool(ev.Evidence.build(many, frozenset(), 240))
    list_pages = await _collect_pages(list_tool, {}, r"list_evidence start=(\d+)\]$", 240)
    assert all(f"trial/{i}:" in "\n".join(list_pages) for i in range(4))

    huge = "trial/0: " + "abcdefghij" * 35
    huge_tool = ev.ListTool(ev.Evidence.build((ev.Source("trial/0", huge, ("ok",)),), frozenset(), 240))
    huge_pages = await _collect_pages(huge_tool, {}, r"list_evidence start=(\d+) offset=(\d+)\]$", 240)
    assert "".join(re.sub(r"\n?\[source 0 continues:.*$", "", p) for p in huge_pages) == huge
    assert await _text(huge_tool, {"start": 99}) == "No more sources"

    index = _sample_evidence()
    reader = ev.ReadTool(index)
    read_re = r"\[page ends: read start=(\d+) offset=(\d+) next\]$"
    read_pages = await _collect_pages(reader, {"source": "trial/1"}, read_re, OUTPUT_CHARS)
    strip_re = r"(?m)^--- part \d+( from character \d+)? ---\n|\n?\[(page ends|end of).*$"
    body = "".join(re.sub(strip_re, "", p) for p in read_pages)
    assert len(read_pages) > 4 and read_pages[-1].endswith("[end of source]")
    assert body.startswith(LONG_PART) and "I answer 9." in body and "grader: 0" in body
    assert "No source" in await _text(reader, {"source": "trial/99"})
    assert "need 0 <= start" in await _text(reader, {"source": "trial/1", "start": 9})

    search = ev.SearchTool(index)
    hit = await _text(search, {"pattern": "CARRY"})
    assert len(hit) <= OUTPUT_CHARS and hit.startswith("trial/1 #0:") and re.search(r"\[\d+ more matches;", hit)
    assert "task/prompt.md #0:" in await _text(search, {"pattern": "six plus six", "sources": ["task/prompt.md"]})
    assert await _text(search, {"pattern": "missing"}) == "No matches"
    assert "Invalid pattern" in await _text(search, {"pattern": "[bad"})
    assert "No sources" in await _text(search, {"pattern": "x", "sources": ["nope"]})


async def test_report_and_final_report_verification() -> None:
    index = _sample_evidence()
    tool = ev.ReportTool(index)
    assert "groups" not in json.dumps(tool.schema.parameters)
    ok_task = _cite("task/prompt.md", 0, 1, "six plus six. Return an integer.")
    findings = [
        _finding(_cite("trial/1", 1, 1, "I  answer\n9.")),
        _finding(ok_task, kind="grader_defect", desc="d2", edit="e2"),
        _finding(_cite("trial/1", 1, 1, "I answer 12."), desc="forged", edit="e3"),
        _finding(_cite("trial/7", 0, 0, "x"), desc="unknown", edit="e4"),
        _finding(_cite("trial/0", 5, 6, "x"), desc="oob", edit="e5"),
        _finding(_cite("resource/all/blob.bin", 0, 0, "x"), desc="bin", edit="e6"),
    ]
    defect = [{"trial": 1, "attribution": "defect", "reason": "r"}]
    solver = [{"trial": 1, "attribution": "solver", "reason": "ok"}]
    out = await tool(Context(), json.dumps({"findings": findings, "accounts": defect}))
    assert isinstance(out, ReturnRequest) and isinstance(out.payload, SolveReview)
    assert out.payload.evidence == index.version and out.payload.end is ReviewEnd.REPORTED
    assert [f.citations[0].source for f in out.payload.findings] == ["trial/1", "task/prompt.md"]
    assert len(out.payload.dropped) == 4 and "no readable parts" in out.payload.dropped[3][1]

    dups = [_finding(_cite("trial/1", 1, 1, "I answer 9.")), _finding(_cite("task/prompt.md", 0, 0, "six plus six"))]
    assert "duplicate finding" in await _text(tool, {"findings": dups, "accounts": solver})
    bad_accts = [
        {"trial": 9, "attribution": "solver", "reason": "x"},
        {"trial": 0, "attribution": "defect", "reason": "y"},
        {"trial": 0, "attribution": "solver", "reason": "z"},
    ]
    bad = await _text(tool, {"findings": [], "accounts": bad_accts})
    for msg in (
        "trial 9 is not",
        "account for trial 0 once",
        "trial 1 did not pass",
        "no surviving finding cites trial/0",
    ):
        assert msg in bad

    old_ok = ReviewFinding(FindingKind.AMBIGUOUS_PROMPT, "old", "fix", (Citation("trial/1", 1, 1, "I answer 9."),))
    old_bad = ReviewFinding(FindingKind.AMBIGUOUS_PROMPT, "stale", "fix", (Citation("trial/1", 1, 1, "missing"),))
    final = ev.FinalReportTool(index, earlier=(old_ok,))
    rev = _finding(_cite("task/prompt.md", 0, 0, "six plus six"), desc="rev", edit="e1")
    note = _finding(_cite("trial/0", 0, 0, "answer is 12"), desc="note", edit="e2")
    bad_n = _finding(_cite("trial/0", 0, 0, "wrong"), desc="bad", edit="e3")
    f_out = await final(Context(), json.dumps({"revise": [rev], "note": [note, bad_n], "accounts": defect}))
    assert isinstance(f_out, ReturnRequest) and isinstance(f_out.payload, SolveReview)
    assert [f.description for f in f_out.payload.findings] == ["rev"]
    assert [f.description for f in f_out.payload.notes] == ["note"] and len(f_out.payload.dropped) == 1
    assert "duplicate finding" in await _text(final, {"revise": [rev], "note": [rev], "accounts": solver})
    stale = await _text(ev.FinalReportTool(index, earlier=(old_bad,)), {"revise": [], "note": [], "accounts": defect})
    assert "no surviving finding cites trial/1" in stale

    trace = MemoryTraceSink()
    ctx = Context(trace=trace)
    tools = ev.evidence_tools(index, partial(ev.FinalReportTool, earlier=()))
    assert list(tools) == ["list_evidence", "read_evidence", "search_evidence", "report"]
    for name, payload in (
        ("list_evidence", {}),
        ("read_evidence", {"source": "trial/0"}),
        ("search_evidence", {"pattern": "12"}),
        ("report", {"revise": [], "note": [], "accounts": solver}),
    ):
        await tools[name](ctx, json.dumps(payload))
    assert trace.rows == []
