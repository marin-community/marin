# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only evidence index and tools for solve-review over solver trials and task files."""

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import override

from pydantic import BaseModel, ConfigDict
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes, resource_inventory, resource_signature

from taskforge.content_hash import digest
from taskforge.effects.context import Context
from taskforge.harness.protocol import ReturnRequest, Tool, ToolResult
from taskforge.harness.tools.standard import ValidatedTool
from taskforge.models import Attribution, Citation, ReviewEnd, ReviewFinding, SolveReview, TrialAccount

PAGE_ROOM = 120
MIN_OUTPUT_CHARS = 2 * PAGE_ROOM
SEARCH_CONTEXT = 120
TRIAL = "trial/"
TASK = "task/"
RESOURCE = "resource/"
_FINDING_HELP = (
    "Findings have `kind`, `description`, `edit`, and `citations` ({source, start, end, quote} verbatim from "
    "start..end). `accounts` gives each unpassed trial {trial, attribution (solver|defect|uninformative), reason}."
)


@dataclass(frozen=True, slots=True)
class Source:
    """One readable evidence unit: a trial's messages plus grade, or a task file's lines."""

    name: str
    summary: str
    parts: tuple[str, ...]


def text_source(name: str, text: str, prefix: str = "") -> Source:
    """Build a line-indexed ``Source`` from decoded text."""
    lines = tuple(text.splitlines())
    return Source(name, f"{name}: {prefix}lines={len(lines)} chars={len(text)}", lines)


def resource_sources(task: TaskSpec) -> tuple[Source, ...]:
    """Build ``resource/<role>/<path>`` sources from ``task``'s shared resource inventory."""
    out: list[Source] = []
    for role, res in resource_inventory(task):
        name = f"{RESOURCE}{role}/{res.path}"
        data = resource_bytes(res)
        about = json.dumps(resource_signature(role, res, data), sort_keys=True, default=str)
        try:
            out.append(text_source(name, data.decode(), f"{about} "))
        except UnicodeDecodeError:
            out.append(Source(name, f"{name}: {about} binary (not UTF-8), not readable as text", ()))
    return tuple(out)


def _norm(text: str) -> str:
    return " ".join(text.split())


def _paginate(
    items: Iterable[str],
    cap: int,
    on_more: Callable[[int, int | None, int], str],
    start: int = 0,
    offset: int = 0,
    header_fn: Callable[[int, int], str] | None = None,
    on_end: str = "",
    on_empty: str = "",
) -> str:
    """Pack ``items`` from ``(start, offset)`` into ``cap`` chars, reserving ``PAGE_ROOM`` for footers."""
    out: list[str] = []
    room = cap - PAGE_ROOM
    it = iter(items)
    for _ in range(start):
        if next(it, None) is None:
            return on_empty
    for index, raw in enumerate(it, start=start):
        skip = offset if index == start else 0
        text = raw[skip:]
        hdr = header_fn(index, skip) if header_fn is not None else None
        hdr_cost = (len(hdr) + 1) if hdr is not None else 0
        fits = hdr_cost + len(text) + 1 <= room
        if not fits and out and (header_fn is None or hdr_cost + 2 > room):
            return "\n".join((*out, on_more(index, None, 1 + sum(1 for _ in it))))
        kept = len(text) if fits else (min(len(text), max(room - hdr_cost - 1, 1)) if text else 0)
        if hdr is not None:
            out.append(hdr)
        out.append(text[:kept])
        room -= hdr_cost + kept + 1
        if kept < len(text):
            return "\n".join((*out, on_more(index, skip + kept, sum(1 for _ in it))))
    return ("\n".join((*out, on_end) if on_end else out) if out else "") or on_empty


@dataclass(frozen=True, slots=True)
class Evidence:
    """Ordered evidence index with a SHA-256 ``version`` computed once at build time."""

    sources: Mapping[str, Source]
    unpassed: frozenset[int]
    output_chars: int
    version: str

    @classmethod
    def build(cls, sources: Sequence[Source], unpassed: frozenset[int], output_chars: int) -> "Evidence":
        if output_chars < MIN_OUTPUT_CHARS:
            raise ValueError(f"output_chars must be >= {MIN_OUTPUT_CHARS}, got {output_chars}")
        by_name: dict[str, Source] = {}
        for source in sources:
            if source.name in by_name:
                raise ValueError(f"Duplicate evidence source address: {source.name!r}")
            by_name[source.name] = source
        return cls(MappingProxyType(by_name), unpassed, output_chars, digest(tuple(by_name.values())))

    def listing(self, start: int = 0, offset: int = 0) -> str:
        def on_more(i: int, o: int | None, n: int) -> str:
            if o is not None:
                return f"[source {i} continues: list_evidence start={i} offset={o}]"
            return f"[{n} more sources: list_evidence start={i}]"

        items = (s.summary for s in self.sources.values())
        return _paginate(items, self.output_chars, on_more, max(start, 0), max(offset, 0), on_empty="No more sources")

    def read(self, name: str, start: int = 0, offset: int = 0) -> str:
        source = self.sources.get(name)
        if source is None:
            return f"No source {name!r}; list_evidence lists them"
        if not 0 <= start < len(source.parts) or not 0 <= offset <= len(source.parts[start]):
            return f"need 0 <= start < {len(source.parts)} and 0 <= offset <= that part's length"
        return _paginate(
            source.parts,
            self.output_chars,
            lambda i, o, _: f"[page ends: read start={i} offset={o or 0} next]",
            start,
            offset,
            lambda i, s: f"--- part {i}" + (f" from character {s}" if s else "") + " ---",
            "[end of source]",
        )

    def search(self, pattern_text: str, sources: Sequence[str] = ()) -> str:
        try:
            pattern = re.compile(pattern_text, re.IGNORECASE)
        except re.error as error:
            return f"Invalid pattern: {error}"
        if unknown := [name for name in sources if name not in self.sources]:
            return f"No sources {unknown}; list_evidence lists them"
        lines = (
            f"{s.name} #{idx}: {_norm(t[max(0, m.start() - SEARCH_CONTEXT) : m.end() + SEARCH_CONTEXT])}"
            for s in self.sources.values()
            if not sources or s.name in sources
            for idx, t in enumerate(s.parts)
            for m in pattern.finditer(t)
        )
        return _paginate(
            lines,
            self.output_chars,
            lambda _i, _o, n: f"[{n} more matches; narrow the pattern or the sources]",
            on_empty="No matches",
        )

    def _citation_problem(self, c: Citation) -> str | None:
        source = self.sources.get(c.source)
        if source is None:
            return f"cites {c.source!r}, which is not in the evidence"
        if not source.parts:
            return f"cites {c.source}, which has no readable parts"
        if not 0 <= c.start <= c.end < len(source.parts):
            return f"cites {c.source} #{c.start}..{c.end}, outside its parts 0..{len(source.parts) - 1}"
        quote = _norm(c.quote)
        if not quote or quote not in _norm("\n".join(source.parts[c.start : c.end + 1])):
            return f"its quote does not occur verbatim in {c.source} #{c.start}..{c.end}"
        return None

    def check_findings(
        self, findings: Sequence[ReviewFinding]
    ) -> tuple[tuple[ReviewFinding, ...], tuple[tuple[ReviewFinding, str], ...]]:
        kept: list[ReviewFinding] = []
        dropped: list[tuple[ReviewFinding, str]] = []
        for f in findings:
            if problems := [p for c in f.citations if (p := self._citation_problem(c)) is not None]:
                dropped.append((f, "; ".join(problems)))
            else:
                kept.append(f)
        return tuple(kept), tuple(dropped)

    def verify_report(
        self,
        findings: Sequence[ReviewFinding],
        accounts: Sequence[TrialAccount],
        *,
        notes: Sequence[ReviewFinding] = (),
        earlier: Sequence[ReviewFinding] = (),
    ) -> ToolResult | ReturnRequest[SolveReview]:
        t_counts = Counter(a.trial for a in accounts)
        problems = [f"trial {t} is not a solver trial" for t in t_counts if f"{TRIAL}{t}" not in self.sources]
        problems += [f"account for trial {t} once" for t, n in t_counts.items() if n > 1]
        problems += [f"trial {t} did not pass and needs an account" for t in sorted(self.unpassed - t_counts.keys())]
        f_counts = Counter(f.key for f in (*findings, *notes))
        problems += [f"duplicate finding: {d!r}; report each finding once" for (_, d, _), n in f_counts.items() if n > 1]
        kept_findings, dropped_findings = self.check_findings(findings)
        kept_notes, dropped_notes = self.check_findings(notes)
        dropped = (*dropped_findings, *dropped_notes)
        cited = {c.source for f in (*kept_findings, *kept_notes, *self.check_findings(earlier)[0]) for c in f.citations}
        why = "".join(f" ({reason})" for _, reason in dropped)
        problems += [
            f"trial {a.trial} is attributed to a task defect, but no surviving finding cites {TRIAL}{a.trial}{why}"
            for a in accounts
            if a.attribution is Attribution.DEFECT and f"{TRIAL}{a.trial}" not in cited
        ]
        if problems:
            return ToolResult("Invalid report: " + "; ".join(problems) + ". Fix these and call report again.")
        review = SolveReview(self.version, ReviewEnd.REPORTED, kept_findings, dropped, tuple(accounts), notes=kept_notes)
        return ReturnRequest("report", review)


class _Args(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _EvidenceTool[A](ValidatedTool[A]):
    def __init__(self, evidence: Evidence) -> None:
        self.evidence = evidence


class ListTool(_EvidenceTool["ListTool.Args"]):
    class Args(_Args):
        start: int = 0
        offset: int = 0

    name = "list_evidence"
    description = "List evidence sources with sizes and summaries from `start` and `offset`."
    args_type = Args

    @override
    async def run(self, ctx: Context, args: Args) -> ToolResult:
        return ToolResult(self.evidence.listing(args.start, args.offset))


class ReadTool(_EvidenceTool["ReadTool.Args"]):
    class Args(_Args):
        source: str
        start: int = 0
        offset: int = 0

    name = "read_evidence"
    description = "Read one source from part `start`, `offset` chars in; bounded per page with continuation marker."
    args_type = Args

    @override
    async def run(self, ctx: Context, args: Args) -> ToolResult:
        return ToolResult(self.evidence.read(args.source, args.start, args.offset))


class SearchTool(_EvidenceTool["SearchTool.Args"]):
    class Args(_Args):
        pattern: str
        sources: tuple[str, ...] = ()

    name = "search_evidence"
    description = "Search listed sources (or all) with a case-insensitive regex, returning bounded context snippets."
    args_type = Args

    @override
    async def run(self, ctx: Context, args: Args) -> ToolResult:
        return ToolResult(self.evidence.search(args.pattern, args.sources))


class ReportTool(_EvidenceTool["ReportTool.Args"]):
    class Args(_Args):
        findings: tuple[ReviewFinding, ...]
        accounts: tuple[TrialAccount, ...]

    name = "report"
    description = "Finish the review; `findings` is empty when trials show no task defect. " + _FINDING_HELP
    args_type = Args

    @override
    async def run(self, ctx: Context, args: Args) -> ToolResult | ReturnRequest[SolveReview]:
        return self.evidence.verify_report(args.findings, args.accounts)


class FinalReportTool(_EvidenceTool["FinalReportTool.Args"]):
    class Args(_Args):
        revise: tuple[ReviewFinding, ...]
        note: tuple[ReviewFinding, ...]
        accounts: tuple[TrialAccount, ...]

    name = "report"
    description = "Finish final review with NEW findings split into `revise` and `note`. " + _FINDING_HELP
    args_type = Args

    def __init__(self, evidence: Evidence, earlier: Sequence[ReviewFinding] = ()) -> None:
        super().__init__(evidence)
        self.earlier = tuple(earlier)

    @override
    async def run(self, ctx: Context, args: Args) -> ToolResult | ReturnRequest[SolveReview]:
        return self.evidence.verify_report(args.revise, args.accounts, notes=args.note, earlier=self.earlier)


def evidence_tools(evidence: Evidence, report_tool: Callable[[Evidence], Tool[object]]) -> dict[str, Tool[object]]:
    """Build the read-only evidence tool map plus the stage's report tool."""
    return {
        t.schema.name: t for t in (ListTool(evidence), ReadTool(evidence), SearchTool(evidence), report_tool(evidence))
    }
