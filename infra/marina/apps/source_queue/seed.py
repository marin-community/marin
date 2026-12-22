# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn the snapshot of marin-community/marin#12649 into source-queue seed rows.

The snapshot lives in ``tests/fixtures/issue-12649.md`` and holds the issue body
followed by every comment, each prefixed with an ``<!-- issue:... -->`` marker.
Tables in that text carry the sources: a name, often a link, the issue's reason,
and sometimes a priority. This module parses those tables and writes
``seed_data.py``, which the application's migration inserts. ``tests/test_seed.py``
fails when the snapshot mentions a source that the seed rows do not cover.

Run ``python seed.py --write`` to regenerate the seed data.
"""

import argparse
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).parent
SNAPSHOT = ROOT / "tests" / "fixtures" / "issue-12649.md"
SEED_DATA = ROOT / "server" / "seed_data.py"
ATLAS_STATUS = ROOT / "atlas_status.json"
ATLAS_SOURCES_KEY = "sources"

COMMENT_MARKER = re.compile(r"^<!-- issue:12649:(body|comment):(?P<at>[^ ]+) by (?P<who>[^ ]+) -->$")
HEADING = re.compile(r"^(#{2,3}) (?P<title>.+?)$")
COUNT_SUFFIX = re.compile(r"\s*\(\d[^()]*\)$")
LINK_URL = re.compile(r"\((https?://[^)\s]+)\)|^https?://\S+$")
LICENSE = re.compile(
    r"(?:card license|license|licence|Lic)[: ]+(?P<note>[^;.|]+?)(?=[;.|]|$)",
    re.IGNORECASE,
)
LICENSE_FAIL = re.compile(r"(?:licen[cs]e|lic)\s+(?:FAIL|PASS|MISSING|REINSTATED|RESOLVED)\b[^;.|]*", re.IGNORECASE)
PRIORITIES = {"P0", "P1", "P2", "P3"}
LANE = re.compile(r"\b(ingest-[AB]|repair-[a-z0-9-]+|NEW-\d+ [a-z0-9-]+)\b")
BACKTICK = re.compile(r"`([^`]+)`")
TASK_COUNT = re.compile(r"^(\d[\d,]*)$")

Kind = Literal["rl", "sft"]
State = Literal["not_started", "in_progress", "blocked", "ingested", "rejected"]


class SectionSpec:
    """Map one issue heading to a queue state and its display category."""

    def __init__(self, state: State, category: str) -> None:
        self.state = state
        self.category = category


SECTIONS: dict[str, SectionSpec] = {
    "Backend support unproven — acceptance run required": SectionSpec("in_progress", "Backend support unproven"),
    "Grader environment not packaged (no registry image / build context)": SectionSpec(
        "in_progress", "Grader environment not packaged"
    ),
    "Grader defect (grader fails on its own population)": SectionSpec("in_progress", "Grader defect"),
    "Grader missing or grading census incomplete": SectionSpec("in_progress", "Grader missing"),
    "Measurement receipt chain unsealed at the declared pin": SectionSpec(
        "in_progress", "Measurement receipt chain unsealed"
    ),
    "Static retention zero (blocker contracts unqualified)": SectionSpec("in_progress", "Static retention zero"),
    "TaskSpec conversion missing": SectionSpec("in_progress", "TaskSpec conversion missing"),
    "Lexical remediation required": SectionSpec("in_progress", "Lexical remediation required"),
    "Terminal closures — not repair work": SectionSpec("rejected", "Terminal closures"),
    "Not yet ingested — ingest-queue candidates with no Atlas source at the pin": SectionSpec(
        "not_started", "Not yet ingested"
    ),
    "In progress": SectionSpec("in_progress", "Not yet ingested / In progress"),
    "Blocked": SectionSpec("blocked", "Not yet ingested / Blocked"),
    "Eval-only / skip / rejected — terminal": SectionSpec("rejected", "Eval-only / skip / rejected"),
    "Not started": SectionSpec("not_started", "Not yet ingested / Not started"),
    "Added 2026-12-17, priority not set": SectionSpec("not_started", "Added 2026-12-17 (priority not set)"),
    "EnvCommons candidates — Not started": SectionSpec("not_started", "EnvCommons (priority not set)"),
    "Deprecated": SectionSpec("rejected", "Deprecated"),
}

# Comments beyond the body carry tables without a heading of their own.
COMMENT_CATEGORIES: dict[str, SectionSpec] = {
    "2026-12-15T17:29:22Z": SectionSpec("not_started", "EnvCommons (priority not set)"),
    "2026-12-17T21:05:24Z": SectionSpec("not_started", "NVIDIA comment 2026-12-17 (priority not set)"),
    "2026-12-18T16:23:03Z": SectionSpec("not_started", "FineEnvs / OpenEnv comment 2026-12-18 (priority not set)"),
}


@dataclass
class IssueSource:
    """One source named by the issue, before queue fields are assigned."""

    origin: str
    section: str
    origin_label: str
    name: str
    url: str | None
    atlas_source_id: str | None
    task_count: int | None
    claims: tuple[str, ...]
    lane: str | None
    next_step: str | None
    reason: str | None
    license_note: str | None
    issue_priority: str | None
    kind: Kind
    state: State
    category: str
    notes: list[str] = field(default_factory=list)


def split_blocks(text: str) -> Iterator[tuple[str, str]]:
    """Yield ``(origin, markdown)`` for the body and each comment."""
    origin = "body"
    lines: list[str] = []
    for line in text.splitlines():
        match = COMMENT_MARKER.match(line)
        if match:
            if lines:
                yield origin, "\n".join(lines)
            origin = "body" if match.group(1) == "body" else match.group("at")
            lines = []
            continue
        lines.append(line)
    if lines:
        yield origin, "\n".join(lines)


def table_rows(lines: Iterable[str]) -> Iterator[tuple[str, list[str], list[list[str]]]]:
    """Yield ``(heading, header, rows)`` for every markdown table in ``lines``."""
    heading = ""
    header: list[str] = []
    rows: list[list[str]] = []
    for line in lines:
        title = HEADING.match(line)
        if title:
            if header and rows:
                yield heading, header, rows
            heading, header, rows = title.group("title"), [], []
            continue
        if not line.startswith("|"):
            if header and rows:
                yield heading, header, rows
                header, rows = [], []
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not header:
            header = cells
            continue
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        rows.append(cells)
    if header and rows:
        yield heading, header, rows


def cell(header: list[str], row: list[str], name: str) -> str:
    for index, column in enumerate(header):
        if column.lower().startswith(name.lower()) and index < len(row):
            return row[index]
    return ""


def strip_marks(text: str) -> str:
    return text.replace("**", "").strip()


def display_name(text: str) -> str:
    """Return a source name without markdown emphasis or code ticks."""
    return text.replace("`", "").replace("**", "").strip()


def clean_heading(title: str) -> str:
    return COUNT_SUFFIX.sub("", strip_marks(title))


def section_spec(title: str, origin: str) -> SectionSpec:
    cleaned = clean_heading(title)
    if cleaned:
        return SECTIONS.get(cleaned, SectionSpec("not_started", cleaned))
    return COMMENT_CATEGORIES.get(origin, SectionSpec("not_started", "Unclassified"))


def license_note(text: str) -> str | None:
    """Return the licence detail the issue records for a source, if any."""
    failed = LICENSE_FAIL.search(text)
    if failed:
        return failed.group(0).strip()
    found = LICENSE.search(text)
    if found:
        return found.group("note").strip()
    return None


def next_step_text(text: str) -> str | None:
    return strip_marks(text) or None


RL_ATLAS_TYPES = frozenset({"RLVR", "Agentic", "Alignment", "eval"})


def kind_for(name: str, prose: str, atlas_type: str | None) -> Kind:
    """Classify a source as RL or SFT, preferring Atlas metadata over its text."""
    if atlas_type in RL_ATLAS_TYPES:
        return "rl"
    for text in (name, prose):
        if re.search(r"SFT|sft scout|distill", text, re.IGNORECASE):
            return "sft"
        if re.search(r"\bRL\b|RLVR|\bRL-|RL data|reinforcement", text):
            return "rl"
    return "rl"


def priority_of(text: str) -> str | None:
    value = strip_marks(text)
    return value if value in PRIORITIES else None


def task_count_of(text: str) -> int | None:
    value = strip_marks(text).replace(",", "")
    return int(value) if TASK_COUNT.match(value) else None


def lane_of(text: str) -> str | None:
    found = LANE.search(strip_marks(text))
    return found.group(1) if found else None


def atlas_id_of(text: str) -> str | None:
    """Return the Atlas source id a table cell names, ignoring prose."""
    backticked = BACKTICK.search(text)
    if backticked:
        return backticked.group(1)
    value = strip_marks(text)
    return value if re.fullmatch(r"[A-Za-z0-9_.-]+:[^\s`]+", value) else None


def split_members(label: str) -> tuple[list[str], str]:
    """Split a grouped issue row into the individual datasets it names.

    Returns the member names and any shared tail (a trailing parenthetical that
    describes the whole group). Only separators outside parentheses split a row,
    and rows with an ellipsis stay whole because their members cannot be
    enumerated.
    """
    text = strip_marks(label)
    if "…" in text or "..." in text:
        return [text], ""
    prefix = ""
    body = text
    colon = top_level_index(text, ": ")
    if colon > 0 and len(top_level_split(text[colon + 2 :], False)) > 1:
        prefix, body = f"{text[:colon]}: ", text[colon + 2 :]
    tail = ""
    if body.endswith(")"):
        opening = matching_open(body)
        if opening > 0:
            tail = body[opening + 1 : -1]
            body = body[:opening].rstrip()
    parts = [part.strip(" .") for part in top_level_split(body, body.count(" / ") > 1)]
    parts = [part for part in parts if len(part) > 1]
    if len(parts) < 2 or len(parts) > 8:
        return [text], ""
    return [f"{prefix}{part}" for part in parts], tail


def top_level_index(text: str, needle: str) -> int:
    """Return the index of ``needle`` at parenthesis depth zero, or -1."""
    depth = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(needle, index):
            return index
    return -1


def top_level_split(text: str, allow_slash: bool) -> list[str]:
    """Split on commas, semicolons and optionally slashes outside parentheses."""
    parts: list[str] = []
    start = 0
    depth = 0
    index = 0
    while index < len(text):
        character = text[index]
        if character == "(":
            depth += 1
        elif character == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            for separator, width in ((", ", 2), ("; ", 2), (" / ", 3)):
                if (separator != " / " or allow_slash) and text.startswith(separator, index):
                    parts.append(text[start:index])
                    index += width
                    start = index
                    break
            else:
                index += 1
            continue
        index += 1
    parts.append(text[start:])
    return parts


def matching_open(text: str) -> int:
    """Return the index of the parenthesis that closes a trailing group."""
    depth = 0
    for index in range(len(text) - 1, -1, -1):
        character = text[index]
        if character == ")":
            depth += 1
        elif character == "(":
            depth -= 1
            if depth == 0:
                return index
    return -1





def parse_source_row(header: list[str], row: list[str], origin: str, section: str) -> list[IssueSource]:
    """Parse one row of a source table, expanding grouped labels."""
    spec = section_spec(section, origin)
    name_cell = cell(header, row, "Source") or cell(header, row, "Candidate") or cell(header, row, "Dataset")
    link = cell(header, row, "Link")
    reason = cell(header, row, "Reason") or cell(header, row, "Status") or cell(header, row, "Description")
    claims = cell(header, row, "Claims")
    lane = cell(header, row, "Last lane")
    step = cell(header, row, "Next step") or cell(header, row, "Replaced by")
    priority_cell = cell(header, row, "Priority")
    tasks = cell(header, row, "Tasks")

    label = strip_marks(name_cell)
    members, tail = split_members(label)
    atlas_id = atlas_id_of(name_cell)
    url = LINK_URL.search(link.strip())
    url_value = url.group(1) if url and url.group(1) else (url.group(0) if url else None)
    prose = " ".join([label, reason, claims, step])
    claim_list = tuple(part.strip() for part in claims.split("·") if part.strip())
    licence = license_note(prose)
    priority = priority_of(priority_cell)
    state = spec.state
    if strip_marks(priority_cell) == "Rejected":
        state = "rejected"
    notes = []
    if claim_list:
        notes.append(f"claims: {' · '.join(claim_list)}")
    notes.extend(part for part in (strip_marks(reason), strip_marks(step) if step else "", tail) if part)

    sources: list[IssueSource] = []
    for member in members:
        sources.append(
            IssueSource(
                origin=origin,
                section=clean_heading(section) or spec.category,
                origin_label=label,
                name=display_name(member),
                url=url_value,
                atlas_source_id=atlas_id if member == label else None,
                task_count=task_count_of(tasks),
                claims=claim_list,
                lane=lane_of(lane) or None,
                next_step=next_step_text(step) if step else None,
                reason=strip_marks(reason) or None,
                license_note=licence,
                issue_priority=priority,
                kind=kind_for(member, " ".join([reason, claims, tail]), None),
                state=state,
                category=spec.category,
                notes=notes,
            )
        )
    return sources



def parse_source_tables(text: str) -> list[IssueSource]:
    """Return every source the snapshot names, in document order."""
    sources: list[IssueSource] = []
    for origin, markdown in split_blocks(text):
        for heading, header, rows in table_rows(markdown.splitlines()):
            if not header or header[0] not in {"Source", "Candidate", "Dataset"}:
                continue
            for row in rows:
                sources.extend(parse_source_row(header, row, origin, heading))
    return sources


def source_key(source: IssueSource) -> str:
    """Return the stable identity of a source row."""
    if source.atlas_source_id:
        return source.atlas_source_id
    slug = re.sub(r"[^a-z0-9]+", "-", source.name.lower()).strip("-")
    return f"candidate:{slug}"


def seed_rows(sources: Iterable[IssueSource], atlas: dict[str, dict]) -> list[dict]:
    """Build the seed rows, deduplicating later repeats of the same source."""
    rows: dict[str, dict] = {}
    for source in sources:
        key = source_key(source)
        atlas_record = atlas.get(source.atlas_source_id or "") if source.atlas_source_id else None
        if key in rows:
            existing = rows[key]
            existing["issue_sections"].append(source.section)
            continue
        kind = source.kind
        if atlas_record:
            kind = kind_for(source.name, " ".join(source.notes), atlas_record.get("type"))
        state = "ingested" if (atlas_record or {}).get("status") == "Available" else source.state
        rows[key] = {
            "key": key,
            "name": source.name,
            "url": source.url or (atlas_record or {}).get("url"),
            "kind": kind,
            "state": state,
            "issue_priority": source.issue_priority,
            "category": source.category,
            "license_notes": source.license_note,
            "owner": source.lane,
            "notes": " · ".join(source.notes) or None,
            "atlas_source_id": source.atlas_source_id,
            "atlas_status": (atlas_record or {}).get("status"),
            "ingested_by": "atlas-reconcile" if state == "ingested" else None,
            "origin": source.origin,
            "origin_label": source.origin_label,
            "issue_sections": [source.section],
            "task_count": source.task_count,
            "claims": list(source.claims),
        }
    return list(rows.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite seed_data.py")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--atlas", type=Path, default=None, help="Atlas /api/sources JSON to reconcile against")
    args = parser.parse_args()

    sources = parse_source_tables(args.snapshot.read_text())
    atlas = load_atlas(args.atlas or ATLAS_STATUS)
    rows = seed_rows(sources, atlas)
    write_report(rows)
    if args.atlas:
        write_atlas_status(args.atlas)
    if args.write:
        write_seed_data(rows)


def write_atlas_status(path: Path) -> None:
    """Commit the reduced Atlas catalog the seed and the app reconcile against."""
    import json

    payload = json.loads(path.read_text())
    records = [
        {
            "id": source["id"],
            "status": source.get("status"),
            "url": source.get("url"),
            "type": source.get("type"),
        }
        for source in payload["sources"]
    ]
    document = {
        "captured_at": payload.get("synced_at") or payload.get("created_at"),
        "load_id": payload.get("load_id"),
        "counts": payload.get("counts"),
        ATLAS_SOURCES_KEY: records,
    }
    ATLAS_STATUS.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(f"wrote {ATLAS_STATUS} ({len(records)} available sources)")


def load_atlas(path: Path) -> dict[str, dict]:
    """Read the reduced Atlas catalog the queue reconciles against."""
    import json

    if not path.exists():
        return {}
    document = json.loads(path.read_text())
    return {record["id"]: record for record in document[ATLAS_SOURCES_KEY]}



def write_report(rows: list[dict]) -> None:
    from collections import Counter

    print(f"rows: {len(rows)}")
    print("kind:", Counter(row["kind"] for row in rows))
    print("state:", Counter(row["state"] for row in rows))
    print("category:", Counter(row["category"] for row in rows))
    print("matched atlas ids:", sum(1 for row in rows if row["atlas_source_id"]))


def write_seed_data(rows: list[dict]) -> None:
    lines = [
        "# Copyright The Marin Authors",
        "# SPDX-License-Identifier: Apache-2.0",
        "",
        '"""Seed rows generated from marin-community/marin#12649 by seed.py."""',
        "",
        "SOURCES: list[dict] = [",
    ]
    for row in sorted(rows, key=lambda item: item["key"]):
        lines.append(f"    {row!r},")
    lines.append("]")
    SEED_DATA.write_text("\n".join(lines) + "\n")
    print(f"wrote {SEED_DATA} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
