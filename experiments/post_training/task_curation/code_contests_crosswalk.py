# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Crosswalk ByteDance-Seed Code-Contests-Plus problems against live TaskTrove CodeContests tasks.

The competitive lane admits Code-Contests-Plus and TaskTrove ``code-contests-noblock`` from different
upstream releases. Their task ids carry no shared identity, and the TaskTrove archives record an empty
contest id for every LiveCodeBench row, so a duplicate has to be found from the problem a row states.
Two exact identities are safe: a CodeChef problem code, which is both the Code-Contests-Plus id and the
TaskTrove heading, and a normalized statement prefix, which both releases copy from the same problem
text. A shared title alone is not identity (many contests have a problem called "Tree"), so it is not
used.

Usage:

    python -m experiments.post_training.task_curation.code_contests_crosswalk --receipt-uri s3://…
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.language_census import archive_files

CODE_CONTESTS_REPO = "ByteDance-Seed/Code-Contests-Plus"
CODE_CONTESTS_REVISION = "96c850540fade31d384a25766461e0da6b08f5fc"
CODE_CONTESTS_PARTS = "ccplus_1x/"
CODE_CONTESTS_SOURCE = "CodeChef"
TASKTROVE_REPO = "open-thoughts/TaskTrove"
TASKTROVE_REVISION = "02923004846e4e73862c20962f823a6d05100e7a"
TASKTROVE_CONFIG = "DCAgent__code-contests-noblock"
HEADING = re.compile(r"^\s*#\s*(.+?)\s*$", re.MULTILINE)
CONTEST_INFORMATION = re.compile(r"\n## Contest Information.*$", re.DOTALL)
PROBLEM_DESCRIPTION = re.compile(r"^\s*## Problem Description\s*", re.MULTILINE)
DESCRIPTION_LABEL = re.compile(r"^\s*Problem description\.\s*", re.MULTILINE)
NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")
STATEMENT_PREFIX_LENGTH = 800


@dataclass(frozen=True)
class ProblemRecord:
    """One competitive-programming problem, its short id and the statement both releases copy."""

    problem_id: str
    source: str
    statement_prefix: str
    case_count: int


@dataclass(frozen=True)
class CrosswalkMatch:
    """A Code-Contests-Plus problem that already exists in TaskTrove."""

    problem_id: str
    source: str
    trove_task_ids: tuple[str, ...]
    ccp_cases: int
    trove_cases: tuple[int, ...]
    basis: str


@dataclass(frozen=True)
class CrosswalkReport:
    """The join's exact counts and the matched problems the competitive lane must handle."""

    ccp_problems: int
    trove_tasks: int
    matches: tuple[CrosswalkMatch, ...]

    @property
    def matched_ccp_problems(self) -> int:
        return len(self.matches)

    @property
    def matched_trove_tasks(self) -> int:
        return len({task_id for match in self.matches for task_id in match.trove_task_ids})

    @property
    def upgrades(self) -> tuple[CrosswalkMatch, ...]:
        """Matches where Code-Contests-Plus grades more cases than the TaskTrove task does."""
        return tuple(match for match in self.matches if match.ccp_cases > max(match.trove_cases, default=0))

    def receipt(self) -> dict:
        return {
            "ccp_problems": self.ccp_problems,
            "trove_tasks": self.trove_tasks,
            "matched_ccp_problems": self.matched_ccp_problems,
            "matched_trove_tasks": self.matched_trove_tasks,
            "upgrade_candidates": len(self.upgrades),
            "matches": [match.__dict__ for match in self.matches],
        }


def normalize(text: str) -> str:
    """Lower-case letters and digits only, which tolerates punctuation and spacing drift."""
    return NON_ALPHANUMERIC.sub("", text.lower())


def statement_prefix(*parts: str) -> str:
    """The normalized leading statement text both releases copy from the same problem."""
    return normalize("\n".join(part.strip() for part in parts))[:STATEMENT_PREFIX_LENGTH]


def statement_body(instruction: str) -> str:
    """The problem statement without the release's heading, section label or contest metadata."""
    body = HEADING.sub("", instruction, count=1)
    body = CONTEST_INFORMATION.sub("", body)
    body = PROBLEM_DESCRIPTION.sub("", body)
    return DESCRIPTION_LABEL.sub("", body)


def first_heading(instruction: str) -> str:
    """The task's leading heading, which TaskTrove stores the CodeChef problem code in."""
    match = HEADING.search(instruction)
    return match.group(1) if match else ""


def crosswalk(ccp: Iterable[ProblemRecord], trove: Iterable[ProblemRecord]) -> CrosswalkReport:
    """Join the two populations on a CodeChef code and then on an exact statement prefix."""
    ccp_rows = list(ccp)
    trove_rows = list(trove)
    by_id: dict[str, list[ProblemRecord]] = defaultdict(list)
    by_statement: dict[str, list[ProblemRecord]] = defaultdict(list)
    for row in trove_rows:
        if row.problem_id:
            by_id[normalize(row.problem_id)].append(row)
        if row.statement_prefix:
            by_statement[row.statement_prefix].append(row)

    matches: list[CrosswalkMatch] = []
    seen: set[str] = set()
    for row in ccp_rows:
        if row.problem_id in seen:
            continue
        candidates: list[ProblemRecord] = []
        basis = ""
        if row.source == CODE_CONTESTS_SOURCE:
            candidates = by_id.get(normalize(row.problem_id), [])
            basis = "codechef_id"
        if not candidates:
            candidates = by_statement.get(row.statement_prefix, [])
            basis = "statement_prefix"
        if not candidates:
            continue
        seen.add(row.problem_id)
        matches.append(
            CrosswalkMatch(
                problem_id=row.problem_id,
                source=row.source,
                trove_task_ids=tuple(sorted(candidate.problem_id for candidate in candidates)),
                ccp_cases=row.case_count,
                trove_cases=tuple(candidate.case_count for candidate in candidates),
                basis=basis,
            )
        )
    return CrosswalkReport(ccp_problems=len(ccp_rows), trove_tasks=len(trove_rows), matches=tuple(matches))


def ccp_problems(repo: str, revision: str) -> list[ProblemRecord]:
    """Read every Code-Contests-Plus ``1x`` problem's id, source, statement and case count."""
    api = HfApi()
    parts = sorted(
        entry.path
        for entry in api.list_repo_tree(repo, revision=revision, repo_type="dataset", recursive=True)
        if entry.path.startswith(CODE_CONTESTS_PARTS)
    )
    if not parts:
        raise FileNotFoundError(f"No {CODE_CONTESTS_PARTS} parts under {repo}@{revision}")
    records: list[ProblemRecord] = []
    for part in parts:
        local = hf_hub_download(repo_id=repo, filename=part, revision=revision, repo_type="dataset")
        for batch in pq.ParquetFile(local).iter_batches(
            batch_size=16, columns=["id", "source", "title", "description", "test_cases"]
        ):
            for row in batch.to_pylist():
                records.append(
                    ProblemRecord(
                        problem_id=str(row["id"]),
                        source=str(row.get("source") or ""),
                        statement_prefix=statement_prefix(
                            str(row.get("title") or ""), str(row.get("description") or "")
                        ),
                        case_count=len(row.get("test_cases") or []),
                    )
                )
    return records


def tasktrove_problems(repo: str, revision: str, config: str) -> list[ProblemRecord]:
    """Read every TaskTrove CodeContests task's heading, statement and hidden case count."""
    local = hf_hub_download(repo_id=repo, filename=f"{config}/tasks.parquet", revision=revision, repo_type="dataset")
    records: list[ProblemRecord] = []
    index = 0
    for batch in pq.ParquetFile(local).iter_batches(batch_size=64, columns=["task_binary"]):
        for row in batch.to_pylist():
            files = archive_files(row["task_binary"])
            instruction = files.get("instruction.md", b"").decode("utf-8", "replace")
            cases = json.loads(files.get("tests/test_data.json", b"{}").decode("utf-8", "replace") or "{}")
            heading = first_heading(instruction)
            records.append(
                ProblemRecord(
                    problem_id=heading or str(index),
                    source="TaskTrove",
                    statement_prefix=statement_prefix(statement_body(instruction)),
                    case_count=len(cases.get("inputs") or []),
                )
            )
            index += 1
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt-uri", required=True, type=str)
    args = parser.parse_args()
    report = crosswalk(
        ccp_problems(CODE_CONTESTS_REPO, CODE_CONTESTS_REVISION),
        tasktrove_problems(TASKTROVE_REPO, TASKTROVE_REVISION, TASKTROVE_CONFIG),
    )
    document = report.receipt()
    StoragePath(args.receipt_uri).write_bytes(json.dumps(document, indent=1).encode(), auto_mkdir=True)
    print(json.dumps({key: value for key, value in document.items() if key != "matches"}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
