# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Describe what a training task selection contains, and diff two selections.

The report reads a selection's ``train.parquet`` and derives one fact row per task: family, source,
sub-source, difficulty, topic, agentic flag, answer type, grader kind, populated TaskSpec labels,
and digests for exact, contract, prompt and prompt-template duplicates. It then writes bucket counts
and shares, cross-tabs, missing-label counts and duplicate rates as CSV, JSON and Markdown.

Difficulty comes from the selection's ``difficulty`` column when a selection step filled it. Otherwise
an optional pass-rate labels file is joined on the prompt text: a label matches a task when the task's
normalized user prompt appears inside the label's prompt, because labelled prompts carry an extra
answer-format instruction around the task text.
"""

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, TextMessage, grades_in_agent_machine, grades_with_judge
from taskcompendium.pipeline.fingerprints import deduplication_key

from experiments.post_training.task_curation.selection import (
    SUMMARY_FILENAME,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    GraderKind,
    _grader_kind,
    _parquet_rows,
)

TASK_FACTS_FILENAME = "tasks.parquet"
TABLES_FILENAME = "tables.json"
REPORT_FILENAME = "report.md"
CHECKS_FILENAME = "checks.json"
LABEL_JOIN_FILENAME = "label_join.json"
UNRATED = "unrated"
UNTAGGED = "untagged"
MISSING_VALUES = frozenset({"", UNTAGGED, UNRATED})
NO_SUBSOURCE = "-"
# Label keys with more distinct values than this are identifiers, not strata.
MAX_LABEL_VALUES = 50
# Shortest normalized prompt that may match inside a longer labelled prompt; shorter ones must match exactly.
MIN_CONTAINED_PROMPT = 60
DIGEST_CHARACTERS = 16
# Normalized prompt characters compared to find sources whose prompts share one instruction scaffold.
PREFIX_CHARACTERS = 200
STRATA = ("family", "source", "subsource", "difficulty", "topic", "agentic", "answer_type", "grader_kind")
CROSS_TABS = (("family", "difficulty"), ("family", "agentic"), ("family", "grader_kind"), ("family", "subsource"))


class DifficultyOrigin(StrEnum):
    SELECTION = "selection"
    LABELS = "labels"
    NONE = "none"


@dataclass(frozen=True)
class TaskFacts:
    """One selected task, reduced to the fields the report counts."""

    row: int
    task_id: str
    task_digest: str
    contract: str
    family: str
    source: str
    subsource: str
    aai_category: str
    topic: str
    difficulty: str
    difficulty_origin: str
    pass_rate: float | None
    agentic: bool
    answer_type: str
    grader_kind: str
    tags: str
    prompt_chars: int
    prompt_digest: str
    template_digest: str
    prefix_digest: str
    unknown_fields: str


@dataclass(frozen=True)
class PassRate:
    passed: int
    attempts: int

    @property
    def rate(self) -> float:
        return self.passed / self.attempts


@dataclass(frozen=True)
class LabelJoin:
    """Pass rates joined to task rows, and how many label rows found no task or several."""

    rates: dict[int, PassRate]
    unmatched: int
    ambiguous: int


@dataclass(frozen=True)
class SelectionRead:
    """Task facts, user prompts keyed by row index, and counts of TaskSpec label values."""

    facts: pd.DataFrame
    prompts: dict[int, str]
    labels: pd.DataFrame


@dataclass(frozen=True)
class SummaryMismatch:
    """A count in the selection's summary.json that differs from what the report read."""

    key: str
    summary: object
    read: object


@dataclass(frozen=True)
class SelectionReport:
    facts: pd.DataFrame
    tables: dict[str, pd.DataFrame]
    checks: list[SummaryMismatch]
    label_join: LabelJoin | None


def selection_train_path(selection: str) -> StoragePath:
    """Accept a selection directory or its ``train.parquet``."""
    path = StoragePath(selection)
    return path if selection.endswith(".parquet") else path / TRAIN_FILENAME


def short_source(source: str) -> str:
    """Name a released source by its dataset directory, without revision or file name."""
    path = source.split("@", 1)[0].removesuffix("/tasks.parquet").rstrip("/")
    return path.rsplit("/", 1)[-1] or source


def known_task_spec(task: dict) -> tuple[TaskSpec, tuple[str, ...]]:
    """Validate a task, setting aside top-level fields this checkout's TaskSpec does not define.

    Selections built on newer branches can carry fields main does not know yet. The report reads only
    fields main defines, so it names the set-aside fields instead of failing; the contract digest then
    ignores them.
    """
    unknown = tuple(sorted(task.keys() - TaskSpec.model_fields.keys()))
    known = {key: value for key, value in task.items() if key not in unknown}
    return TaskSpec.model_validate(known), unknown


def user_prompt(task: TaskSpec) -> str:
    return "\n".join(
        event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
    )


def normalized_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def prompt_template(text: str) -> str:
    """Mask numbers so that prompts generated from one template with different values collide."""
    return re.sub(r"[^a-z#]", "", re.sub(r"\d+", "#", text.lower()))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:DIGEST_CHARACTERS]


def subsource(task: TaskSpec) -> str:
    """A finer split than the source: an upstream subset label, or the first path segment of the source row."""
    for key in ("subset_id", "swe_rebench_base_group"):
        value = task.labels.get(key)
        if isinstance(value, str) and value:
            return value
    row = task.source.row or ""
    head = row.split("/", 1)[0]
    return head if "/" in row and "." not in head else NO_SUBSOURCE


def grader_kind(task: TaskSpec) -> GraderKind:
    """The selection's grader kind, where a judge-free grader on the agent's own machine is a package grader."""
    if grades_in_agent_machine(task.grader) and not grades_with_judge(task.grader):
        return GraderKind.PACKAGE
    return _grader_kind(task)


def difficulty_bucket(pass_rate: float) -> str:
    if pass_rate == 0:
        return "never_solved"
    if pass_rate == 1:
        return "always_solved"
    return "rarely_solved" if pass_rate <= 0.25 else "mostly_solved" if pass_rate >= 0.75 else "sometimes_solved"


def read_parquet(location: str, columns: list[str] | None = None) -> pd.DataFrame:
    with StoragePath(location).open("rb") as stream:
        return pd.read_parquet(stream, columns=columns)


def _rows(path: StoragePath) -> Iterator[dict]:
    with path.open("rb") as stream:
        columns = pq.ParquetFile(stream).schema_arrow.names
    return _parquet_rows(path, *columns)


def read_selection(path: StoragePath) -> SelectionRead:
    """Read one fact row per task, its user prompt and its label values in one pass over the parquet."""
    facts: list[TaskFacts] = []
    prompts: dict[int, str] = {}
    label_counts: dict[tuple[str, str], int] = defaultdict(int)
    for index, row in enumerate(_rows(path)):
        task_json = row.pop(TASK_SPEC_COLUMN)
        task_dict = json.loads(task_json)
        task, unknown = known_task_spec(task_dict)
        for key, value in task.labels.items():
            label_counts[(key, value)] += 1
        prompt = user_prompt(task)
        prompts[index] = prompt
        difficulty = row.get("difficulty") or UNRATED
        facts.append(
            TaskFacts(
                row=index,
                task_id=task.id,
                task_digest=canonical_sha256(task_dict),
                contract=deduplication_key(task),
                family=row["family"],
                source=short_source(row.get("source") or task.source.dataset),
                subsource=subsource(task),
                aai_category=row.get("aai_category") or UNTAGGED,
                topic=row.get("topic") or UNTAGGED,
                difficulty=difficulty,
                difficulty_origin=DifficultyOrigin.NONE if difficulty in MISSING_VALUES else DifficultyOrigin.SELECTION,
                pass_rate=None,
                agentic=bool(row.get("agentic")) or "agentic" in task.tags,
                answer_type=str(task.answer_type),
                grader_kind=str(grader_kind(task)),
                tags=",".join(sorted(task.tags)),
                prompt_chars=len(prompt),
                prompt_digest=_digest(normalized_prompt(prompt)),
                template_digest=_digest(prompt_template(prompt)),
                prefix_digest=_digest(normalized_prompt(prompt)[:PREFIX_CHARACTERS]),
                unknown_fields=",".join(unknown),
            )
        )
    return SelectionRead(
        pd.DataFrame([asdict(fact) for fact in facts], columns=[field.name for field in fields(TaskFacts)]),
        prompts,
        stratum_labels(label_counts),
    )


def stratum_labels(counts: Mapping[tuple[str, str], int]) -> pd.DataFrame:
    """Keep label keys that look like strata rather than per-task identifiers."""
    frame = pd.DataFrame([(*key, count) for key, count in counts.items()], columns=["key", "value", "tasks"])
    distinct = frame.groupby("key")["value"].transform("nunique")
    return frame[distinct <= MAX_LABEL_VALUES].sort_values(["key", "tasks"], ascending=[True, False], ignore_index=True)


def join_pass_rates(prompts: Mapping[int, str], labels: pd.DataFrame) -> LabelJoin:
    """Join labelled pass rates to tasks whose normalized prompt appears inside the labelled prompt.

    ``labels`` has ``prompt`` (a JSON chat message list), ``n_passed`` and ``n_attempts``. A label row
    that contains several distinct task prompts is ambiguous and skipped. A task matched by several label
    rows pools their attempts.
    """
    normalized = {row: normalized_prompt(text) for row, text in prompts.items()}
    exact: dict[str, list[int]] = defaultdict(list)
    windows: dict[str, list[int]] = defaultdict(list)
    for row, text in normalized.items():
        if not text:
            continue
        exact[text].append(row)
        if len(text) >= MIN_CONTAINED_PROMPT:
            windows[text[:MIN_CONTAINED_PROMPT]].append(row)
    passed: dict[int, int] = defaultdict(int)
    attempts: dict[int, int] = defaultdict(int)
    unmatched = ambiguous = 0
    for record in labels.itertuples(index=False):
        text = normalized_prompt("\n".join(m["content"] for m in json.loads(record.prompt) if m["role"] == "user"))
        matches = set(exact.get(text, ()))
        for start in range(len(text) - MIN_CONTAINED_PROMPT + 1):
            matches.update(
                row for row in windows.get(text[start : start + MIN_CONTAINED_PROMPT], ()) if normalized[row] in text
            )
        if not matches:
            unmatched += 1
            continue
        # Raw prompts, because normalizing drops symbols: "x < 3" and "x > 3" normalize alike.
        if len({prompts[row] for row in matches}) > 1:
            ambiguous += 1
            continue
        for row in matches:
            passed[row] += int(record.n_passed)
            attempts[row] += int(record.n_attempts)
    rates = {row: PassRate(passed[row], attempts[row]) for row in attempts if attempts[row] > 0}
    return LabelJoin(rates, unmatched, ambiguous)


def apply_pass_rates(facts: pd.DataFrame, join: LabelJoin) -> pd.DataFrame:
    """Fill difficulty from joined pass rates where the selection left it unrated."""
    facts = facts.copy()
    unrated = facts["difficulty_origin"] == DifficultyOrigin.NONE
    rows = [row for row in join.rates if unrated.iloc[row]]
    facts.loc[rows, "pass_rate"] = [join.rates[row].rate for row in rows]
    facts.loc[rows, "difficulty"] = [difficulty_bucket(join.rates[row].rate) for row in rows]
    facts.loc[rows, "difficulty_origin"] = DifficultyOrigin.LABELS
    return facts


def bucket_counts(facts: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    table = facts.groupby(list(keys), dropna=False).size().rename("tasks").reset_index()
    table["share"] = table["tasks"] / len(facts)
    return table.sort_values("tasks", ascending=False, ignore_index=True)


def cross_tab(facts: pd.DataFrame, rows: str, columns: str) -> pd.DataFrame:
    table = pd.crosstab(facts[rows], facts[columns], margins=True, margins_name="total")
    return table.reset_index().rename_axis(columns=None)


def missing_labels(facts: pd.DataFrame) -> pd.DataFrame:
    records = []
    for column in ("difficulty", "topic", "aai_category", "subsource"):
        missing = facts[column].isin(MISSING_VALUES | {NO_SUBSOURCE})
        for family, count in missing.groupby(facts["family"]).sum().items():
            records.append((column, family, int(count), count / (facts["family"] == family).sum()))
    return pd.DataFrame(records, columns=["label", "family", "missing", "missing_share"])


def duplicates(facts: pd.DataFrame) -> pd.DataFrame:
    """Duplicate and template-repetition rates per family and source.

    A duplicate row repeats an earlier row's key within the whole selection. ``near_duplicate_prompt`` compares
    prompts reduced to letters and digits, so it catches copies that differ only in spacing or LaTeX markup, and
    also merges prompts that differ only in symbols, such as ``2 + 3`` and ``2 - 3``. ``top_template_share`` is the
    share of a source's tasks in its most common number-masked prompt template: a high value marks a
    source generated from few templates. ``top_prefix_share`` is the share whose first normalized prompt
    characters match the most common opening, which catches a shared instruction scaffold around varied content.
    """
    records = []
    has_prompt = facts["prompt_chars"] > 0
    repeated = {
        "duplicate_digest": facts.duplicated("task_digest"),
        "duplicate_contract": facts.duplicated("contract"),
        "near_duplicate_prompt": facts.duplicated("prompt_digest") & has_prompt,
        "duplicate_template": facts.duplicated("template_digest") & has_prompt,
    }
    for (family, source), group in facts.groupby(["family", "source"]):
        templates = group["template_digest"].value_counts()
        prefixes = group["prefix_digest"].value_counts()
        records.append(
            {
                "family": family,
                "source": source,
                "tasks": len(group),
                **{key: int(mask.loc[group.index].sum()) for key, mask in repeated.items()},
                "empty_prompt": int((group["prompt_chars"] == 0).sum()),
                "distinct_templates": len(templates),
                "top_template_share": templates.iloc[0] / len(group),
                "top_prefix_share": prefixes.iloc[0] / len(group),
                "median_prompt_chars": float(group["prompt_chars"].median()),
            }
        )
    return pd.DataFrame(records).sort_values("tasks", ascending=False, ignore_index=True)


def drop_overlap(facts: pd.DataFrame, drops: pd.DataFrame) -> pd.DataFrame:
    """Selected tasks that a drop list names, by family and reason."""
    hits = facts.merge(drops[["task_digest", "reason"]].drop_duplicates(), on="task_digest", how="inner")
    return hits.groupby(["family", "reason"]).size().rename("tasks").reset_index()


def summary_checks(facts: pd.DataFrame, summary: Mapping) -> list[SummaryMismatch]:
    """Compare the facts with the selection's own summary and return every count that differs."""
    expected: dict[str, object] = {"training_rows": summary.get("training_rows")}
    actual: dict[str, object] = {"training_rows": len(facts)}
    families = facts["family"].value_counts().to_dict()
    for family, count in (summary.get("training_family_counts") or {}).items():
        expected[f"family:{family}"] = count
        actual[f"family:{family}"] = families.get(family, 0)
    sources = facts["source"].value_counts().to_dict()
    for source, counts in (summary.get("source_counts") or {}).items():
        expected[f"source:{short_source(source)}"] = counts["selected"]
        actual[f"source:{short_source(source)}"] = sources.get(short_source(source), 0)
    graders = facts["grader_kind"].value_counts().to_dict()
    for kind, count in summary.get("grader_kind_counts", {}).get("train", {}).items():
        expected[f"grader:{kind}"] = count
        actual[f"grader:{kind}"] = graders.get(kind, 0)
    return [SummaryMismatch(key, expected[key], actual[key]) for key in expected if expected[key] != actual[key]]


def report_tables(facts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables = {f"by_{key}": bucket_counts(facts, (key,)) for key in STRATA}
    tables |= {f"{rows}_x_{columns}": cross_tab(facts, rows, columns) for rows, columns in CROSS_TABS}
    tables["missing_labels"] = missing_labels(facts)
    tables["duplicates"] = duplicates(facts)
    return tables


def build_report(
    selection: str,
    *,
    difficulty_labels: str | None = None,
    drops: str | None = None,
    summary: str | None = None,
) -> SelectionReport:
    train = selection_train_path(selection)
    read = read_selection(train)
    facts = read.facts
    join = None
    if difficulty_labels is not None:
        join = join_pass_rates(read.prompts, read_parquet(difficulty_labels))
        facts = apply_pass_rates(facts, join)
    tables = report_tables(facts)
    tables["labels"] = read.labels
    tables["unknown_fields"] = bucket_counts(facts[facts["unknown_fields"] != ""], ("family", "unknown_fields"))
    if drops is not None:
        tables["drops"] = drop_overlap(facts, read_parquet(drops, columns=["task_digest", "reason"]))
    summary_path = StoragePath(summary) if summary is not None else train.parent / SUMMARY_FILENAME
    # Without --summary, a selection that has no summary.json beside it is checked against nothing.
    has_summary = summary is not None or summary_path.exists()
    checks = summary_checks(facts, json.loads(summary_path.read_text())) if has_summary else []
    return SelectionReport(facts, tables, checks, join)


def load_facts(location: str) -> pd.DataFrame:
    """Task facts from an earlier report directory, or read from a selection directory or ``train.parquet``.

    A report directory keeps the difficulty it joined, so comparing two reports built with the same labels
    compares difficulty too.
    """
    facts = StoragePath(location) / TASK_FACTS_FILENAME
    if facts.exists():
        return read_parquet(str(facts))
    return read_selection(selection_train_path(location)).facts


def compare_facts(old: pd.DataFrame, new: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-bucket count and share changes, and per-family task membership changes by digest.

    A task that moves family counts as removed from its old family and added to its new one.
    """
    tables = {}
    for key in STRATA:
        before = bucket_counts(old, (key,)).set_index(key)
        after = bucket_counts(new, (key,)).set_index(key)
        table = before.join(after, how="outer", lsuffix="_old", rsuffix="_new").fillna(0)
        table["tasks_delta"] = table["tasks_new"] - table["tasks_old"]
        table["share_delta_pp"] = 100 * (table["share_new"] - table["share_old"])
        tables[f"by_{key}"] = table.reset_index().sort_values("tasks_new", ascending=False, ignore_index=True)
    records = []
    for family in sorted(set(old["family"]) | set(new["family"])):
        before = set(old.loc[old["family"] == family, "task_digest"])
        after = set(new.loc[new["family"] == family, "task_digest"])
        records.append(
            {
                "family": family,
                "kept": len(before & after),
                "removed": len(before - after),
                "added": len(after - before),
            }
        )
    tables["membership"] = pd.DataFrame(records)
    return tables


def markdown_table(table: pd.DataFrame) -> str:
    def cell(value) -> str:
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, float):
            return f"{value:.4g}" if abs(value) < 1 else f"{value:,.1f}"
        return f"{value:,}" if isinstance(value, int) else str(value)

    columns = [str(column) for column in table.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def markdown_sections(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    lines = []
    for name, table in tables.items():
        lines += ["", f"## {name.replace('_', ' ')}", "", markdown_table(table)]
    return lines


def write_tables(directory: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    (directory / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / "tables" / f"{name}.csv", index=False)
    payload = {name: json.loads(table.to_json(orient="records")) for name, table in tables.items()}
    (directory / TABLES_FILENAME).write_text(json.dumps(payload, indent=1) + "\n")


def report_markdown(selection: str, report: SelectionReport) -> str:
    facts = report.facts
    lines = [f"# Task mix report: `{selection}`", "", f"{len(facts):,} tasks in {facts['family'].nunique()} families."]
    if report.checks:
        lines += [
            "",
            "**Mismatches against the selection summary:**",
            *[f"- {check.key}: summary {check.summary}, read {check.read}" for check in report.checks],
        ]
    if report.label_join is not None:
        join = report.label_join
        lines += [
            "",
            f"Difficulty labels matched {len(join.rates):,} tasks; {join.unmatched:,} label rows matched no task "
            f"and {join.ambiguous:,} matched several distinct prompts and were skipped.",
        ]
    lines += markdown_sections(report.tables)
    return "\n".join(lines) + "\n"


def write_report(selection: str, report: SelectionReport, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(report.facts, preserve_index=False), directory / TASK_FACTS_FILENAME)
    write_tables(directory, report.tables)
    (directory / CHECKS_FILENAME).write_text(json.dumps([asdict(check) for check in report.checks], indent=1) + "\n")
    if report.label_join is not None:
        join = report.label_join
        counts = {
            "matched_tasks": len(join.rates),
            "unmatched_labels": join.unmatched,
            "ambiguous_labels": join.ambiguous,
        }
        (directory / LABEL_JOIN_FILENAME).write_text(json.dumps(counts, indent=1) + "\n")
    (directory / REPORT_FILENAME).write_text(report_markdown(selection, report))


def write_comparison(old: str, new: str, tables: Mapping[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_tables(directory, tables)
    lines = ["# Task mix comparison", "", f"- old: `{old}`", f"- new: `{new}`"]
    lines += markdown_sections(tables)
    (directory / REPORT_FILENAME).write_text("\n".join(lines) + "\n")
