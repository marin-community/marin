# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Scan Ricardo Stage 3's held split rows in-region and measure corpus-task matches.

The upstream dataset keeps ``task_id`` per task but the filtered pool only retains
``ricardo_stage_3:<orig_idx>``. This job re-runs the pool builder's upstream scan (same file order and
non-empty user-text filter), verifies every kept row's text against the pool, extracts identifiers from
the trace metadata/text, and compares each kept task against the Atlas/Harbor corpus for its split.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --no-wait \
      --cpu 8 --memory 32GB --disk 40GB --secret-ref secret/tasks/users/me/hf --egress-policy egress_policy_cluster -- \
      uv run --no-sync python -m experiments.seed_rollouts.ricardo_bindings.scan_upstream
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import get_secret

from experiments.seed_rollouts.ricardo_bindings.config import (
    KEPT_ROWS,
    MATCH_FIELDS,
    POOL,
    PREFIX,
    RICARDO_SOURCE,
    SCAN_REPORT,
    SCAN_TASKS,
    SPLIT_CORPORA,
    TARGET_SPLITS,
)
from experiments.seed_rollouts.ricardo_bindings.corpora import CorpusTask, load_corpora
from experiments.seed_rollouts.ricardo_bindings.match import (
    CorpusIndex,
    TaskMatch,
    UpstreamTask,
    build_indexes,
    match_upstream_task,
    normalized_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-scan")

RICARDO = RICARDO_SOURCE
RICARDO_REPO = "ricdomolm/deepseek-synthetic"
RICARDO_REVISION = "68135eb233746d430197a9cc2da295a4e4409857"
PROMPT_COLUMNS = ("prompt", "instruction", "question", "messages", "input", "text")
ROW_COLUMNS = ("benchmark", "id", "task_id", "trace_id", "record_type")


@dataclass(frozen=True)
class KeptRow:
    POOL_TASK_KEY: str
    POOL_TASK_ID: str
    SPLIT: str
    ORIG_IDX: int
    UPSTREAM_TASK_ID: str
    RECORD_TYPE: str
    TRACE_ID: str
    TASK_TEXT_SHA256: str


@dataclass
class ScanState:
    pool: dict[int, dict[str, Any]]
    tasks: dict[tuple[str, str], UpstreamTask] = field(default_factory=dict)
    kept_rows: list[KeptRow] = field(default_factory=list)
    split_rows: collections.Counter[str] = field(default_factory=collections.Counter)
    split_unique_ids: dict[str, set[str]] = field(default_factory=lambda: collections.defaultdict(set))
    verified: int = 0


@dataclass(frozen=True)
class UpstreamReport:
    scanned_rows: int
    verified_kept_rows: int
    upstream_rows_by_split: dict[str, int]
    upstream_unique_tasks_by_split: dict[str, int]


@dataclass
class ScanResult:
    tasks: dict[tuple[str, str], UpstreamTask]
    kept_rows: list[KeptRow]
    report: UpstreamReport


@dataclass
class CorpusStats:
    alias_hit_tasks: int = 0
    repo_hit_tasks: int = 0
    prompt_hit_tasks: int = 0
    fuzzy_tasks: int = 0


@dataclass
class MatchReport:
    task_rows: list[dict[str, Any]]
    splits: dict[str, Any]
    corpora_sizes: dict[str, int]


def pool_kept_rows(fs: AbstractFileSystem) -> tuple[dict[int, dict[str, Any]], dict[str, int]]:
    """Ricardo pool rows indexed by upstream scan ``orig_idx``, with split counts."""
    kept: dict[int, dict[str, Any]] = {}
    split_counts: collections.Counter[str] = collections.Counter()
    with fs.open(POOL, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        columns = ["POOL_TASK_KEY", "SOURCE", "TASK_ID", "BENCHMARK", "TASK"]
        for batch in parquet.iter_batches(batch_size=32768, columns=columns):
            for row in batch.to_pylist():
                if row["SOURCE"] != RICARDO:
                    continue
                idx = int(row["TASK_ID"].split(":", 1)[1])
                kept[idx] = row
                split_counts[str(row["BENCHMARK"])] += 1
    log.info("Ricardo pool rows: %d; splits: %s", len(kept), dict(sorted(split_counts.items())))
    return kept, dict(split_counts)


def _user_text(value: Any) -> str:
    if isinstance(value, list):
        text = "\n\n".join(
            str(message.get("content", ""))
            for message in value
            if isinstance(message, dict) and message.get("role") == "user"
        ).strip()
        if not text:
            text = "\n\n".join(str(message.get("content", "")) for message in value if isinstance(message, dict)).strip()
        return text
    return str(value or "").strip()


def _full_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return str(messages or "")
    parts = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if content:
            parts.append(str(content))
        calls = message.get("tool_calls")
        if calls:
            parts.append(json.dumps(calls, sort_keys=True))
    return "\n".join(parts)


def _split_offsets(fs: AbstractFileSystem) -> dict[str, tuple[int, int]]:
    """Each split's start offset and upstream row count in the pool builder's sorted scan."""
    with fs.open(f"{PREFIX}/mode_audit/measure.json", "rb") as stream:
        measure = json.loads(stream.read().decode("utf-8"))
    splits = measure["ricardo"]["splits"]
    offsets: dict[str, tuple[int, int]] = {}
    offset = 0
    for split in sorted(splits):
        count = int(splits[split]["upstream_rows"])
        offsets[split] = (offset, count)
        offset += count
    return offsets


def _files_by_split() -> dict[str, list[str]]:
    api = HfApi()
    all_files = sorted(
        name
        for name in api.list_repo_files(RICARDO_REPO, repo_type="dataset", revision=RICARDO_REVISION)
        if name.endswith(".parquet")
    )
    by_split: dict[str, list[str]] = collections.defaultdict(list)
    for name in all_files:
        parts = name.split("/")
        if len(parts) >= 2 and parts[0] == "data":
            by_split[parts[1]].append(name)
    return by_split


def _record_row(
    state: ScanState,
    split: str,
    global_index: int,
    row: dict[str, Any],
    text: str,
) -> None:
    benchmark = str(row.get("benchmark") or split)
    state.split_rows[split] += 1
    upstream_task_id = str(row.get("task_id") or row.get("id") or "").strip()
    state.split_unique_ids[split].add(upstream_task_id)
    pool_row = state.pool.get(global_index)
    if pool_row is None:
        return
    if benchmark != str(pool_row["BENCHMARK"]):
        raise ValueError(f"upstream benchmark {benchmark} != pool split {pool_row['BENCHMARK']} at row {global_index}")
    if text != str(pool_row["TASK"]):
        raise ValueError(f"upstream row {global_index} ({pool_row['POOL_TASK_KEY']}) does not match the pool text")
    state.verified += 1
    key = (split, upstream_task_id)
    task = state.tasks.get(key)
    if task is None:
        task = UpstreamTask(split=split, upstream_task_id=upstream_task_id)
        state.tasks[key] = task
    messages = row.get("messages")
    task.observe(
        row_id=str(row.get("id") or ""),
        trace_id=str(row.get("trace_id") or ""),
        record_type=str(row.get("record_type") or ""),
        user_text=text,
        full_text=_full_text(messages) if isinstance(messages, list) else str(messages or ""),
    )
    state.kept_rows.append(
        KeptRow(
            POOL_TASK_KEY=pool_row["POOL_TASK_KEY"],
            POOL_TASK_ID=pool_row["TASK_ID"],
            SPLIT=split,
            ORIG_IDX=global_index,
            UPSTREAM_TASK_ID=upstream_task_id,
            RECORD_TYPE=str(row.get("record_type") or ""),
            TRACE_ID=str(row.get("trace_id") or ""),
            TASK_TEXT_SHA256=hashlib.sha256(text.encode()).hexdigest(),
        )
    )


def _scan_file(
    name: str,
    split: str,
    base_offset: int,
    local_seen: int,
    state: ScanState,
    token: str | None,
) -> int:
    local = hf_hub_download(RICARDO_REPO, name, repo_type="dataset", revision=RICARDO_REVISION, token=token)
    try:
        parquet = pq.ParquetFile(local)
        schema_names = parquet.schema_arrow.names
        prompt_column = next((column for column in PROMPT_COLUMNS if column in schema_names), None)
        if prompt_column is None:
            raise ValueError(f"{name} has no prompt column: {schema_names}")
        optional = [column for column in ROW_COLUMNS if column in schema_names]
        columns = list(dict.fromkeys([prompt_column, *optional]))
        for batch in parquet.iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                text = _user_text(row.get(prompt_column))
                if len(text) < 10:
                    continue
                local_seen += 1
                _record_row(state, split, base_offset + local_seen - 1, row, text)
        return local_seen
    finally:
        Path(local).unlink(missing_ok=True)


def _scan_split(
    split: str,
    files: list[str],
    base_offset: int,
    expected_rows: int,
    state: ScanState,
    token: str | None,
) -> None:
    local_seen = 0
    for file_index, name in enumerate(files):
        local_seen = _scan_file(name, split, base_offset, local_seen, state, token)
        log.info(
            "scanned %s %d/%d %s: local_seen=%d kept=%d",
            split,
            file_index + 1,
            len(files),
            name,
            local_seen,
            state.verified,
        )
    if local_seen != expected_rows:
        raise ValueError(f"{split}: scanned {local_seen} rows, expected {expected_rows}")


def scan_upstream(pool: dict[int, dict[str, Any]], fs: AbstractFileSystem, split_counts: dict[str, int]) -> ScanResult:
    token = get_secret("HF_TOKEN")
    offsets = _split_offsets(fs)
    files_by_split = _files_by_split()
    state = ScanState(pool=pool)
    for split in sorted(TARGET_SPLITS):
        base_offset, expected_rows = offsets[split]
        _scan_split(split, files_by_split.get(split, []), base_offset, expected_rows, state, token)
    expected_target = sum(int(split_counts.get(split, 0)) for split in TARGET_SPLITS)
    if state.verified != expected_target:
        raise ValueError(f"verified {state.verified} kept rows but the 7 target splits hold {expected_target}")
    if len(state.kept_rows) != expected_target:
        raise ValueError(f"recorded {len(state.kept_rows)} kept rows but the 7 target splits hold {expected_target}")
    report = UpstreamReport(
        scanned_rows=sum(state.split_rows.values()),
        verified_kept_rows=state.verified,
        upstream_rows_by_split=dict(sorted(state.split_rows.items())),
        upstream_unique_tasks_by_split={key: len(value) for key, value in sorted(state.split_unique_ids.items())},
    )
    return ScanResult(tasks=state.tasks, kept_rows=state.kept_rows, report=report)


def _accumulate_corpus_stats(match: TaskMatch, name: str, stats: CorpusStats) -> None:
    entry = match.corpora[name]
    stats.alias_hit_tasks += int(bool(entry.alias_hits))
    stats.repo_hit_tasks += int(bool(entry.repo_hits))
    stats.prompt_hit_tasks += int(entry.prompt_kind != "none")
    stats.fuzzy_tasks += int(entry.prompt_kind == "fuzzy")


def _matched_corpus_task(result: TaskMatch, corpus_tasks: dict[str, dict[str, CorpusTask]]) -> CorpusTask | None:
    if not result.bound_tasks or result.bound_corpus is None:
        return None
    return corpus_tasks.get(result.bound_corpus, {}).get(result.bound_tasks[0])


@dataclass
class SplitAccumulator:
    corpus_names: tuple[str, ...]
    corpus_stats: dict[str, CorpusStats] = field(default_factory=dict)
    matched_tasks: int = 0
    matched_rows: int = 0
    repo_hit_rows: int = 0
    max_prompt_score: float = 0.0
    examples: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.corpus_stats = {name: CorpusStats() for name in self.corpus_names}

    def observe(self, task: UpstreamTask, result: TaskMatch) -> None:
        self.matched_tasks += int(result.bound)
        if result.bound:
            self.matched_rows += task.row_count
        for name in self.corpus_names:
            _accumulate_corpus_stats(result, name, self.corpus_stats[name])
            self.max_prompt_score = max(self.max_prompt_score, result.corpora[name].prompt_score)
            if result.corpora[name].repo_hits:
                self.repo_hit_rows += task.row_count
        if result.bound and len(self.examples) < 20:
            self.examples.append(
                {
                    "upstream_task_id": task.upstream_task_id,
                    "bound_tasks": list(result.bound_tasks[:3]),
                    "match_kind": result.match_kind,
                }
            )


def _task_row(task: UpstreamTask, result: TaskMatch, split: str, corpus_task: CorpusTask | None) -> dict[str, Any]:
    prompt = task.best_prompt()
    return {
        "SPLIT": split,
        "UPSTREAM_TASK_ID": task.upstream_task_id,
        "KEPT_ROW_COUNT": task.row_count,
        "BOUND": result.bound,
        "BOUND_CORPUS": result.bound_corpus,
        "TASK_SPEC_ID": result.bound_tasks[0] if result.bound_tasks else None,
        "TASK_SPEC_IMAGE": corpus_task.image if corpus_task else None,
        "TASK_SPEC_IMAGE_DIGEST": corpus_task.image_digest if corpus_task else None,
        "TASK_SPEC_GRADER": corpus_task.grader if corpus_task else None,
        "MATCH_KIND": result.match_kind,
        "MATCH_SCORE": result.match_score,
        "MATCH_DETAIL_JSON": json.dumps(dataclasses.asdict(result), sort_keys=True),
        "REPOS_JSON": json.dumps(sorted(task.repos), sort_keys=True),
        "COMMITS_JSON": json.dumps(sorted(task.commits), sort_keys=True),
        "IDENTIFIERS_JSON": json.dumps(sorted(task.identifiers), sort_keys=True),
        "RECORD_TYPES_JSON": json.dumps(dict(sorted(task.record_types.items())), sort_keys=True),
        "PROMPT_CHARS": len(prompt),
        "PROMPT_SAMPLE": normalized_text(prompt)[:500],
        "PROMPT_SHA256": hashlib.sha256(normalized_text(prompt).encode()).hexdigest(),
    }


def _match_split_tasks(
    split: str,
    split_tasks: list[UpstreamTask],
    indexes: dict[str, CorpusIndex],
    corpus_names: tuple[str, ...],
    corpus_tasks: dict[str, dict[str, CorpusTask]],
) -> tuple[list[dict[str, Any]], SplitAccumulator]:
    accumulator = SplitAccumulator(corpus_names)
    rows: list[dict[str, Any]] = []
    for task in sorted(split_tasks, key=lambda item: item.upstream_task_id):
        result = match_upstream_task(task, indexes, list(corpus_names))
        accumulator.observe(task, result)
        rows.append(_task_row(task, result, split, _matched_corpus_task(result, corpus_tasks)))
    return rows, accumulator


def _split_summary(
    split: str,
    split_tasks: list[UpstreamTask],
    accumulator: SplitAccumulator,
    split_counts: dict[str, int],
    report: UpstreamReport,
) -> dict[str, Any]:
    kept_total = split_counts.get(split, 0)
    return {
        "kept_rows": kept_total,
        "upstream_rows": report.upstream_rows_by_split.get(split, 0),
        "upstream_unique_tasks": report.upstream_unique_tasks_by_split.get(split, 0),
        "kept_unique_tasks": len(split_tasks),
        "matched_kept_tasks": accumulator.matched_tasks,
        "matched_kept_rows": accumulator.matched_rows,
        "match_rate_rows": accumulator.matched_rows / kept_total if kept_total else None,
        "match_rate_tasks": accumulator.matched_tasks / len(split_tasks) if split_tasks else None,
        "repo_hit_rows": accumulator.repo_hit_rows,
        "max_prompt_similarity": round(accumulator.max_prompt_score, 4),
        "corpora": {name: dataclasses.asdict(stats) for name, stats in accumulator.corpus_stats.items()},
        "examples": accumulator.examples,
    }


def _match_kept_tasks(
    tasks: dict[tuple[str, str], UpstreamTask],
    corpora: dict[str, list[CorpusTask]],
    split_counts: dict[str, int],
    report: UpstreamReport,
) -> MatchReport:
    indexes = build_indexes(corpora)
    corpus_tasks = {name: {task.task_spec_id: task for task in corpus_tasks_} for name, corpus_tasks_ in corpora.items()}
    task_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for split in sorted(TARGET_SPLITS):
        split_tasks = [task for (task_split, _), task in tasks.items() if task_split == split]
        rows, accumulator = _match_split_tasks(split, split_tasks, indexes, SPLIT_CORPORA[split], corpus_tasks)
        task_rows.extend(rows)
        summary[split] = _split_summary(split, split_tasks, accumulator, split_counts, report)
    return MatchReport(
        task_rows=task_rows,
        splits=summary,
        corpora_sizes={name: len(tasks_) for name, tasks_ in sorted(corpora.items())},
    )


def _write_outputs(
    args: argparse.Namespace, scan_result: ScanResult, match_report: MatchReport, fs: AbstractFileSystem
) -> None:
    match_types = {
        "BOUND": pa.bool_(),
        "BOUND_CORPUS": pa.string(),
        "TASK_SPEC_ID": pa.string(),
        "TASK_SPEC_IMAGE": pa.string(),
        "TASK_SPEC_IMAGE_DIGEST": pa.string(),
        "TASK_SPEC_GRADER": pa.string(),
        "MATCH_KIND": pa.string(),
        "MATCH_SCORE": pa.float64(),
    }
    schema_fields = [
        ("SPLIT", pa.string()),
        ("UPSTREAM_TASK_ID", pa.string()),
        ("KEPT_ROW_COUNT", pa.int64()),
        *((name, match_types[name]) for name in MATCH_FIELDS),
        ("MATCH_DETAIL_JSON", pa.string()),
        ("REPOS_JSON", pa.string()),
        ("COMMITS_JSON", pa.string()),
        ("IDENTIFIERS_JSON", pa.string()),
        ("RECORD_TYPES_JSON", pa.string()),
        ("PROMPT_CHARS", pa.int64()),
        ("PROMPT_SAMPLE", pa.string()),
        ("PROMPT_SHA256", pa.string()),
    ]
    task_table = pa.Table.from_pylist(match_report.task_rows, schema=pa.schema(schema_fields))
    kept_table = pa.Table.from_pylist([dataclasses.asdict(row) for row in scan_result.kept_rows])
    report = {
        "pool": POOL,
        "upstream": {
            "repo": RICARDO_REPO,
            "revision": RICARDO_REVISION,
            **dataclasses.asdict(scan_result.report),
        },
        "corpora_sizes": match_report.corpora_sizes,
        "splits": match_report.splits,
    }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    with fs.open(args.tasks, "wb") as stream:
        pq.write_table(task_table, stream)
    with fs.open(args.kept, "wb") as stream:
        pq.write_table(kept_table, stream)
    log.info("wrote %s, %s, %s", args.report, args.tasks, args.kept)
    for split, entry in match_report.splits.items():
        log.info(
            "%s: kept %d rows / %d tasks, bound %d rows / %d tasks (row rate %s), max prompt sim %.3f",
            split,
            entry["kept_rows"],
            entry["kept_unique_tasks"],
            entry["matched_kept_rows"],
            entry["matched_kept_tasks"],
            entry["match_rate_rows"],
            entry["max_prompt_similarity"],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default=SCAN_REPORT)
    parser.add_argument("--tasks", default=SCAN_TASKS)
    parser.add_argument("--kept", default=KEPT_ROWS)
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    pool, split_counts = pool_kept_rows(fs)
    scan_result = scan_upstream(pool, fs, split_counts)
    corpora = load_corpora()
    match_report = _match_kept_tasks(scan_result.tasks, corpora, split_counts, scan_result.report)
    _write_outputs(args, scan_result, match_report, fs)


if __name__ == "__main__":
    main()
