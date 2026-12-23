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
import hashlib
import json
import logging
import os
import re
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import get_secret

from experiments.seed_rollouts.ricardo_bindings.corpora import load_corpora
from experiments.seed_rollouts.ricardo_bindings.match import (
    UpstreamTask,
    build_indexes,
    extract_identifiers,
    match_upstream_task,
    normalized_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-scan")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
POOL = f"{PREFIX}/seed_tasks.filtered.mode.parquet"
OUT_DIR = f"{PREFIX}/ricardo_bindings"
REPORT = f"{OUT_DIR}/scan_report.json"
TASKS_PARQUET = f"{OUT_DIR}/scan_tasks.parquet"
KEPT_PARQUET = f"{OUT_DIR}/kept_rows.parquet"

RICARDO = "Ricardo Stage 3"
RICARDO_REPO = "ricdomolm/deepseek-synthetic"
RICARDO_REVISION = "68135eb233746d430197a9cc2da295a4e4409857"
PROMPT_COLUMNS = ("prompt", "instruction", "question", "messages", "input", "text")
TARGET_SPLITS = frozenset(
    {
        "terminal_bench",
        "deepswe",
        "swebench_pro",
        "swebench_science",
        "tb_science_lite",
        "paperbench",
        "gdpval",
    }
)
SPLIT_CORPORA = {
    "terminal_bench": ("Harbor:terminal-bench-2.0", "Harbor:terminal-bench-2.1"),
    "deepswe": ("Harbor:deep-swe-litecontainer",),
    "swebench_pro": ("Harbor:swebench-pro",),
    "swebench_science": ("Harbor:swebench-science-pi-xhigh",),
    "tb_science_lite": ("Harbor:terminal-bench-science",),
    "paperbench": (),
    "gdpval": (),
}


def pool_kept_rows(fs: Any) -> tuple[dict[int, dict[str, Any]], dict[str, int]]:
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
            text = "\n\n".join(
                str(message.get("content", "")) for message in value if isinstance(message, dict)
            ).strip()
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


def _split_offsets(fs: Any) -> dict[str, tuple[int, int]]:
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


def scan_upstream(
    pool: dict[int, dict[str, Any]], fs: Any, split_counts: dict[str, int]
) -> tuple[dict[tuple[str, str], UpstreamTask], list[dict[str, Any]], dict[str, Any]]:
    token = get_secret("HF_TOKEN")
    api = HfApi()
    offsets = _split_offsets(fs)
    all_files = sorted(
        name
        for name in api.list_repo_files(RICARDO_REPO, repo_type="dataset", revision=RICARDO_REVISION)
        if name.endswith(".parquet")
    )
    files_by_split: dict[str, list[str]] = collections.defaultdict(list)
    for name in all_files:
        parts = name.split("/")
        if len(parts) >= 2 and parts[0] == "data":
            files_by_split[parts[1]].append(name)

    tasks: dict[tuple[str, str], UpstreamTask] = {}
    kept_rows: list[dict[str, Any]] = []
    split_rows: collections.Counter[str] = collections.Counter()
    split_unique_ids: dict[str, set[str]] = collections.defaultdict(set)
    verified = 0
    scanned_target_rows = 0
    for split in sorted(TARGET_SPLITS):
        base_offset, expected_rows = offsets[split]
        files = files_by_split.get(split, [])
        local_seen = 0
        for file_index, name in enumerate(files):
            local = hf_hub_download(RICARDO_REPO, name, repo_type="dataset", revision=RICARDO_REVISION, token=token)
            parquet = pq.ParquetFile(local)
            schema_names = parquet.schema_arrow.names
            prompt_column = next((column for column in PROMPT_COLUMNS if column in schema_names), None)
            if prompt_column is None:
                raise ValueError(f"{name} has no prompt column: {schema_names}")
            optional = [
                column
                for column in ("benchmark", "id", "task_id", "trace_id", "record_type")
                if column in schema_names
            ]
            columns = list(dict.fromkeys([prompt_column, *optional]))
            for batch in parquet.iter_batches(batch_size=4096, columns=columns):
                for row in batch.to_pylist():
                    text = _user_text(row.get(prompt_column))
                    if len(text) < 10:
                        continue
                    local_seen += 1
                    global_index = base_offset + local_seen - 1
                    benchmark = str(row.get("benchmark") or split)
                    split_rows[split] += 1
                    upstream_task_id = str(row.get("task_id") or row.get("id") or "").strip()
                    split_unique_ids[split].add(upstream_task_id)
                    pool_row = pool.get(global_index)
                    if pool_row is None:
                        continue
                    if benchmark != str(pool_row["BENCHMARK"]):
                        raise ValueError(
                            f"upstream benchmark {benchmark} != pool split {pool_row['BENCHMARK']} at row {global_index}"
                        )
                    if text != str(pool_row["TASK"]):
                        raise ValueError(
                            f"upstream row {global_index} ({pool_row['POOL_TASK_KEY']}) does not match the pool text"
                        )
                    verified += 1
                    key = (split, upstream_task_id)
                    task = tasks.get(key)
                    if task is None:
                        task = UpstreamTask(split=split, upstream_task_id=upstream_task_id)
                        tasks[key] = task
                    messages = row.get("messages")
                    task.observe(
                        row_id=str(row.get("id") or ""),
                        trace_id=str(row.get("trace_id") or ""),
                        record_type=str(row.get("record_type") or ""),
                        user_text=text,
                        full_text=_full_text(messages) if isinstance(messages, list) else str(messages or ""),
                        kept=True,
                    )
                    kept_rows.append(
                        {
                            "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
                            "POOL_TASK_ID": pool_row["TASK_ID"],
                            "SPLIT": split,
                            "ORIG_IDX": global_index,
                            "UPSTREAM_TASK_ID": upstream_task_id,
                            "RECORD_TYPE": str(row.get("record_type") or ""),
                            "TRACE_ID": str(row.get("trace_id") or ""),
                            "TASK_TEXT_SHA256": hashlib.sha256(text.encode()).hexdigest(),
                        }
                    )
            log.info(
                "scanned %s %d/%d %s: local_seen=%d kept=%d",
                split,
                file_index + 1,
                len(files),
                name,
                local_seen,
                verified,
            )
            try:
                os.unlink(local)
            except OSError:
                pass
        if local_seen != expected_rows:
            raise ValueError(f"{split}: scanned {local_seen} rows, expected {expected_rows}")
        scanned_target_rows += local_seen
    expected_target = sum(int(split_counts.get(split, 0)) for split in TARGET_SPLITS)
    if verified != expected_target:
        raise ValueError(f"verified {verified} kept rows but the 7 target splits hold {expected_target}")
    if len(kept_rows) != expected_target:
        raise ValueError(f"recorded {len(kept_rows)} kept rows but the 7 target splits hold {expected_target}")
    report = {
        "scanned_rows": scanned_target_rows,
        "verified_kept_rows": verified,
        "upstream_rows_by_split": dict(sorted(split_rows.items())),
        "upstream_unique_tasks_by_split": {k: len(v) for k, v in sorted(split_unique_ids.items())},
    }
    return tasks, kept_rows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default=REPORT)
    parser.add_argument("--tasks", default=TASKS_PARQUET)
    parser.add_argument("--kept", default=KEPT_PARQUET)
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    pool, split_counts = pool_kept_rows(fs)
    tasks, kept_rows, scan_report = scan_upstream(pool, fs, split_counts)

    corpora = load_corpora()
    indexes = build_indexes(corpora)
    task_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for split in sorted(TARGET_SPLITS):
        split_tasks = [task for (task_split, _), task in tasks.items() if task_split == split]
        corpus_names = list(SPLIT_CORPORA[split])
        matched_tasks = 0
        matched_rows = 0
        repo_hit_rows = 0
        max_prompt_score = 0.0
        corpus_stats: dict[str, Any] = {}
        for name in corpus_names:
            corpus_stats[name] = {"alias_hit_tasks": 0, "repo_hit_tasks": 0, "prompt_hit_tasks": 0, "fuzzy_tasks": 0}
        examples = []
        for task in sorted(split_tasks, key=lambda item: item.upstream_task_id):
            result = match_upstream_task(task, indexes, corpus_names)
            if result.get("bound"):
                matched_tasks += 1
                matched_rows += task.kept_row_count
            for name in corpus_names:
                entry = result["corpora"][name]
                if entry["alias_hits"]:
                    corpus_stats[name]["alias_hit_tasks"] += 1
                if entry["repo_hits"]:
                    corpus_stats[name]["repo_hit_tasks"] += 1
                    repo_hit_rows += task.kept_row_count
                if entry["prompt_kind"] != "none":
                    corpus_stats[name]["prompt_hit_tasks"] += 1
                max_prompt_score = max(max_prompt_score, float(entry["prompt_score"] or 0.0))
                if entry["prompt_kind"] == "fuzzy":
                    corpus_stats[name]["fuzzy_tasks"] += 1
            if result.get("bound") and len(examples) < 20:
                examples.append(
                    {
                        "upstream_task_id": task.upstream_task_id,
                        "bound_tasks": result.get("bound_tasks", [])[:3],
                        "match_kind": result.get("match_kind"),
                    }
                )
            prompt = task.best_prompt()
            task_rows.append(
                {
                    "SPLIT": split,
                    "UPSTREAM_TASK_ID": task.upstream_task_id,
                    "KEPT_ROW_COUNT": task.kept_row_count,
                    "BOUND": bool(result.get("bound")),
                    "BOUND_CORPUS": result.get("bound_corpus"),
                    "BOUND_TASK_SPEC_ID": (result.get("bound_tasks") or [None])[0],
                    "MATCH_KIND": result.get("match_kind"),
                    "MATCH_SCORE": result.get("match_score"),
                    "MATCH_DETAIL_JSON": json.dumps(result, sort_keys=True),
                    "REPOS_JSON": json.dumps(sorted(task.repos), sort_keys=True),
                    "COMMITS_JSON": json.dumps(sorted(task.commits), sort_keys=True),
                    "IDENTIFIERS_JSON": json.dumps(sorted(task.identifiers), sort_keys=True),
                    "RECORD_TYPES_JSON": json.dumps(dict(sorted(task.record_types.items())), sort_keys=True),
                    "PROMPT_CHARS": len(prompt),
                    "PROMPT_SAMPLE": normalized_text(prompt)[:500],
                    "PROMPT_SHA256": hashlib.sha256(normalized_text(prompt).encode()).hexdigest(),
                }
            )
        kept_total = split_counts.get(split, 0)
        summary[split] = {
            "kept_rows": kept_total,
            "upstream_rows": scan_report["upstream_rows_by_split"].get(split, 0),
            "upstream_unique_tasks": scan_report["upstream_unique_tasks_by_split"].get(split, 0),
            "kept_unique_tasks": len(split_tasks),
            "matched_kept_tasks": matched_tasks,
            "matched_kept_rows": matched_rows,
            "match_rate_rows": matched_rows / kept_total if kept_total else None,
            "match_rate_tasks": matched_tasks / len(split_tasks) if split_tasks else None,
            "repo_hit_rows": repo_hit_rows,
            "max_prompt_similarity": round(max_prompt_score, 4),
            "corpora": corpus_stats,
            "examples": examples,
        }

    task_table = pa.Table.from_pylist(
        task_rows,
        schema=pa.schema(
            [
                ("SPLIT", pa.string()),
                ("UPSTREAM_TASK_ID", pa.string()),
                ("KEPT_ROW_COUNT", pa.int64()),
                ("BOUND", pa.bool_()),
                ("BOUND_CORPUS", pa.string()),
                ("BOUND_TASK_SPEC_ID", pa.string()),
                ("MATCH_KIND", pa.string()),
                ("MATCH_SCORE", pa.float64()),
                ("MATCH_DETAIL_JSON", pa.string()),
                ("REPOS_JSON", pa.string()),
                ("COMMITS_JSON", pa.string()),
                ("IDENTIFIERS_JSON", pa.string()),
                ("RECORD_TYPES_JSON", pa.string()),
                ("PROMPT_CHARS", pa.int64()),
                ("PROMPT_SAMPLE", pa.string()),
                ("PROMPT_SHA256", pa.string()),
            ]
        ),
    )
    kept_table = pa.Table.from_pylist(kept_rows)
    report = {
        "pool": POOL,
        "upstream": {
            "repo": RICARDO_REPO,
            "revision": RICARDO_REVISION,
            **scan_report,
        },
        "corpora_sizes": {name: len(tasks_) for name, tasks_ in sorted(corpora.items())},
        "splits": summary,
    }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    with fs.open(args.tasks, "wb") as stream:
        pq.write_table(task_table, stream)
    with fs.open(args.kept, "wb") as stream:
        pq.write_table(kept_table, stream)
    log.info("wrote %s, %s, %s", args.report, args.tasks, args.kept)
    for split, entry in summary.items():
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


if __name__ == "__main__":
    main()
