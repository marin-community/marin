# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write the per-task mode map of the seed pool from the rules in ``marin.rollouts.task_modes``.

The pool's shard manifest used to carry one mode per source. This job turns the rules into one row per
pool task, which is what the pool revision and the shard manifest are built from: the mode, its basis, the
upstream split of a mixed source, whether the task is held until its environment exists, and the
environment document a blueprint-ready row must carry.

A mixed source needs its split label, which the filtered pool does not keep. Ricardo Stage 3's ``TASK_ID``
is ``ricardo_stage_3:<orig_idx>`` into the upstream scan of ``ricdomolm/deepseek-synthetic``, so the job
re-runs that scan with the pool builder's own row ordering and joins the benchmark back on.

Runs as an in-region Iris CPU job next to the pool with the HF secret.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from marin.rollouts.task_modes import MODE_BASIS_COLUMN, MODE_COLUMN
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import get_secret

from experiments.seed_rollouts.modes import (
    RICARDO_BENCHMARK_COLUMN,
    RICARDO_SOURCE,
    SOURCE_MODES,
    environment_document,
    is_held,
    mode_for,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("mode_map")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
POOL = f"{PREFIX}/seed_tasks.filtered.v3.parquet"
MAP = f"{PREFIX}/mode_audit/task_modes.parquet"
COUNTS = f"{PREFIX}/mode_audit/task_modes.json"

RICARDO_REPO = "ricdomolm/deepseek-synthetic"
RICARDO_REVISION = "68135eb233746d430197a9cc2da295a4e4409857"
PROMPT_COLUMNS = ("prompt", "instruction", "question", "messages", "input", "text")

MAP_COLUMNS = [
    ("POOL_TASK_KEY", pa.string()),
    ("SOURCE", pa.string()),
    (RICARDO_BENCHMARK_COLUMN, pa.string()),
    (MODE_COLUMN, pa.string()),
    (MODE_BASIS_COLUMN, pa.string()),
    ("HELD", pa.bool_()),
    ("NOTE", pa.string()),
    ("HOSTED_RUNNER", pa.string()),
    ("ENVIRONMENT_DOC", pa.string()),
]


def ricardo_benchmarks(kept_ids: dict[int, str], kept_texts: dict[str, str], token: str | None) -> dict[str, str]:
    """Benchmark label per kept pool task of Ricardo Stage 3, keyed by ``POOL_TASK_KEY``.

    The pool's ``TASK_ID`` is a position in this scan, so the label is only right if the scan reproduces
    the pool's own row order. Every kept row's text is compared with the pool text and a single mismatch
    fails the job, because a shifted scan would silently mislabel every later row.
    """
    api = HfApi()
    files = sorted(
        name
        for name in api.list_repo_files(RICARDO_REPO, repo_type="dataset", revision=RICARDO_REVISION)
        if name.endswith(".parquet")
    )
    log.info("Ricardo Stage 3: %d parquet files", len(files))
    labels: dict[str, str] = {}
    seen = 0
    for index, name in enumerate(files):
        local = hf_hub_download(RICARDO_REPO, name, repo_type="dataset", revision=RICARDO_REVISION, token=token)
        parquet = pq.ParquetFile(local)
        prompt_column = next((column for column in PROMPT_COLUMNS if column in parquet.schema_arrow.names), None)
        if prompt_column is None:
            raise ValueError(f"{name} has no prompt column: {parquet.schema_arrow.names}")
        for batch in parquet.iter_batches(batch_size=8192, columns=[prompt_column, "benchmark"]):
            prompts = batch.column(0).to_pylist()
            benchmarks = batch.column(1).to_pylist()
            for prompt, benchmark in zip(prompts, benchmarks, strict=True):
                if isinstance(prompt, list):
                    text = "\n\n".join(
                        str(message.get("content", ""))
                        for message in prompt
                        if isinstance(message, dict) and message.get("role") == "user"
                    ).strip()
                    if not text:
                        text = "\n\n".join(
                            str(message.get("content", "")) for message in prompt if isinstance(message, dict)
                        ).strip()
                else:
                    text = str(prompt or "").strip()
                if len(text) < 10:
                    continue
                key = kept_ids.get(seen)
                if key is not None:
                    if text != kept_texts[key]:
                        raise ValueError(
                            f"upstream row {seen} ({key}) does not match the pool text; the scan is misaligned"
                        )
                    labels[key] = str(benchmark or "none")
                seen += 1
        log.info("scanned %d/%d files, %d rows", index + 1, len(files), seen)
        os.unlink(local)
    if len(labels) != len(kept_ids):
        raise ValueError(f"the scan labelled {len(labels)} of {len(kept_ids)} kept rows")
    return labels


def pool_rows(fs: Any, pool: str) -> dict[str, Any]:
    """The pool's task keys, sources, ids and environments, plus the mixed source's text for the join check."""
    columns = ["POOL_TASK_KEY", "SOURCE", "TASK_ID", "ENVIRONMENT", "TASK"]
    out: dict[str, Any] = {column: [] for column in columns[:-1]}
    ricardo_text: dict[str, str] = {}
    with fs.open(pool, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=32768, columns=columns):
            keys = batch.column(0).to_pylist()
            sources = batch.column(1).to_pylist()
            out["POOL_TASK_KEY"].extend(keys)
            out["SOURCE"].extend(sources)
            out["TASK_ID"].extend(batch.column(2).to_pylist())
            out["ENVIRONMENT"].extend(batch.column(3).to_pylist())
            texts = batch.column(4).to_pylist()
            for key, source, text in zip(keys, sources, texts, strict=True):
                if source == RICARDO_SOURCE:
                    ricardo_text[key] = text
    out["RICARDO_TEXT"] = ricardo_text
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--map", default=MAP)
    parser.add_argument("--counts", default=COUNTS)
    args = parser.parse_args()

    fs, _ = filesystem_for(args.pool)
    pool = pool_rows(fs, args.pool)
    keys = pool["POOL_TASK_KEY"]
    sources = pool["SOURCE"]
    task_ids = pool["TASK_ID"]
    environments = pool["ENVIRONMENT"]
    log.info("pool rows: %d over %d sources", len(keys), len(set(sources)))

    unknown = sorted(set(sources) - set(SOURCE_MODES))
    if unknown:
        raise ValueError(f"sources without a mode rule: {unknown}")

    ricardo_keys = {
        int(task_id.split(":", 1)[1]): key
        for key, source, task_id in zip(keys, sources, task_ids, strict=True)
        if source == RICARDO_SOURCE
    }
    benches: dict[str, str] = {}
    if ricardo_keys:
        benches = ricardo_benchmarks(ricardo_keys, pool["RICARDO_TEXT"], get_secret("HF_TOKEN"))
        log.info("Ricardo splits: %s", dict(sorted(collections.Counter(benches.values()).items())))

    rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, Any]] = {}
    for key, source, environment in zip(keys, sources, environments, strict=True):
        benchmark = benches.get(key)
        decision = mode_for(source, benchmark)
        document = environment_document(decision)
        held = is_held(decision)
        if held and environment:
            raise ValueError(f"{key} is held but already carries an environment")
        rows.append(
            {
                "POOL_TASK_KEY": key,
                "SOURCE": source,
                RICARDO_BENCHMARK_COLUMN: benchmark,
                MODE_COLUMN: decision.mode.value,
                MODE_BASIS_COLUMN: decision.basis.value,
                "HELD": held,
                "NOTE": decision.note,
                "HOSTED_RUNNER": decision.hosted,
                "ENVIRONMENT_DOC": json.dumps(document, sort_keys=True) if document else None,
            }
        )
        entry = counts.setdefault(
            source,
            {
                "rows": 0,
                "modes": collections.Counter(),
                "bases": collections.Counter(),
                "held": 0,
                "splits": collections.Counter(),
            },
        )
        entry["rows"] += 1
        entry["modes"][decision.mode.value] += 1
        entry["bases"][decision.basis.value] += 1
        entry["held"] += int(held)
        if benchmark:
            entry["splits"][benchmark] += 1

    table = pa.Table.from_pylist(rows, schema=pa.schema(MAP_COLUMNS))
    with fs.open(args.map, "wb") as stream:
        pq.write_table(table, stream)
    log.info("wrote %s (%d rows)", args.map, table.num_rows)

    summary = {
        "pool": args.pool,
        "rows": len(rows),
        "sources": {
            source: {
                "rows": entry["rows"],
                "modes": dict(sorted(entry["modes"].items())),
                "bases": dict(sorted(entry["bases"].items())),
                "held": entry["held"],
                "splits": dict(sorted(entry["splits"].items())),
            }
            for source, entry in sorted(counts.items())
        },
        "held_rows": sum(entry["held"] for entry in counts.values()),
        "agentic_rows": sum(entry["modes"]["agentic"] for entry in counts.values()),
        "chat_rows": sum(entry["modes"]["chat"] for entry in counts.values()),
    }
    with fs.open(args.counts, "wb") as stream:
        stream.write(json.dumps(summary, indent=1, sort_keys=True).encode("utf-8"))
    log.info("agentic %d, chat %d, held %d", summary["agentic_rows"], summary["chat_rows"], summary["held_rows"])


if __name__ == "__main__":
    main()
