#!/usr/bin/env python3
"""In-region worker: rerun Atlas SAMPLE QC with the pinned Together GLM-5.3-Flash judge.

Each shard reviews every source on its manifest slice (100 tasks, or the whole population when
smaller), writes the complete per-task panel and a validated receipt under the QC-grind prefix, and
records the receipt's ``judge_spec_id`` so the reviewer resolves to a bound JudgeSpec instead of a
free-text model string.

The panel contract mirrors the Atlas v2 QC stage: a seeded uniform sample (seed 0) of the retained
task rows, one ``assess_task`` judgment per task, verdict counts excluding unknown/unavailable, and
findings for every non-good task.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import shutil
import tempfile
import math
import random
import sys
import time
import traceback
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.evaluation.atlas_qc_judge import (
    ATLAS_QC_MAX_COMPLETION_TOKENS,
    ATLAS_QC_PACKET_CHAR_LIMIT,
    ATLAS_QC_REASONING_EFFORT,
    ATLAS_QC_RUBRIC,
    ATLAS_QC_TOGETHER_JUDGE,
    ATLAS_QC_TOGETHER_SPEC,
)
from finestore.rl.curation import SourceQualityResult, Verdict
from marin.inference.openai_chat import OpenAIChatClient
from rigging.secrets import require_secret
from taskcompendium.pipeline.assessment_review import (
    AssessmentModel,
    assessment_records,
    assessment_request,
)
from taskcompendium.pipeline.chat_requests import chat_output

SPEC = ATLAS_QC_TOGETHER_SPEC
MODEL = ATLAS_QC_TOGETHER_JUDGE.model
BASE_URL = ATLAS_QC_TOGETHER_JUDGE.base_url
HARNESS_REVISION = 2
TARGET_REVIEWED = 100
INITIAL_PANEL = 120
MAX_CONCURRENT = 8
REVIEW_ATTEMPTS = 4
BACKFILL_ROUNDS = 3
MAX_REFERENCE_PREVIEW_CHARS = 4_000
MAX_GRADER_CONFIG_CHARS = 64_000
RESOLUTION_NOTE = (
    "Resolution pass: state a conclusive verdict when the packet supports one; use unknown only when a "
    "named fact needed to assess the task is absent from the packet."
)
TASKCOMPENDIUM_SPEC_KEY = "taskcompendium_spec"
TASK_KEY_SEPARATOR = "::"


def format_task_key(source_id: str, task_id: str) -> str:
    """Join a source and task id into the canonical ``<source_id>::<task_id>`` panel key."""
    return f"{source_id}{TASK_KEY_SEPARATOR}{task_id}"


@dataclass(frozen=True)
class TaskRow:
    task_id: str
    prompt: str
    grader_type: str
    grader_config: dict[str, Any]
    reference_solution: str | None
    metadata: dict[str, Any]


def _json_or(value: Any, default: Any) -> Any:
    if isinstance(value, str) and value:
        return json.loads(value)
    return default


def _render_legacy_prompt(spec: dict[str, Any]) -> str:
    """Render a legacy task spec's conversation events into the public task text."""
    events = (spec.get("context") or {}).get("events") or []
    chunks: list[str] = []
    for event in events:
        role = event.get("role") or event.get("type") or "event"
        content = event.get("content")
        if content is None:
            content = event.get("text") or ""
        if isinstance(content, list):
            content = "\n".join(str(part) for part in content)
        chunks.append(f"### {role}\n{content}")
    return "\n\n".join(chunks)


def task_row(row: dict[str, Any]) -> TaskRow:
    """Project one retained task row, matching ``atlas_v2.models.TaskSpec.from_row``.

    Legacy QC sample panels store ``task_spec`` and ``runtime`` JSON instead of the v2 row columns.
    """
    if row.get("task_spec"):
        spec = json.loads(row["task_spec"])
        grader = spec.get("grader") or {}
        return TaskRow(
            task_id=str(row["task_id"]),
            prompt=_render_legacy_prompt(spec),
            grader_type=str(grader.get("kind") or "programmatic"),
            grader_config={
                TASKCOMPENDIUM_SPEC_KEY: spec,
                "runtime": _json_or(row.get("runtime"), {}),
            },
            reference_solution=None,
            metadata={"source": spec.get("source")},
        )
    grader_config = _json_or(row.get("grader_config_json"), {})
    task_json = row.get("task_json")
    if task_json:
        grader_config[TASKCOMPENDIUM_SPEC_KEY] = json.loads(task_json)
    return TaskRow(
        task_id=str(row["task_id"]),
        prompt=str(row.get("prompt") or ""),
        grader_type=str(row.get("grader_type") or "programmatic"),
        grader_config=grader_config,
        reference_solution=row.get("reference_solution"),
        metadata=_json_or(row.get("metadata_json"), {}),
    )


def _truncate(value: Any, max_chars: int = 4_000) -> Any:
    if isinstance(value, str):
        return value if len(value) <= max_chars else value[:max_chars] + f"...[truncated {len(value) - max_chars} chars]"
    if isinstance(value, dict):
        return {key: _truncate(item, max_chars) for key, item in value.items()}
    if isinstance(value, list):
        return [_truncate(item, max_chars) for item in value[:64]]
    return value


def _compact_grader_config(config: dict[str, Any]) -> dict[str, Any]:
    """Keep the verifier spec and answer format when a grader config exceeds its budget."""
    if len(json.dumps(config, ensure_ascii=False, sort_keys=True)) <= MAX_GRADER_CONFIG_CHARS:
        return dict(config)
    compact: dict[str, Any] = {}
    for key, value in config.items():
        if key == TASKCOMPENDIUM_SPEC_KEY and isinstance(value, dict):
            subset = {
                name: value[name]
                for name in ("grader", "answer_format", "answer_type", "final_tools", "intended_use")
                if name in value
            }
            if isinstance(subset.get("grader"), dict):
                subset["grader"] = {k: v for k, v in subset["grader"].items() if k != "placement"}
            compact[key] = _truncate(subset)
        else:
            compact[key] = _truncate(value)
    return compact


def build_packet(task: TaskRow) -> dict[str, Any]:
    """Build the bounded QC evidence packet the assessment rubric expects."""
    prompt = task.prompt
    omissions: list[dict[str, Any]] = []
    if len(prompt) > ATLAS_QC_PACKET_CHAR_LIMIT:
        half = ATLAS_QC_PACKET_CHAR_LIMIT // 2
        omissions.append(
            {"field": "prompt", "original_chars": len(prompt), "kept_prefix": half, "kept_suffix": half}
        )
        prompt = prompt[:half] + "\n...[truncated middle]...\n" + prompt[-half:]

    reference = task.reference_solution
    if reference is not None and len(reference) > MAX_REFERENCE_PREVIEW_CHARS:
        reference = reference[:MAX_REFERENCE_PREVIEW_CHARS] + "…"

    payload: dict[str, Any] = {
        "task_id": task.task_id,
        "prompt": prompt,
        "grader_type": task.grader_type,
        "grader_config": _compact_grader_config(task.grader_config),
        "has_reference": bool(task.reference_solution),
    }
    if reference is not None:
        payload["reference_preview"] = reference
    return {
        "task_id": task.task_id,
        "cohort": "admitted",
        "packet_json": json.dumps({"task": payload}, ensure_ascii=False),
        "omissions": omissions,
    }


def seeded_order(size: int, count: int, seed: int) -> list[int]:
    """Indices of a uniform draw without replacement, preserving row order (QC-stage sampling)."""
    if size <= count:
        return list(range(size))
    return sorted(random.Random(seed).sample(range(size), count))


def review_tasks(
    client: OpenAIChatClient,
    source_id: str,
    tasks: list[TaskRow],
    *,
    attempts: int = REVIEW_ATTEMPTS,
    note: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Review every task in ``tasks``, retrying transport failures and unparseable replies."""
    packets = {task.task_id: build_packet(task) for task in tasks}
    model = AssessmentModel(model=MODEL, revision=MODEL, max_tokens=ATLAS_QC_MAX_COMPLETION_TOKENS)
    pending = list(packets)
    resolved: dict[str, dict[str, Any]] = {}
    for attempt in range(1, attempts + 1):
        if not pending:
            break
        curation = {"source_id": source_id} | ({"resolution_retry": note} if note else {})
        requests = [
            assessment_request(
                packets[task_id],
                curation=curation,
                rubric=ATLAS_QC_RUBRIC,
                model=MODEL,
                max_tokens=model.max_tokens,
                reasoning_effort=ATLAS_QC_REASONING_EFFORT,
            )
            for task_id in pending
        ]
        output = chat_output(client, requests, max_concurrent=MAX_CONCURRENT)
        coerced: set[str] = set()
        records = assessment_records(output.output, {task_id: packets[task_id] for task_id in pending}, coerced=coerced)
        next_pending: list[str] = []
        for record in records:
            value = record.value
            if value is None:
                resolved[record.task_id] = {
                    "task_id": record.task_id,
                    "verdict": Verdict.UNKNOWN.value,
                    "defective": False,
                    "explanation": str(record.detail or "Judgment unavailable"),
                    "evidence_ids": [],
                    "coercions": [],
                    "status": "unavailable",
                }
                next_pending.append(record.task_id)
                continue
            verdict = value.verdict
            resolved[record.task_id] = {
                "task_id": record.task_id,
                "verdict": verdict.value,
                "defective": verdict in (Verdict.SOME_ISSUES, Verdict.BAD),
                "explanation": value.explanation,
                "evidence_ids": list(value.evidence_ids),
                "coercions": ["evidence_ids"] if record.task_id in coerced else [],
                "status": "reviewed",
            }
        pending = next_pending
        print(
            f"[qc] {source_id} attempt {attempt}: {len(resolved) - len(pending)}/{len(packets)} resolved",
            flush=True,
        )
    return resolved


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    verdict_counts = Counter(row["verdict"] for row in rows)
    unavailable = sum(1 for row in rows if row["status"] == "unavailable")
    uncertain = verdict_counts[Verdict.UNKNOWN.value] - unavailable
    reviewed = verdict_counts[Verdict.GOOD.value] + verdict_counts[Verdict.SOME_ISSUES.value] + verdict_counts[
        Verdict.BAD.value
    ]
    defective = verdict_counts[Verdict.SOME_ISSUES.value] + verdict_counts[Verdict.BAD.value]
    return {
        "panel_size": len(rows),
        "reviewed": reviewed,
        "unavailable": unavailable,
        "uncertain": uncertain,
        "defective": defective,
        "verdict_counts": {key: verdict_counts.get(key, 0) for key in ("good", "some_issues", "bad", "unknown")},
    }


LOCAL_COPY_BYTES = 512 * 1024 * 1024


def _part_size(part: str) -> int:
    fs, path = fsspec.core.url_to_fs(part)
    return int(fs.info(path)["size"])


@contextlib.contextmanager
def open_part(part: str, cache_dir: Path):
    """Open a task-table part, staging an object too large to stream comfortably onto local disk."""
    if _part_size(part) < LOCAL_COPY_BYTES:
        fs, path = fsspec.core.url_to_fs(part)
        with fs.open(path, "rb") as handle:
            yield handle
        return
    cached = cache_dir / hashlib.sha256(part.encode()).hexdigest()
    if not cached.exists():
        partial = cached.with_suffix(".partial")
        fs, path = fsspec.core.url_to_fs(part)
        with fs.open(path, "rb") as source, partial.open("wb") as sink:
            shutil.copyfileobj(source, sink, length=64 * 1024 * 1024)
        partial.rename(cached)
    with cached.open("rb") as handle:
        yield handle


TASK_COLUMNS = (
    "task_id",
    "prompt",
    "grader_type",
    "task_json",
    "grader_config_json",
    "reference_solution",
    "metadata_json",
)


def _resolve_parts(uri: str) -> list[str]:
    """Return the parquet objects behind ``uri``, which may name a dataset directory."""
    if uri.endswith(".parquet"):
        return [uri]
    fs, path = fsspec.core.url_to_fs(uri)
    parts = sorted(f"s3://{part}" for part in fs.glob(path.rstrip("/") + "/*.parquet"))
    if not parts:
        parts = sorted(f"s3://{part}" for part in fs.glob(path.rstrip("/") + "/*/*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parquet parts under {uri}")
    return parts


@dataclass(frozen=True)
class Population:
    """A source's task population read in row batches, so large task tables stay out of memory."""

    uri: str
    parts: list[str]
    columns: list[str] | None
    num_rows: int
    row_ids: list[str]
    cache_dir: Path

    def rows_at(self, indices: list[int]) -> list[dict[str, Any]]:
        """Return the rows at ``indices`` in the requested order."""
        wanted = {self.row_ids[index]: index for index in indices}
        found: dict[int, dict[str, Any]] = {}
        pending = dict(wanted)
        for part in self.parts:
            with open_part(part, self.cache_dir) as handle:
                parquet = pq.ParquetFile(handle)
                for batch in parquet.iter_batches(batch_size=32, columns=self.columns, use_threads=False):
                    for row in batch.to_pylist():
                        row_id = str(row.get("task_id") or "")
                        if row_id in pending:
                            found[pending.pop(row_id)] = row
                    if not pending:
                        break
            if not pending:
                break
        if pending:
            raise ValueError(f"{self.uri}: {len(pending)} sampled rows are absent from the task table")
        return [found[index] for index in indices]


def load_population(entry: dict[str, Any]) -> Population:
    """Return the source population handle for a dedup table, legacy panel or census artifact."""
    source_id = entry["source_id"]
    candidates = [entry["tasks_uri"]]
    if entry.get("tasks_kind") == "legacy_sample_panel" and entry.get("legacy_input"):
        base = entry["legacy_input"].rstrip("/")
        candidates = [f"{base}/specs", f"{base}/outputs/main", f"{base}/outputs", entry["tasks_uri"]]
    for candidate in candidates:
        try:
            parts = _resolve_parts(candidate)
            fs, path = fsspec.core.url_to_fs(parts[0])
            with fs.open(path, "rb") as handle:
                schema = set(pq.ParquetFile(handle).schema_arrow.names)
            if "task_spec" in schema:
                columns = [name for name in ("task_id", "task_spec", "runtime") if name in schema]
            elif "prompt" in schema:
                columns = [name for name in TASK_COLUMNS if name in schema]
            else:
                continue
            cache_dir = Path(tempfile.mkdtemp(prefix="qc-tasks-"))
            ids: list[str] = []
            for part in parts:
                with open_part(part, cache_dir) as handle:
                    for batch in pq.ParquetFile(handle).iter_batches(batch_size=8192, columns=["task_id"]):
                        ids.extend(str(value) for value in batch.column("task_id").to_pylist())
            if not ids:
                shutil.rmtree(cache_dir, ignore_errors=True)
                continue
            return Population(
                uri=candidate,
                parts=parts,
                columns=columns,
                num_rows=len(ids),
                row_ids=ids,
                cache_dir=cache_dir,
            )
        except Exception as error:
            print(f"[qc] {source_id}: skipping {candidate} ({type(error).__name__}: {error})", flush=True)
    raise ValueError(f"{source_id}: no readable task population in {candidates}")


def run_source(client: OpenAIChatClient, entry: dict[str, Any], out_prefix: str, commit: str) -> dict[str, Any]:
    source_id = entry["source_id"]
    slug = entry["slug"]
    started = time.time()
    population_rows = load_population(entry)
    population = population_rows.num_rows
    tasks_uri = population_rows.uri
    if population == 0:
        raise ValueError(f"{source_id}: task table {tasks_uri} is empty")
    target = min(TARGET_REVIEWED, population)
    row_ids = population_rows.row_ids

    def materialize(indices: list[int]) -> list[TaskRow]:
        return [task_row(row) for row in population_rows.rows_at(indices)]

    size_initial = min(INITIAL_PANEL, population)
    selected = seeded_order(population, size_initial, 0)
    chosen = list(selected)
    tasks = materialize(chosen)
    grades = review_tasks(client, source_id, tasks)

    unknown_ids = [
        task.task_id
        for task in tasks
        if grades[task.task_id]["verdict"] == Verdict.UNKNOWN.value and grades[task.task_id]["status"] == "reviewed"
    ]
    if unknown_ids:
        by_id = {task.task_id: task for task in tasks}
        resolved = review_tasks(client, source_id, [by_id[task_id] for task_id in unknown_ids], note=RESOLUTION_NOTE)
        for task_id, row in resolved.items():
            if row["verdict"] != Verdict.UNKNOWN.value:
                grades[task_id] = row
        print(
            f"[qc] {source_id} resolution pass: "
            f"{sum(1 for task_id in unknown_ids if grades[task_id]['verdict'] != Verdict.UNKNOWN.value)}"
            f"/{len(unknown_ids)} unknowns resolved",
            flush=True,
        )

    rounds = 0
    while True:
        rows = [grades[row_id] for row_id in (row_ids[index] for index in chosen)]
        summary = _summary(rows)
        remaining = [index for index in range(population) if index not in set(chosen)]
        if summary["reviewed"] >= target or not remaining or rounds >= BACKFILL_ROUNDS:
            break
        rounds += 1
        need = max(target - summary["reviewed"], 1)
        extra = seeded_order(len(remaining), min(len(remaining), max(need * 2, 5)), rounds)
        new_indices = [remaining[index] for index in extra]
        chosen.extend(new_indices)
        backfill_tasks = materialize(new_indices)
        tasks.extend(backfill_tasks)
        grades.update(review_tasks(client, source_id, backfill_tasks))
        print(
            f"[qc] {source_id} backfill round {rounds}: +{len(new_indices)} tasks "
            f"(reviewed {summary['reviewed']}/{target})",
            flush=True,
        )

    rows = [grades[row_id] for row_id in (row_ids[index] for index in chosen)]
    summary = _summary(rows)
    if summary["reviewed"] == 0:
        raise ValueError(f"{source_id}: no task produced a conclusive verdict")

    quality = SourceQualityResult(
        reviewed=summary["reviewed"],
        issue_count=summary["defective"],
        issues=sorted(
            {
                row["verdict"]
                for row in rows
                if row["verdict"] in (Verdict.SOME_ISSUES.value, Verdict.BAD.value)
            }
        ),
        repair_recommendation="",
        unavailable_count=summary["unavailable"],
        uncertain_count=summary["uncertain"],
    )
    verdict = quality.verdict.value

    evidence_rows: list[dict[str, Any]] = [
        {**row, "task_key": format_task_key(source_id, row["task_id"])} for row in rows
    ]

    run_id = str(uuid.uuid4())
    panel_uri = f"{out_prefix}/panels/{slug}/sample/{run_id}.parquet"
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(evidence_rows), buffer)
    payload = buffer.getvalue().to_pybytes()
    panel_sha256 = hashlib.sha256(payload).hexdigest()
    panel_fs, panel_path = fsspec.core.url_to_fs(panel_uri)
    with panel_fs.open(panel_path, "wb") as handle:
        handle.write(payload)

    findings = [
        {
            "task_id": row["task_id"],
            "task_key": format_task_key(source_id, row["task_id"]),
            "verdict": row["verdict"],
            "explanation": row["explanation"],
            "evidence_ids": row["evidence_ids"],
        }
        for row in rows
        if row["verdict"] in (Verdict.SOME_ISSUES.value, Verdict.BAD.value)
    ]

    elapsed = round(time.time() - started, 1)
    receipt: dict[str, Any] = {
        "receipt_version": 1,
        "harness_revision": HARNESS_REVISION,
        "stage": "qc_review",
        "source_id": source_id,
        "qc_tier": "SAMPLE",
        "qc_mode": "permissive",
        "stage_commit_sha": commit,
        # The receipt stores the bound reviewer identity as the bare content-addressed spec id; the
        # full descriptor is evidence beside it, not the served reviewer field.
        "judge_spec": SPEC.judge_spec_id,
        "judge_spec_descriptor": dataclasses.asdict(SPEC),
        "judge_spec_id": SPEC.judge_spec_id,
        "judge_rubric_version": "atlas-qc-stage/assessment-v2+truncation-rule",
        "judge_rubric_sha256": hashlib.sha256(ATLAS_QC_RUBRIC.encode()).hexdigest(),
        "input_pin": {
            "tasks_uri": tasks_uri,
            "tasks_sha256": entry.get("tasks_sha256"),
            "tasks_kind": entry.get("tasks_kind", "dedup_tasks"),
            "population": population,
            "manifest_population": entry.get("population"),
            "sample_seed": 0,
            "sample_floor": TARGET_REVIEWED,
        },
        "output_ref": {
            "disposition": "pass",
            "qc_tier": "SAMPLE",
            "qc_mode": "permissive",
            "verdict": verdict,
            "qc_result": verdict,
            "issue_rate": quality.issue_rate,
            "judge_model": MODEL,
            "judge_spec_id": SPEC.judge_spec_id,
            "panel_size": summary["panel_size"],
            "reviewed": summary["reviewed"],
            "unavailable_count": summary["unavailable"],
            "uncertain_count": summary["uncertain"],
            "defect_counts": {
                key: summary["verdict_counts"][key]
                for key in (Verdict.SOME_ISSUES.value, Verdict.BAD.value)
                if summary["verdict_counts"][key]
            },
            "panel_uri": panel_uri,
            "panel_sha256": panel_sha256,
            "backfill_rounds": rounds,
            "elapsed_seconds": elapsed,
        },
        "verdict_counts": summary["verdict_counts"],
        "findings": findings,
        "tasks": [
            {
                "task_id": row["task_id"],
                "verdict": row["verdict"],
                "status": row["status"],
                "explanation": row["explanation"],
                "evidence_ids": row["evidence_ids"],
            }
            for row in rows
        ],
    }
    floor = min(TARGET_REVIEWED, population)
    if summary["reviewed"] >= floor:
        basis = "sample_floor"
    elif summary["panel_size"] == population and summary["uncertain"] + summary["unavailable"]:
        basis = "whole_available_population"
    else:
        basis = "short"
    receipt["completeness"] = {
        "basis": basis,
        "floor": floor,
        "shortfall": max(floor - summary["reviewed"], 0),
        "source_population": entry.get("population"),
    }
    receipt["validation"] = validate_receipt(receipt, population)
    print(
        f"[qc] DONE {source_id}: verdict={verdict} reviewed={summary['reviewed']} "
        f"unknown={summary['uncertain']} unavailable={summary['unavailable']} "
        f"findings={len(findings)} basis={basis} complete={receipt['validation']['complete']} "
        f"in {elapsed}s -> {panel_uri}",
        flush=True,
    )
    if not receipt["validation"]["complete"]:
        print(f"[qc] INCOMPLETE {source_id}: {'; '.join(receipt['validation']['failures'])}", flush=True)
    return receipt


def validate_receipt(receipt: dict[str, Any], population: int) -> dict[str, Any]:
    """Check the receipt against the strict QC completeness rule."""
    ref = receipt["output_ref"]
    failures: list[str] = []
    counts = receipt["verdict_counts"]
    floor = min(TARGET_REVIEWED, population)
    if ref["reviewed"] < floor and not (
        receipt["completeness"]["basis"] == "whole_available_population" and ref["panel_size"] == population
    ):
        failures.append(f"reviewed {ref['reviewed']} below the {floor} floor")
    if counts["good"] + counts["some_issues"] + counts["bad"] != ref["reviewed"]:
        failures.append("good+some_issues+bad does not equal reviewed")
    if counts["unknown"] != ref["uncertain_count"] + ref["unavailable_count"]:
        failures.append("unknown count does not equal uncertain+unavailable")
    if ref["panel_size"] != ref["reviewed"] + ref["uncertain_count"] + ref["unavailable_count"]:
        failures.append("panel size does not equal reviewed+uncertain+unavailable")
    if len(receipt["findings"]) != counts["some_issues"] + counts["bad"]:
        failures.append("findings do not cover every non-good reviewed task")
    if any(not finding["explanation"].strip() or not finding["evidence_ids"] for finding in receipt["findings"]):
        failures.append("a finding lacks an explanation or evidence citation")
    if not receipt["judge_spec_id"] or receipt["judge_spec_id"] != receipt["judge_spec_descriptor"]["judge_spec_id"]:
        failures.append("judge_spec_id does not match the bound judge spec")
    if not ref["panel_uri"] or not ref["panel_sha256"]:
        failures.append("panel evidence is not recorded")
    return {"complete": not failures, "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("qc_rerun_tg_manifest.json"))
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=12)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--stage-commit", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-indices", default="")
    args = parser.parse_args()

    entries = json.loads(args.manifest.read_text())
    only = {int(value) for value in args.only_indices.split(",") if value.strip()}
    mine = [
        entry
        for position, entry in enumerate(entries)
        if position % args.shard_count == args.shard_index and (not only or entry["idx"] in only)
    ]
    client = OpenAIChatClient(base_url=BASE_URL, token=require_secret("TOGETHER_API_KEY"), timeout=300.0)
    results: list[dict[str, Any]] = []
    for entry in mine:
        slug = entry["slug"]
        marker = f"{args.out_prefix}/receipts/{slug}.json"
        marker_fs, marker_path = fsspec.core.url_to_fs(marker)
        if marker_fs.exists(marker_path) and not args.force:
            previous = json.loads(marker_fs.cat(marker_path))
            if previous.get("harness_revision") == HARNESS_REVISION and previous.get("validation", {}).get("complete"):
                results.append({"source_id": entry["source_id"], "status": "skipped", "complete": True})
                print(f"[qc] SKIP {entry['source_id']}: complete receipt already written", flush=True)
                continue
            print(f"[qc] REDO {entry['source_id']}: previous receipt is incomplete", flush=True)
        if not entry.get("tasks_uri"):
            results.append({"source_id": entry["source_id"], "status": "unresolved_tasks_uri", "complete": False})
            print(f"[qc] SKIP {entry['source_id']}: no tasks URI resolved", flush=True)
            continue
        try:
            receipt = run_source(client, entry, args.out_prefix, args.stage_commit)
        except Exception as error:
            results.append(
                {"source_id": entry["source_id"], "status": "failed", "complete": False, "error": str(error)[:400]}
            )
            print(f"[qc] FAILED {entry['source_id']}: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc()
            continue
        with marker_fs.open(marker_path, "wb") as handle:
            handle.write(json.dumps(receipt, indent=1).encode())
        complete = receipt["validation"]["complete"]
        results.append(
            {
                "source_id": entry["source_id"],
                "status": "complete" if complete else "incomplete",
                "complete": complete,
                "reviewed": receipt["output_ref"]["reviewed"],
                "verdict": receipt["output_ref"]["verdict"],
                "failures": receipt["validation"]["failures"],
            }
        )

    shard_uri = f"{args.out_prefix}/shards/shard-{args.shard_index:02d}.json"
    shard_fs, shard_path = fsspec.core.url_to_fs(shard_uri)
    done = sum(1 for result in results if result["complete"])
    hard_failures = sum(1 for result in results if result["status"] in ("failed", "unresolved_tasks_uri"))
    summary = {
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "judge_spec_id": SPEC.judge_spec_id,
        "stage_commit": args.stage_commit,
        "sources": len(results),
        "complete": done,
        "incomplete": len(results) - done,
        "failed": hard_failures,
        "results": results,
    }
    with shard_fs.open(shard_path, "wb") as handle:
        handle.write(json.dumps(summary, indent=1).encode())
    print(f"[shard] {done}/{len(results)} complete, {len(results) - done} incomplete -> {shard_uri}", flush=True)
    return 0 if hard_failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
