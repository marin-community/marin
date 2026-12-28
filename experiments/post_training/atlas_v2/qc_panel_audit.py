# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the ``unknown``/``unavailable`` rows of Atlas v2 QC SAMPLE panels.

Reads the recorded panel Parquet for each named source, groups the inconclusive rows by
the reviewer's own explanation, and joins them back onto the retained task rows so a
pipeline root cause can be named per source. Runs in-region: every read is object storage.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import click
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

EXPLANATION_PREVIEW_CHARACTERS = 240
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".pdf")
PROMPT_BUCKETS = ((2_000, "<2k"), (8_000, "2k-8k"), (32_000, "8k-32k"), (128_000, "32k-128k"))
TASK_COLUMNS = ("task_id", "prompt", "grader_type", "task_json", "grader_config_json", "reference_solution")
TASK_BATCH_ROWS = 16


def normalize_explanation(text: str) -> str:
    """Collapse an explanation to its leading claim so near-identical rows group together."""
    head = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0].lower()
    head = re.sub(r"[^a-z0-9 ]+", " ", head)
    return " ".join(head.split())[:120]


def prompt_bucket(characters: int) -> str:
    for limit, label in PROMPT_BUCKETS:
        if characters < limit:
            return label
    return ">=128k"


@dataclass(frozen=True)
class PanelRow:
    task_id: str
    verdict: str
    explanation: str


def read_panel(uri: str) -> list[PanelRow]:
    with StoragePath(uri).open("rb") as handle:
        table = pq.read_table(handle)
    return [
        PanelRow(
            task_id=str(row["task_id"]),
            verdict=str(row.get("verdict") or "unknown"),
            explanation=str(row.get("explanation") or row.get("detail") or ""),
        )
        for row in table.to_pylist()
    ]


def retained_rows(uri: str, task_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Stream the retained task rows and keep only the ones this panel named.

    Batching stays small because an image-bearing task carries its inline resources as
    base64 in ``task_json``; decoding a whole batch of them exhausts the task's memory.
    """
    rows: dict[str, dict[str, Any]] = {}
    with StoragePath(uri).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        columns = [name for name in TASK_COLUMNS if name in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=TASK_BATCH_ROWS, columns=columns):
            for row in batch.to_pylist():
                if str(row["task_id"]) in task_ids:
                    rows[str(row["task_id"])] = row
    return rows


def image_resource_count(task_json: str | None) -> int:
    if not task_json:
        return 0
    try:
        spec = json.loads(task_json)
    except json.JSONDecodeError:
        return 0
    groups = spec.get("resources") or {}
    resources = [entry for role in groups.values() for entry in (role or ())]
    return sum(str(entry.get("path", "")).lower().endswith(IMAGE_SUFFIXES) for entry in resources)


def panel_slug(panel_uri: str) -> str:
    """The source slug a panel path records: ``<root>/panels/<slug>/<tier>/<run>.parquet``."""
    return StoragePath(panel_uri).parent.parent.name


def resolve_tasks_uri(entry: dict[str, Any]) -> str | None:
    """Find the retained task artifact when the served record carries no ``final_tasks_uri``."""
    if entry.get("tasks_uri"):
        return entry["tasks_uri"]
    slug = panel_slug(entry["panel_uri"])
    for pattern in (
        f"s3://marin-us-east-02a/marin/rl-data/atlas/deduped/{slug}/*/v*/tasks.parquet",
        f"s3://marin-us-east-02a/marin/rl-data/atlas/qc_drop/{slug}/*/tasks.parquet",
    ):
        matches = StoragePath(pattern).expand_glob()
        if matches:
            return str(max(matches, key=lambda path: path.mtime))
    return None


def audit_source(entry: dict[str, Any]) -> dict[str, Any]:
    tasks_uri = resolve_tasks_uri(entry)
    entry = {**entry, "tasks_uri": tasks_uri}
    panel = read_panel(entry["panel_uri"])
    verdicts = Counter(row.verdict for row in panel)
    inconclusive = [row for row in panel if row.verdict == "unknown"]
    by_reason = Counter(normalize_explanation(row.explanation) for row in inconclusive)

    task_ids = {row.task_id for row in inconclusive}
    tasks = retained_rows(entry["tasks_uri"], task_ids) if entry.get("tasks_uri") and task_ids else {}
    sizes = {
        task_id: {
            "prompt_characters": len(str(tasks[task_id].get("prompt") or "")),
            "has_task_json": bool(tasks[task_id].get("task_json")),
            "has_reference": bool(tasks[task_id].get("reference_solution")),
            "image_resources": image_resource_count(tasks[task_id].get("task_json")),
        }
        for task_id in task_ids
        if task_id in tasks
    }
    samples = [
        {
            "task_id": row.task_id,
            "verdict": row.verdict,
            "explanation": row.explanation[:1500],
            "prompt_characters": sizes.get(row.task_id, {}).get("prompt_characters"),
            "prompt_head": str(tasks.get(row.task_id, {}).get("prompt") or "")[:120],
            "prompt_tail": str(tasks.get(row.task_id, {}).get("prompt") or "")[-160:],
            "task_json_characters": len(str(tasks.get(row.task_id, {}).get("task_json") or "")),
            "grader_config": str(tasks.get(row.task_id, {}).get("grader_config_json") or "")[:400],
            "reference_characters": len(str(tasks.get(row.task_id, {}).get("reference_solution") or "")),
        }
        for row in inconclusive[:3]
    ]
    return {
        "source_id": entry["source_id"],
        "panel_uri": entry["panel_uri"],
        "tasks_uri": entry.get("tasks_uri"),
        "panel_size": len(panel),
        "verdicts": dict(verdicts),
        "inconclusive": len(inconclusive),
        "samples": samples,
        "unknown_without_task_row": len(task_ids) - len(sizes),
        "prompt_buckets": dict(Counter(prompt_bucket(value["prompt_characters"]) for value in sizes.values())),
        "task_flags": {
            "resolved_task_rows": len(sizes),
            "with_task_json": sum(value["has_task_json"] for value in sizes.values()),
            "with_reference": sum(value["has_reference"] for value in sizes.values()),
            "image_bearing": sum(value["image_resources"] > 0 for value in sizes.values()),
        },
        "reasons": [
            {
                "reason": reason,
                "count": count,
                "examples": [
                    row.explanation[:EXPLANATION_PREVIEW_CHARACTERS]
                    for row in inconclusive
                    if normalize_explanation(row.explanation) == reason
                ][:2],
            }
            for reason, count in by_reason.most_common(6)
        ],
    }


def load_entries(sources_json: str) -> list[dict[str, Any]]:
    """Read the source list from inline JSON, an object URI, or a checkout path."""
    if sources_json.lstrip().startswith("["):
        return json.loads(sources_json)
    path = StoragePath(sources_json)
    return json.loads(path.read_text())


@click.command()
@click.option(
    "--sources-json",
    required=True,
    help="Inline JSON list, or a path/URI, of {source_id, panel_uri, tasks_uri}.",
)
@click.option("--report-uri", default=None, help="Optional immutable object URI for the JSON report.")
def main(sources_json: str, report_uri: str | None) -> None:
    """Print one JSON audit record per source and optionally store the whole report."""
    configure_coreweave_s3()
    entries = load_entries(sources_json)
    reports = []
    for entry in entries:
        try:
            report = audit_source(entry)
        except Exception as error:  # one unreadable artifact must not hide the other 21 sources
            report = {"source_id": entry["source_id"], "panel_uri": entry["panel_uri"], "error": repr(error)}
        reports.append(report)
        click.echo(json.dumps(report, sort_keys=True))
    if report_uri:
        StoragePath(report_uri).write_text(json.dumps(reports, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
