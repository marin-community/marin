# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the static prompt/output-contract check over every Available Atlas source.

The ingest stage checks one row at a time; this command reuses the same checker over the
retained ``final_tasks_uri`` payload of each live source so repairs can be prioritised
before the next full conversion. It reads a bounded number of rows per source, never
writes task data, and publishes one immutable JSON report.

The source list comes from the caller as a small JSON file of catalog rows, because the
catalog query runs where Marina is reachable and the scan runs where the object store is.
Submit the file with ``--include`` so the job bundle carries it.
"""

import argparse
import json
import resource
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import ScriptGrader, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.models import PROMPT_CONTRACT_CHECK
from taskcompendium.pipeline.prompt_contract import (
    DYNAMIC_PATH,
    DYNAMIC_READ,
    QC_CRITERION,
    ContractStatus,
    PromptContract,
    prompt_contract,
    readable_text,
)
from taskcompendium.runtime.resources import resource_bytes

REPORT_URI = "s3://marin-us-east-02a/marin/scratch/atlas-manager/prompt-contract-backfill/20261228/report.json"
REPORT_REVISION = "1"
DEFAULT_ROWS_PER_SOURCE = 500
DEFAULT_WORKERS = 8
MAX_EXAMPLES = 3
DETAIL_CHARS = 400
MAX_BYTES_PER_SOURCE = 40_000_000
"""Task payload decoded from one source; a source is homogeneous, so its head is its contract."""

MAX_GROUP_BYTES = 8_000_000_000
"""Largest single Parquet row group decoded at once; a larger one would exhaust the task's memory."""


@dataclass(frozen=True)
class RowResult:
    """One checked row's outcome."""

    task_id: str
    status: str
    detail: str


@dataclass(frozen=True)
class CatalogRow:
    """One live Atlas catalog row the scan covers."""

    source_id: str
    uri: str | None
    declared_count: int | None
    parent_source_id: str | None


@dataclass
class SourceResult:
    """One source's aggregate outcome and the evidence for its hit list entry."""

    source_id: str
    parent_source_id: str | None
    uri: str | None
    declared_count: int | None
    rows_checked: int = 0
    row_groups: int = 0
    decoded_bytes: int = 0
    row_statuses: Counter[str] = field(default_factory=Counter)
    failed_rows: int = 0
    undecided_rows: int = 0
    failures: list[RowResult] = field(default_factory=list)
    undecided: list[RowResult] = field(default_factory=list)
    unparsed: int = 0
    error: str | None = None
    blocked: str | None = None
    """Why a payload could not be checked: a legacy schema, an oversized row group, or a read error."""

    @property
    def status(self) -> str:
        if self.uri is None:
            return "no_payload"
        if self.blocked is not None:
            return self.blocked
        if self.failed_rows:
            return "fail"
        if not self.rows_checked:
            return "no_payload"
        if self.undecided_rows:
            return "unknown"
        return "pass"

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["status"] = self.status
        payload["row_statuses"] = dict(self.row_statuses)
        return payload


def read_sources(path: str) -> list[CatalogRow]:
    """Read the staged catalog rows: ``[source_id, final_tasks_uri, final_task_count, parent]``."""
    with open(path) as handle:
        rows = [CatalogRow(*row) for row in json.load(handle)]
    unique = {(row.source_id, row.uri): row for row in rows}
    if len(unique) != len(rows):
        raise SystemExit("The staged catalog rows repeat a source")
    return [unique[key] for key in sorted(unique, key=lambda key: (key[0], key[1] or ""))]


def check_source(source: CatalogRow, limit: int) -> SourceResult:
    """Check the first ``limit`` retained rows of one source's task payload."""
    result = SourceResult(source.source_id, source.parent_source_id, source.uri, source.declared_count)
    uri = source.uri
    if uri is None:
        return result
    try:
        with StoragePath(uri).open("rb") as handle:
            reader = pq.ParquetFile(handle)
            columns = set(reader.schema_arrow.names)
            if not {"task_id", "task_json"} <= columns:
                result.blocked = "legacy"
                result.error = (
                    "payload carries the legacy prompt/grader_config schema, not a TaskSpec"
                    if {"prompt", "grader_config_json"} <= columns
                    else f"payload columns are {sorted(columns)[:12]}"
                )
                return result
            metadata = reader.metadata
            groups = sorted(
                (metadata.row_group(index).total_byte_size, index) for index in range(metadata.num_row_groups)
            )
            result.row_groups = len(groups)
            if groups and groups[0][0] > MAX_GROUP_BYTES:
                result.blocked = "oversized"
                result.error = f"smallest row group is {groups[0][0] / 1e9:.1f} GB"
                return result
            for _bytes, index in groups:
                group = reader.read_row_group(index, columns=["task_id", "task_json"]).to_pydict()
                for task_id, task_json in zip(group["task_id"], group["task_json"], strict=True):
                    if result.rows_checked >= limit:
                        return result
                    _check_row(task_id, task_json, result)
                    result.decoded_bytes += len(task_json or "")
                    if result.decoded_bytes > MAX_BYTES_PER_SOURCE:
                        return result
    except Exception as error:  # A single unreadable payload must not hide the other sources.
        result.blocked = "unreadable"
        result.error = f"{type(error).__name__}: {error}"
    finally:
        _release_memory()
    return result


def _release_memory() -> None:
    """Return decoded row groups to the operating system between sources."""
    pa.default_memory_pool().release_unused()
    pa.jemalloc_set_decay_ms(0)


def _check_row(task_id: str, task_json: str, result: SourceResult) -> None:
    result.rows_checked += 1
    try:
        task = TaskSpec.model_validate_json(task_json)
    except ValueError:
        result.unparsed += 1
        return
    contract: PromptContract = prompt_contract(task)
    status = contract.status.value
    result.row_statuses[status] += 1
    if contract.status is not ContractStatus.FAIL and contract.status is not ContractStatus.UNKNOWN:
        return
    if contract.status is ContractStatus.FAIL:
        result.failed_rows += 1
        if len(result.failures) < MAX_EXAMPLES:
            result.failures.append(RowResult(task_id, status, _fail_detail(contract)))
        return
    result.undecided_rows += 1
    if len(result.undecided) < MAX_EXAMPLES:
        detail = "; ".join(contract.unknown) + f" | grader {_grader_summary(task)}"
        result.undecided.append(RowResult(task_id, status, _trim(detail)))


def _grader_summary(task: TaskSpec) -> str:
    """The grader shape behind an undecided contract, for triage."""
    grader = task.grader
    resources = [resource.path for resource in task.resources.verifier][:4]
    if isinstance(grader, ScriptGrader):
        return (
            f"script argv={list(grader.argv[:3])} cwd={grader.cwd} placement={grader.placement.kind} tests={resources}"
        )
    if isinstance(grader, VerifyitGrader):
        return (
            f"verifyit {grader.mode} placement={grader.placement.kind if grader.placement else None} tests={resources}"
        )
    return grader.kind


def _trim(text: str) -> str:
    return text if len(text) <= DETAIL_CHARS else text[: DETAIL_CHARS - 3] + "..."


def _fail_detail(contract: PromptContract) -> str:
    unnamed = ", ".join(f"{item.value} [{item.kind.value} from {item.origin}]" for item in contract.missing)
    return _trim(f"unnamed outputs: {unnamed}")


def repair_hint(result: SourceResult) -> str:
    """The repair this source's failures call for, from the extracted requirement kinds."""
    paths, markers = [], []
    for failure in result.failures:
        for fragment in failure.detail.removeprefix("unnamed outputs: ").split(", "):
            value, _, kind = fragment.partition(" [")
            (paths if kind.startswith("workspace_path") else markers).append(value)
    steps = []
    if paths:
        steps.append(
            "name each output path in the prompt or a mounted instruction: " + ", ".join(sorted(set(paths))[:5])
        )
    if markers:
        steps.append("state the declared answer format or keys: " + ", ".join(sorted(set(markers))[:5]))
    return "; ".join(steps) or "re-read the grader contract against the prompt"


def _example(result: SourceResult, attribute: str) -> str:
    rows = getattr(result, attribute)[:MAX_EXAMPLES]
    return " <br> ".join(f"`{row.task_id}`: {row.detail}" for row in rows) or "—"


def dump_programs(sources: list[CatalogRow]) -> None:
    """Print one row's task text and grader programs so path extraction can be calibrated."""
    for source in sources:
        source_id, uri = source.source_id, source.uri
        if uri is None:
            continue
        with StoragePath(uri).open("rb") as handle:
            reader = pq.ParquetFile(handle)
            if "task_json" not in reader.schema_arrow.names:
                raw = next(reader.iter_batches(batch_size=1)).to_pylist()[0]
                print(f"=== {source_id} legacy payload", flush=True)
                print(json.dumps(raw, indent=1, default=str)[:3000], flush=True)
                continue
            batch = next(reader.iter_batches(batch_size=1, columns=["task_json"]))
            task = TaskSpec.model_validate_json(batch.to_pydict()["task_json"][0])
        print(f"=== {source_id} task={task.id} {_grader_summary(task)}", flush=True)
        print("--- prompt:", flush=True)
        print(task.context.model_dump_json()[:1500], flush=True)
        for verifier_file in task.resources.verifier:
            text = _program_text(verifier_file)
            if text:
                print(f"--- resource {verifier_file.path}:", flush=True)
                print(text[:2500], flush=True)
                for line in text.splitlines():
                    if DYNAMIC_READ.search(line) or DYNAMIC_PATH.search(line):
                        print(f"    DYNAMIC-LINE {line.strip()[:300]}", flush=True)


def _program_text(verifier_file) -> str:
    return readable_text(resource_bytes(verifier_file), 200_000)


def hitlist_markdown(results: list[SourceResult], rows_per_source: int, generated: str) -> str:
    """Render the report the manager reads: every hit, its evidence, and its repair."""
    totals = Counter(result.status for result in results)
    checked = sum(result.rows_checked for result in results)
    failed_rows = sum(result.failed_rows for result in results)
    undecided_rows = sum(result.undecided_rows for result in results)
    top_level = sum(1 for result in results if result.parent_source_id is None)
    lines = [
        "# Prompt output-contract backfill — Available Atlas sources",
        "",
        f"Generated {generated} by the in-region `prompt-contract` stage over the live Atlas catalog.",
        "",
        "## Totals",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| sources | {len(results)} ({top_level} top-level) |",
        f"| sources passing | {totals['pass']} |",
        f"| sources failing | {totals['fail']} |",
        f"| sources undecided (QC) | {totals['unknown']} |",
        f"| sources without a task payload | {totals['no_payload']} |",
        f"| sources with a legacy schema | {totals['legacy']} |",
        f"| sources with an oversized row group | {totals['oversized']} |",
        f"| sources unreadable | {totals['unreadable']} |",
        f"| rows checked | {checked} (up to {rows_per_source} per source) |",
        f"| rows failing | {failed_rows} |",
        f"| rows undecided | {undecided_rows} |",
        "",
        "A failing source goes to Pending for repair; it is never Excluded for this check.",
        "An undecided source is routed to the QC rubric item: " f'"{QC_CRITERION}"',
        "",
    ]
    for status, title in (
        ("fail", "Failing sources (Pending + repair)"),
        ("unknown", "Undecided sources (QC rubric)"),
        ("legacy", "Sources with a legacy payload schema"),
        ("oversized", "Sources whose row group exceeds the scan budget"),
        ("unreadable", "Unreadable payloads"),
        ("no_payload", "Sources without a task payload"),
    ):
        selected = [result for result in results if result.status == status]
        lines.extend([f"## {title}", ""])
        if not selected:
            lines.extend(["None.", ""])
            continue
        if status in {"fail", "unknown"}:
            lines.extend(
                ["| source | rows | failing | undecided | evidence | repair |", "| --- | --- | --- | --- | --- | --- |"]
            )
            for result in selected:
                lines.append(
                    f"| `{result.source_id}` | {result.rows_checked}/{result.declared_count} | {result.failed_rows} "
                    f"| {result.undecided_rows} | {_example(result, 'failures' if status == 'fail' else 'undecided')} "
                    f"| {repair_hint(result)} |"
                )
        elif status in {"legacy", "oversized", "unreadable"}:
            lines.extend(["| source | rows | error |", "| --- | --- | --- |"])
            lines.extend(f"| `{result.source_id}` | {result.rows_checked} | {result.error} |" for result in selected)
        else:
            lines.extend(["| source | declared tasks |", "| --- | --- |"])
            lines.extend(f"| `{result.source_id}` | {result.declared_count} |" for result in selected)
        lines.append("")
    return "\n".join(lines)


def scan(
    sources: list[CatalogRow], rows_per_source: int, workers: int, *, compact: bool, probe: bool
) -> list[SourceResult]:
    """Check every source concurrently, printing progress and any requested per-source evidence."""
    results: list[SourceResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(lambda source: check_source(source, rows_per_source), sources)):
            results.append(result)
            if compact or probe or index % 5 == 0:
                print(
                    f"[{index + 1}/{len(sources)}] {result.source_id}: {result.status} "
                    f"rows={result.rows_checked} fail={result.failed_rows} unknown={result.undecided_rows} "
                    f"error={result.error} groups={result.row_groups} bytes={result.decoded_bytes} "
                    f"rss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}",
                    flush=True,
                )
                if probe:
                    for row in result.failures:
                        print(f"    FAIL {row.task_id}: {row.detail}", flush=True)
                    for row in result.undecided:
                        print(f"    UNKNOWN {row.task_id}: {row.detail}", flush=True)
    return results


def build_report(results: list[SourceResult], rows_per_source: int, generated: str, seconds: float) -> dict:
    """Assemble the immutable report: totals, per-source evidence, and the rendered hit list."""
    totals = Counter(result.status for result in results)
    return {
        "revision": REPORT_REVISION,
        "generated_at": generated,
        "check": PROMPT_CONTRACT_CHECK,
        "rows_per_source": rows_per_source,
        "seconds": round(seconds, 1),
        "totals": {
            "sources": len(results),
            "pass": totals["pass"],
            "fail": totals["fail"],
            "unknown": totals["unknown"],
            "no_payload": totals["no_payload"],
            "legacy": totals["legacy"],
            "oversized": totals["oversized"],
            "unreadable": totals["unreadable"],
            "rows_checked": sum(result.rows_checked for result in results),
            "rows_fail": sum(result.failed_rows for result in results),
            "rows_unknown": sum(result.undecided_rows for result in results),
        },
        "sources": [result.to_dict() for result in results],
        "hitlist_markdown": hitlist_markdown(results, rows_per_source, generated),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, help="JSON file of catalog rows staged with --include")
    parser.add_argument("--report-uri", default=REPORT_URI)
    parser.add_argument("--rows-per-source", type=int, default=DEFAULT_ROWS_PER_SOURCE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit-sources", type=int, default=0, help="Probe mode: check the first N sources only")
    parser.add_argument("--compact", action="store_true", help="Print only per-source one-line results")
    parser.add_argument(
        "--probe", action="store_true", help="Print each source's example failures and undecided reasons"
    )
    parser.add_argument("--dump-programs", action="store_true", help="Print the first row's grader text for calibration")
    arguments = parser.parse_args()

    sources = read_sources(arguments.sources)
    if arguments.limit_sources:
        sources = sources[: arguments.limit_sources]
    started = time.monotonic()
    results = scan(
        sources, arguments.rows_per_source, arguments.workers, compact=arguments.compact, probe=arguments.probe
    )
    if arguments.dump_programs:
        dump_programs(sources)
    report = build_report(
        results, arguments.rows_per_source, datetime.now(UTC).isoformat(timespec="seconds"), time.monotonic() - started
    )
    payload = json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True).encode()
    StoragePath(arguments.report_uri).write_bytes(payload)
    print(f"Wrote {arguments.report_uri} ({len(payload)} bytes, {report['seconds']}s)", flush=True)
    print("=== HITLIST MARKDOWN START ===", flush=True)
    print(report["hitlist_markdown"], flush=True)
    print("=== HITLIST MARKDOWN END ===", flush=True)


if __name__ == "__main__":
    main()
