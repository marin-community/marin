# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair missing pytest submission imports from pinned TaskSpecs and empty-control evidence."""

import argparse
import asyncio
import hashlib
import json
import math
import shutil
from collections import Counter
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from typing import TypedDict

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Base64Bytes, BaseModel, ConfigDict, Field, TypeAdapter
from rigging.filesystem.buckets import filesystem_for
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig

from taskcompendium.grading_result import INFRASTRUCTURE_OUTCOMES, GradeResult, Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec
from taskcompendium.pipeline.controls import FILE_SUBMISSION_MESSAGE
from taskcompendium.pipeline.pytest_missing_submission_import import (
    ImportFinding,
    ImportFindingKind,
    apply_repair,
    detect_pytest_missing_submission_import,
    propose_repair,
    verify_repair,
)
from taskcompendium.pipeline.repair_records import RepairReceipt, RepairStatus

DEFAULT_MAX_CASES = 64
DEFAULT_MEMORY_MB = 2048
DEFAULT_ROW_TIMEOUT = 180

_VERIFIED_SCHEMA = pa.schema([("path", pa.string()), ("task_spec", pa.string()), ("task_sha256", pa.string())])


class ReviewedRepair(BaseModel):
    """Optional reviewed import target and conforming workspace files, keyed by task ID."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    replacement_module: str | None = None
    correct_files: dict[str, Base64Bytes] = Field(default_factory=dict)

    def submission(self, task: TaskSpec) -> GradingAttempt | None:
        if not self.correct_files:
            return None
        for path in self.correct_files:
            file = PurePosixPath(path)
            if not file.is_relative_to("/app") or file == PurePosixPath("/app") or ".." in file.parts:
                raise ValueError("Correct-control files must be absolute paths below /app")
        return GradingAttempt(
            ConversationTrace(events=(*task.context.events, FILE_SUBMISSION_MESSAGE)), dict(self.correct_files)
        )


def _read_cases(path: Path) -> dict[str, GradeResult]:
    cases = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") != Outcome.INVALID_TASK or not isinstance(error := row.get("error"), str):
            continue
        task_id = row["task_id"]
        if not isinstance(task_id, str) or not task_id or task_id in cases:
            raise ValueError(f"Invalid or duplicate case ID: {task_id!r}")
        cases[task_id] = GradeResult(Outcome.INVALID_TASK, None, error)
    return cases


def _source_tasks(uri: str, sha256: str, wanted: set[str]) -> dict[str, TaskSpec]:
    fs, path = filesystem_for(uri)
    found = {}
    with TemporaryFile() as staged, fs.open(path, "rb") as source:
        shutil.copyfileobj(source, staged)
        staged.seek(0)
        if hashlib.file_digest(staged, "sha256").hexdigest() != sha256:
            raise ValueError("Source Parquet does not match its expected SHA-256")
        staged.seek(0)
        for batch in pq.ParquetFile(staged).iter_batches(batch_size=128, columns=["task_spec"]):
            for raw in batch["task_spec"].to_pylist():
                document = json.loads(raw)
                task_id = document["id"]
                if task_id not in wanted:
                    continue
                if task_id in found:
                    raise ValueError(f"Duplicate task ID in source: {task_id}")
                found[task_id] = TaskSpec.model_validate(document)
    if missing := wanted - found.keys():
        raise ValueError(f"{len(missing)} requested task IDs are absent from this source")
    return found


def _grade_summary(grade: GradeResult | None) -> dict | None:
    if grade is None:
        return None
    detail = grade.detail or {}
    return {"status": grade.status, "reward": grade.reward, "reason": detail.get("reason"), "tests": detail.get("total")}


@dataclass(frozen=True)
class PytestRepairResult:
    disposition: str
    candidate_sha256: str | None = None
    controls: dict[str, dict | None] | None = None
    receipt: RepairReceipt | None = None
    task: TaskSpec | None = None


async def repair_missing_import(
    task: TaskSpec,
    finding: ImportFinding,
    options: ReviewedRepair,
    *,
    machines: ShellboxContext | None,
    memory_mb: int,
    row_timeout: float,
) -> PytestRepairResult:
    """Plan or qualify a single detected row; serialization belongs to its caller."""
    pinned = finding.record
    if pinned is None:
        raise ValueError("Repair requires an attributed finding")
    if finding.kind == ImportFindingKind.TEST_IMPORT_MISMATCH and options.replacement_module is None:
        return PytestRepairResult("needs_reviewed_import")
    try:
        repair = propose_repair(task, finding, options.replacement_module)
        candidate = apply_repair(task, repair)
    except (ValueError, SyntaxError) as error:
        receipt = RepairReceipt(finding=pinned, status=RepairStatus.UNSUPPORTED, reason=type(error).__name__)
        return PytestRepairResult("unsupported_repair", receipt=receipt)
    candidate_sha256 = canonical_sha256(candidate.model_dump(mode="json"))
    if machines is None:
        return PytestRepairResult("planned", candidate_sha256)
    submission = options.submission(task)
    try:
        async with asyncio.timeout(row_timeout):
            result = await verify_repair(task, candidate, submission, machines, memory_mb)
    except (TimeoutError, RuntimeError, OSError) as error:
        receipt = RepairReceipt(finding=pinned, status=RepairStatus.INFRASTRUCTURE_ERROR, reason=type(error).__name__)
        return PytestRepairResult("execution_error", candidate_sha256, receipt=receipt)

    grades = {
        "original_empty": result.original_empty,
        "original_correct": result.original_correct,
        "repaired_empty": result.repaired_empty,
        "repaired_correct": result.repaired_correct,
    }
    controls = {name: _grade_summary(grade) for name, grade in grades.items()}
    verified = None
    if any(grade and grade.status in INFRASTRUCTURE_OUTCOMES for grade in grades.values()):
        disposition, status = "execution_error", RepairStatus.INFRASTRUCTURE_ERROR
    elif detect_pytest_missing_submission_import(task, result.original_empty) != finding:
        disposition, status = "baseline_changed", RepairStatus.CONTROLS_FAILED
    elif result.verified_task is not None:
        disposition, status = "verified", RepairStatus.VERIFIED
        verified = result.verified_task
    elif submission is None and (result.repaired_empty.status, result.repaired_empty.reward) == (Outcome.GRADED, 0.0):
        return PytestRepairResult("needs_correct_control", candidate_sha256, controls)
    else:
        disposition, status = "controls_failed", RepairStatus.CONTROLS_FAILED
    receipt = RepairReceipt(
        finding=pinned,
        status=status,
        reason=disposition,
        output_sha256=candidate_sha256 if verified is not None else None,
        evidence_sha256=canonical_sha256(controls),
    )
    return PytestRepairResult(disposition, candidate_sha256, controls, receipt, verified)


async def repair_missing_import_rows(
    tasks: Mapping[str, TaskSpec],
    cases: Mapping[str, GradeResult],
    review: Mapping[str, ReviewedRepair],
    *,
    machines: ShellboxContext | None,
    memory_mb: int,
    row_timeout: float,
) -> AsyncIterator[tuple[dict, TaskSpec | None]]:
    """Yield one audit record and at most one verified TaskSpec per requested case."""
    for task_id, empty in cases.items():
        task = tasks[task_id]
        finding = detect_pytest_missing_submission_import(task, empty)
        pinned = finding.record if finding is not None else None
        audit: dict[str, object] = {
            "task_id": task_id,
            "source_row": task.source.row,
            "input_sha256": pinned.input_sha256 if pinned else canonical_sha256(task.model_dump(mode="json")),
        }
        if finding is None or pinned is None:
            yield {**audit, "status": "unattributed"}, None
            continue
        result = await repair_missing_import(
            task,
            finding,
            review.get(task_id, ReviewedRepair()),
            machines=machines,
            memory_mb=memory_mb,
            row_timeout=row_timeout,
        )
        audit.update(
            finding=pinned.model_dump(mode="json"),
            missing_modules=finding.missing_modules,
            prompt_modules=finding.prompt_modules,
            status=result.disposition,
        )
        if result.candidate_sha256 is not None:
            audit["candidate_sha256"] = result.candidate_sha256
        if result.controls is not None:
            audit["controls"] = result.controls
        if result.receipt is not None:
            audit["receipt"] = result.receipt.model_dump(mode="json")
        yield audit, result.task


class PytestRepairSummary(TypedDict):
    source: str
    source_sha256: str
    cases: int
    counts: dict[str, int]


async def run_pytest_missing_import_repair(
    *,
    source: str,
    source_sha256: str,
    cases_path: Path,
    output: Path,
    review: Mapping[str, ReviewedRepair] | None = None,
    machines: ShellboxContext | None = None,
    max_cases: int = DEFAULT_MAX_CASES,
    memory_mb: int = DEFAULT_MEMORY_MB,
    row_timeout: float = DEFAULT_ROW_TIMEOUT,
) -> PytestRepairSummary:
    """Stage repair artifacts from pinned inputs; callers own any entered Shellbox context."""
    if max_cases < 1 or memory_mb < 1 or not math.isfinite(row_timeout) or row_timeout <= 0:
        raise ValueError("Resource bounds must be finite and positive")
    cases = _read_cases(cases_path)
    if not cases:
        raise ValueError("No missing-import cases in the supplied empty-control report")
    if len(cases) > max_cases:
        raise ValueError(f"Found {len(cases)} cases, exceeds max_cases={max_cases}")
    review = review or {}
    if review.keys() - cases.keys():
        raise ValueError("Review entries must name tasks in the supplied cases")
    tasks = _source_tasks(source, source_sha256, set(cases))
    output.mkdir(parents=True, exist_ok=False)
    counts: Counter[str] = Counter()
    verified_rows = []
    with (output / "repair-audit.jsonl").open("x") as ledger:
        async for record, verified in repair_missing_import_rows(
            tasks, cases, review, machines=machines, memory_mb=memory_mb, row_timeout=row_timeout
        ):
            counts[record["status"]] += 1
            ledger.write(json.dumps(record) + "\n")
            ledger.flush()
            if verified is not None:
                verified_rows.append(
                    {
                        "path": verified.id,
                        "task_spec": verified.model_dump_json(),
                        "task_sha256": record["receipt"]["output_sha256"],
                    }
                )
    pq.write_table(pa.Table.from_pylist(verified_rows, schema=_VERIFIED_SCHEMA), output / "verified-tasks.parquet")
    summary = PytestRepairSummary(source=source, source_sha256=source_sha256, cases=len(cases), counts=dict(counts))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


async def _run_cli(args: argparse.Namespace) -> None:
    review = TypeAdapter(dict[str, ReviewedRepair]).validate_json(args.review.read_text()) if args.review else None
    deployment = ShellboxConfig.model_validate_json(args.deployment.read_text()) if args.deployment else None
    async with AsyncExitStack() as stack:
        machines = await stack.enter_async_context(deployment.context()) if deployment else None
        summary = await run_pytest_missing_import_repair(
            source=args.source,
            source_sha256=args.source_sha256,
            cases_path=args.cases,
            output=args.output,
            review=review,
            machines=machines,
            max_cases=args.max_cases,
            memory_mb=args.memory_mb,
            row_timeout=args.row_timeout,
        )
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Pinned TaskSpec Parquet (local path or object URI).")
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument(
        "--cases", type=Path, required=True, help="JSONL of task_id, status and error from empty controls."
    )
    parser.add_argument("--review", type=Path, help="JSON object keyed by task ID; values are ReviewedRepair objects.")
    parser.add_argument("--deployment", type=Path, help="Shellbox deployment JSON. Omit for a report-only plan.")
    parser.add_argument(
        "--output", type=Path, required=True, help="New local staging directory; no release is published."
    )
    parser.add_argument("--max-cases", type=int, default=DEFAULT_MAX_CASES)
    parser.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    parser.add_argument("--row-timeout", type=float, default=DEFAULT_ROW_TIMEOUT)
    asyncio.run(_run_cli(parser.parse_args()))


if __name__ == "__main__":
    main()
