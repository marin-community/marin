# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pre-measure the multiturnchat improve population's empty-reply judge verdicts.

The improve's claimed-row control scope runs the empty (noop) arm on every kept row of
the candidate release (DESIGN section 2.6): for these judge-graded tasks the empty reply
reaches the remote judge (``empty_output=grade``) and must score 0 — a positive score
is a vacuous-rubric DEFECT (``CONTROL_FAILED_ON_CLAIMED_ROW``, Lane A). PR #12505's own
measurement found a residual (1 of 39 random kept rows scored 1 on an empty reply, in
two independent runs), so the improve would stop mid-execution on those rows unless they
are ruled out first.

The coordinator ruling (2026-12-01, option a): pre-measure the full kept population's
empty-reply verdicts with the repair's judge settings, in two independent runs, and rule
out every row that scores >0 on an empty reply in EITHER run — in the same ruling as the
80 typed rows, with the receipts as evidence. This module is that pre-measurement, run
exactly twice (``--run 1``, ``--run 2``) before the ruling lands; it refuses once the
ruled-exclusion document carries this source's entries.

The kept population derives from the two pins: the served rows already carry the
repair's output shape, but their criteria were rewritten to the single conjunction
criterion, so the ruled-out rows classify through the ARCHIVE rows (the current
converter's typed rejections) joined to served positions by each served row's
``source.row`` back-reference. Each kept row then runs the production control path
itself — ``run_controls`` with the connection the improve's claimed-row controls resolve
(``served_judge``) — over the candidate's bytes (the served spec with the judge context
limit patched to the candidate's 150,000 characters), so the measurement cannot drift
from what the improve will run.
"""

import argparse
import logging
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.models import Controls, ImportRejection
from taskcompendium.pipeline.sources import row_locator
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import EmptyOutputPolicy, JudgeSpec

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.datasets.tasktrove.multiturn_judge import multiturn_checklist_task
from experiments.post_training.task_curation.difficulty_config import TOGETHER_API_KEY_ENV
from experiments.post_training.task_curation.ingest_stages.backend import served_judge
from experiments.post_training.task_curation.ingest_stages.converter_binding import TASK_SPEC_COLUMN
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions

logger = logging.getLogger(__name__)

SOURCE_ID = "TaskTrove:laion__nemotron-gym-instruction-following-multiturnchat-v4"
ARCHIVE_REPOSITORY = (
    "open-athena/task-trove-laion-nemotron-gym-instruction-following-multiturnch-4204a7e6-taskcompendium-20261112"
)
ARCHIVE_REVISION = "fa863430ce6894ee333ddf5505ee87878a69fdbe"
ARCHIVE_PATH = "tasks.parquet"
SERVED_REPOSITORY = (
    "open-athena/task-trove-laion-nemotron-gym-instruc-bc32107b-retained-df26ef1af7527db4d28eb27aaf6e256f91124cd2"
)
SERVED_REVISION = "8326df449788f1938bdb3e88fc5b570ac75787d7"
SERVED_PATH = "tasks.parquet"

SERVED_CONTEXT_CHAR_LIMIT = 60_000
"""The served pin's judge context limit; the pin-fidelity guard expects it on every row."""
CANDIDATE_CONTEXT_CHAR_LIMIT = 150_000
"""The candidate release's judge context limit; the only change to the served bytes."""

EXPECTED_ARCHIVE_ROWS = 1982
EXPECTED_SERVED_ROWS = 1981
ARCHIVE_CLASSIFICATION_COUNTS = {"ok": 1901, "deterministic_variant": 54, "no_positive_criterion": 27}
"""The ruling's archive classification (measured 2026-12-01); the derivation refuses on drift."""
RULED_SERVED_COUNTS = {"deterministic_variant": 53, "no_positive_criterion": 27}
"""The ruled rows in served space: archive position 1098 is gated but was never served."""
EXPECTED_KEPT_ROWS = 1901

INFRA_REDRIVE_ATTEMPTS = 5
"""How many times a row whose judge reply could not be parsed is re-driven.

The PR's own measurement saw the substitute judge return no parseable SCORE on 8-9% of
calls; those surface as INFRA_ERROR in the control path and never count as task
verdicts. Every kept row must reach a real verdict (the ruling's union is over
verdicts), so the run re-drives them and records a row still missing one after the
bound as ``missing``, refusing the run.
"""
DEFAULT_PARALLEL = 8
"""Concurrent judge calls; the per-row control path is unchanged by concurrency."""


@dataclass(frozen=True)
class DerivedPopulation:
    """The candidate's population split, in the served pin's positional space."""

    kept: tuple[tuple[str, TaskSpec], ...]
    """(served locator, candidate spec): the rows the improve will claim and control."""

    ruled: tuple[tuple[str, str], ...]
    """(served locator, rejection reason): the 80 typed rows, dropped at the candidate."""


def archive_classifications(serialized_rows: list[str]) -> dict[str, str]:
    """Classify every archive row through the current repair.

    The served rows' criteria were rewritten to the conjunction form, so the typed
    rejections only surface on the archive rows the repair consumes. Returns each
    archive locator's reason: ``ok`` or the rejection's name.
    """
    classifications: dict[str, str] = {}
    for index, serialized in enumerate(serialized_rows):
        result = multiturn_checklist_task(TaskSpec.model_validate_json(serialized))
        reason = "ok" if not isinstance(result, ImportRejection) else result.reason
        classifications[row_locator(ARCHIVE_PATH, index)] = reason
    return classifications


def patch_context_limit(task: TaskSpec, limit: int) -> TaskSpec:
    """Re-declare the task's judge context limit.

    ``model_copy`` skips the grader's own validator, so the patched parameters are
    re-validated through ``verifyit_spec`` — anything but a legal judge table refuses
    here rather than at grading time.
    """
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or grader.mode != "judge":
        raise ValueError(f"task {task.id} does not declare a judge grader; the served pin moved")
    parameters = {**grader.parameters, "context_char_limit": limit}
    patched = task.model_copy(update={"grader": grader.model_copy(update={"parameters": parameters})})
    verifyit_spec(patched.grader)
    return patched


def kept_spec(spec: TaskSpec) -> TaskSpec:
    """One served row's candidate bytes: the judge context limit at the candidate's setting.

    The guards refuse a served pin that moved off the measured shape — a context limit
    other than the recorded 60,000, an empty-reply policy that no longer reaches the
    judge (the empty arm would score 0 locally and measure nothing), or a criterion
    list other than the single conjunction criterion (one judge call per row).
    """
    grader = spec.grader
    if not isinstance(grader, VerifyitGrader) or grader.mode != "judge":
        raise ValueError(f"served task {spec.id} does not declare a judge grader; the served pin moved")
    observed = grader.parameters.get("context_char_limit")
    if observed != SERVED_CONTEXT_CHAR_LIMIT:
        raise ValueError(
            f"served task {spec.id} carries context_char_limit={observed}, expected "
            f"{SERVED_CONTEXT_CHAR_LIMIT}: the served pin moved; re-pin the pre-measurement"
        )
    patched = patch_context_limit(spec, CANDIDATE_CONTEXT_CHAR_LIMIT)
    verifier = verifyit_spec(patched.grader)
    if not isinstance(verifier, JudgeSpec) or verifier.empty_output is not EmptyOutputPolicy.GRADE:
        raise ValueError(
            f"served task {spec.id} no longer grades empty replies through the judge; "
            "the empty arm would never reach a verdict"
        )
    if len(verifier.criteria) != 1:
        raise ValueError(
            f"served task {spec.id} carries {len(verifier.criteria)} checklist criteria, expected the "
            "single conjunction criterion: the served pin moved; re-pin the pre-measurement"
        )
    return patched


def derive_population(served_rows: list[tuple[str, TaskSpec]], classifications: dict[str, str]) -> DerivedPopulation:
    """Split the served rows into the candidate's kept and ruled populations.

    The join runs through each served row's ``source.row`` back-reference (the archive
    locator it converted from): a served row whose archive row the current repair
    rejects is ruled out — the candidate drops it — while every other row is kept at
    the candidate's bytes. The served locator space (this parquet's positions) and the
    archive locator space (``source.row`` values) share a string format while naming
    different rows; the derivation keeps them separate and never matches ruled locators
    against the population's stamps.
    """
    kept: list[tuple[str, TaskSpec]] = []
    ruled: list[tuple[str, str]] = []
    claimed: set[str] = set()
    for served_locator, spec in served_rows:
        archive_locator = spec.source.row
        if archive_locator in claimed:
            raise ValueError(f"two served rows claim the archive row {archive_locator}")
        claimed.add(archive_locator)
        reason = classifications.get(archive_locator)
        if reason is None:
            raise ValueError(
                f"served row {served_locator} references archive row {archive_locator} the classification does not cover"
            )
        if reason == "ok":
            kept.append((served_locator, kept_spec(spec)))
        else:
            ruled.append((served_locator, reason))
    return DerivedPopulation(kept=tuple(kept), ruled=tuple(ruled))


def require_counts(observed: Counter[str], expected: dict[str, int], what: str) -> None:
    """Refuse a derivation whose counts drifted from the ruling's measurement."""
    if observed != Counter(expected):
        raise ValueError(
            f"{what}: observed {dict(sorted(observed.items()))}, expected {expected}; the pins or the "
            "converter moved — re-derive the population before measuring"
        )


def empty_verdict(locator: str, task: TaskSpec, connection: JudgeConnection) -> dict[str, Any]:
    """One row's empty-reply verdict through the production control path.

    The call is exactly what the improve's claimed-row controls run for a no-oracle
    judge task: ``run_controls`` with the served connection, the empty submission
    reaching the remote judge. A DEFECT is a row the ruling must carry; an
    INFRA_ERROR never counts as a verdict.
    """
    report = run_controls(task, controls=Controls(), machines=None, judge_connection=connection)
    checks = report.checks
    if len(checks) != 1 or checks[0].check != "empty":
        raise ValueError(f"expected exactly the empty control for {locator}, got {[check.check for check in checks]}")
    check = checks[0]
    return {"locator": locator, "task_id": task.id, "status": check.status.value, "detail": check.detail}


def empty_verdict_with_redrive(locator: str, task: TaskSpec, connection: JudgeConnection) -> dict[str, Any]:
    """One row's verdict, re-driving judge-reply parse failures to a real verdict."""
    for attempt in range(1, INFRA_REDRIVE_ATTEMPTS + 1):
        verdict = empty_verdict(locator, task, connection)
        if verdict["status"] != "infra_error":
            return {**verdict, "redrives": attempt - 1}
    return {
        "locator": locator,
        "task_id": task.id,
        "status": "missing",
        "detail": f"no judge verdict after {INFRA_REDRIVE_ATTEMPTS} attempts",
        "redrives": INFRA_REDRIVE_ATTEMPTS - 1,
    }


def empty_verdicts(
    tasks: list[tuple[str, TaskSpec]], connection: JudgeConnection, *, run: int, parallel: int
) -> dict[str, Any]:
    """Grade every kept row's empty reply, in population order, recording every outcome."""

    def measure(row: tuple[str, TaskSpec]) -> dict[str, Any]:
        locator, task = row
        return empty_verdict_with_redrive(locator, task, connection)

    outcomes: list[dict[str, Any]] = []
    defects = 0
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        for index, verdict in enumerate(pool.map(measure, tasks), 1):
            verdict["run"] = run
            outcomes.append(verdict)
            if verdict["status"] == "defect":
                defects += 1
                logger.warning("EMPTY-RUN-%d DEFECT %s %s", run, verdict["locator"], verdict["task_id"])
            if index % 100 == 0 or index == len(tasks):
                logger.info("EMPTY-RUN-%d progress: %d/%d rows, %d defects", run, index, len(tasks), defects)
    return {
        "outcomes": outcomes,
        "defects": [outcome for outcome in outcomes if outcome["status"] == "defect"],
    }


def load_population() -> tuple[DerivedPopulation, dict[str, int]]:
    """The candidate's population split and the observed archive classification counts.

    The reads are pinned by revision; any drift from the ruling's measured counts
    refuses here, before a single judge call is spent. The ruled-document guard keeps
    this a pre-measurement: once the ruling lands this source's entries, the module
    refuses rather than produce evidence the ruling no longer reads.
    """
    if load_ruled_exclusions(SOURCE_ID):
        raise ValueError(
            f"the ruled document already carries {SOURCE_ID} entries: this pre-measurement "
            "predates the ruling it feeds; do not run it after the ruling lands"
        )
    archive_local = hf_hub_download(ARCHIVE_REPOSITORY, ARCHIVE_PATH, repo_type="dataset", revision=ARCHIVE_REVISION)
    archive_rows = pq.read_table(archive_local).to_pylist()
    if len(archive_rows) != EXPECTED_ARCHIVE_ROWS:
        raise ValueError(
            f"the archive pin carries {len(archive_rows)} rows, expected {EXPECTED_ARCHIVE_ROWS}: "
            "the pin moved; re-pin the pre-measurement before running it"
        )
    classifications = archive_classifications([row[TASK_SPEC_COLUMN] for row in archive_rows])
    require_counts(
        Counter(classifications.values()),
        ARCHIVE_CLASSIFICATION_COUNTS,
        "the archive classification drifted from the ruling's measurement",
    )
    served_local = hf_hub_download(SERVED_REPOSITORY, SERVED_PATH, repo_type="dataset", revision=SERVED_REVISION)
    served_rows = pq.read_table(served_local).to_pylist()
    if len(served_rows) != EXPECTED_SERVED_ROWS:
        raise ValueError(
            f"the served pin carries {len(served_rows)} rows, expected {EXPECTED_SERVED_ROWS}: "
            "the pin moved; re-pin the pre-measurement before running it"
        )
    served = [
        (row_locator(SERVED_PATH, index), TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN]))
        for index, row in enumerate(served_rows)
    ]
    derivation = derive_population(served, classifications)
    require_counts(
        Counter(reason for _, reason in derivation.ruled),
        RULED_SERVED_COUNTS,
        "the served ruled-out split drifted from the ruling's measurement",
    )
    if len(derivation.kept) != EXPECTED_KEPT_ROWS:
        raise ValueError(
            f"the derived kept population is {len(derivation.kept)} rows, expected {EXPECTED_KEPT_ROWS}: "
            "the pins or the converter moved; re-derive before measuring"
        )
    return derivation, dict(sorted(Counter(classifications.values()).items()))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True, help="the independent run's index (1 or 2)")
    parser.add_argument(
        "--output",
        required=True,
        help="the sealed receipt's output path (a gs://, s3:// or mirror:// storage URI, never local)",
    )
    parser.add_argument(
        "--parallel", type=int, default=DEFAULT_PARALLEL, help="concurrent judge calls over the population"
    )
    args = parser.parse_args(argv)
    if args.run not in (1, 2):
        raise ValueError("the pre-measurement runs exactly two independent runs: --run 1 or --run 2")
    if args.parallel < 1:
        raise ValueError("--parallel must be at least 1")
    output = StoragePath(args.output)
    if output.scheme is None:
        # A bare local path means a storage URI was mangled (argparse's Path collapsed
        # ``s3://`` to a local ``s3:/`` once): receipts are durable evidence, so the
        # run refuses to seal one on a workstation disk.
        raise ValueError(f"--output must be a gs://, s3:// or mirror:// storage URI, not the local path {args.output!r}")
    configure_coreweave_s3()
    key = get_secret(TOGETHER_API_KEY_ENV)
    if not key:
        raise ValueError(f"missing {TOGETHER_API_KEY_ENV}: source ~/Documents/secrets.env before the pre-measurement")
    derivation, archive_counts = load_population()
    kept_rows = list(derivation.kept)
    tasks = [task for _, task in kept_rows]
    connection = served_judge(tasks)
    if connection is None:
        raise ValueError("the kept population grades with no judge: the served pin moved")
    ruled_counts = dict(sorted(Counter(reason for _, reason in derivation.ruled).items()))
    logger.info("run %d: measuring %d kept rows", args.run, len(tasks))
    receipt = {
        "source_id": SOURCE_ID,
        "measurement": "multiturnchat-empty-arm-pre-measurement",
        "run": args.run,
        "population": {
            "served_repository": SERVED_REPOSITORY,
            "served_revision": SERVED_REVISION,
            "served_rows": EXPECTED_SERVED_ROWS,
            "archive_repository": ARCHIVE_REPOSITORY,
            "archive_revision": ARCHIVE_REVISION,
            "archive_rows": EXPECTED_ARCHIVE_ROWS,
            "archive_classification_counts": archive_counts,
            "ruled_reason_counts": ruled_counts,
            "kept_rows": len(tasks),
            "served_context_char_limit": SERVED_CONTEXT_CHAR_LIMIT,
            "candidate_context_char_limit": CANDIDATE_CONTEXT_CHAR_LIMIT,
        },
        "ruled_rows": [{"locator": locator, "reason": reason} for locator, reason in derivation.ruled],
        "judge": {
            "base_url": connection.base_url,
            "default_model": connection.default_model,
            "model_routes": dict(connection.model_routes),
        },
        "settings": {"parallel": args.parallel, "infra_redrive_attempts": INFRA_REDRIVE_ATTEMPTS},
    }
    verdicts = empty_verdicts(kept_rows, connection, run=args.run, parallel=args.parallel)
    receipt = {**receipt, **verdicts}
    reference = seal_manifest(receipt, str(output))
    logger.info("run %d receipt sealed at %s (sha256 %s)", args.run, reference.uri, reference.sha256)
    defects = verdicts["defects"]
    incomplete = [row for row in verdicts["outcomes"] if row["status"] not in {"pass", "defect"}]
    logger.info(
        "run %d complete: %d/%d rows scored >0 on the empty reply",
        args.run,
        len(defects),
        len(tasks),
    )
    if incomplete:
        logger.error(
            "%d rows reached no verdict (%s); the run is incomplete — re-drive it rather than "
            "aggregating a partial population",
            len(incomplete),
            sorted({row["status"] for row in incomplete}),
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
