# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 6: runtime_check (no-op + oracle controls at concurrency + mandatory LLM triage)."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Protocol
from uuid import UUID

from finestore.rl.status_taxonomy import ExclusionReason
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    ControlMode,
    ExecutionMode,
    InfraActionItem,
    PrerequisiteMissingError,
    RLSource,
    SourceInfraBlock,
    SourceLock,
    StageName,
    StageReceipt,
    TaskSpec,
    TriageClassification,
    seeded_sample,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

RUNTIME_LEASE_TTL = 1800
DEFAULT_CONCURRENCY = 16
DEFAULT_CONTROL_SAMPLE_SIZE = 32


@dataclass(frozen=True)
class ControlFailure:
    task_id: str
    control_kind: str  # "noop" | "oracle" | "infra"
    reward: float | None
    exit_code: int | None
    stderr: str
    traceback: str = ""
    backend_log: str = ""


@dataclass(frozen=True)
class ControlRunResult:
    controls_tested: int
    noop_false_positives: int
    oracle_tested: int
    oracle_pass_rate: float | None
    failures: list[ControlFailure] = field(default_factory=list)

    @property
    def oracle_failures_only(self) -> bool:
        return bool(self.failures) and all(f.control_kind == "oracle" for f in self.failures)

    def summary(self) -> dict[str, Any]:
        return {
            "controls_tested": self.controls_tested,
            "noop_false_positives": self.noop_false_positives,
            "oracle_tested": self.oracle_tested,
            "oracle_pass_rate": self.oracle_pass_rate,
            "failure_count": len(self.failures),
            "failures": [asdict(f) for f in self.failures],
        }


DEPENDENCY_SETUP_MARKERS = (
    "unable to locate package",
    "has no installation candidate",
    "returned an error code (1)",
    "apt-get install of build dependencies failed",
    "version '",
)
"""Wording a package's own dependency replay produces when it fails on the mirror it names."""


def names_its_own_dependency_setup(failure: ControlFailure) -> bool:
    """Whether a failure is the package's own apt/dpkg replay, which fails the same way on any backend."""
    text = f"{failure.stderr}\n{failure.backend_log}".lower()
    if "apt" not in text and "dpkg" not in text:
        return False
    if "setup" not in text:
        return False
    return any(marker in text for marker in DEPENDENCY_SETUP_MARKERS)


def preclassify_dependency_setup_failures(
    triage: "TriageSummary", failures: Sequence[ControlFailure]
) -> "TriageSummary":
    """Move a package's deterministic dependency-setup failure out of the infra action list.

    The judge sees a failing apt/dpkg transaction and reads it as infrastructure, but the package's own
    Dockerfile names every dependency and every mirror setting: the same replay fails on any backend, so
    the row is a source defect and must not block the source.
    """
    deterministic = {failure.task_id for failure in failures if names_its_own_dependency_setup(failure)}
    if not deterministic:
        return triage
    decisions = [
        (
            replace(
                decision,
                classification=TriageClassification.DETERMINISTIC_SOURCE_CAUSAL,
                diagnosis=(
                    f"{decision.diagnosis} [pre-classified: the package's own dependency replay fails "
                    "deterministically on the mirror it names]"
                ),
            )
            if decision.task_id in deterministic
            else decision
        )
        for decision in triage.decisions
    ]
    return TriageSummary(decisions=decisions)


@dataclass(frozen=True)
class FailureTriageDecision:
    task_id: str
    classification: TriageClassification
    signature: str
    diagnosis: str


@dataclass(frozen=True)
class TriageSummary:
    decisions: list[FailureTriageDecision] = field(default_factory=list)

    @property
    def source_causal_task_ids(self) -> set[str]:
        return {
            d.task_id for d in self.decisions if d.classification == TriageClassification.DETERMINISTIC_SOURCE_CAUSAL
        }

    @property
    def infra_action_items(self) -> list[InfraActionItem]:
        by_sig: dict[str, tuple[str, int]] = {}
        for d in self.decisions:
            if d.classification != TriageClassification.INFRA_OR_NON_SOURCE:
                continue
            prev_diag, prev_cnt = by_sig.get(d.signature, (d.diagnosis, 0))
            by_sig[d.signature] = (prev_diag, prev_cnt + 1)
        return [
            InfraActionItem(signature=sig, diagnosis=diag, affected_task_count=cnt)
            for sig, (diag, cnt) in sorted(by_sig.items())
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "decisions": [
                {
                    "task_id": d.task_id,
                    "classification": d.classification.value,
                    "signature": d.signature,
                    "diagnosis": d.diagnosis,
                }
                for d in self.decisions
            ]
        }


class RuntimeControlRunner(Protocol):
    """Executes deterministic no-op (+ oracle IFF has_oracle) controls at concurrency."""

    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> ControlRunResult: ...


class FailureTriageJudge(Protocol):
    """Mandatory LLM judge separating deterministic source failures from infra/non-source failures."""

    @property
    def model_pin(self) -> str: ...

    def judge(self, *, failures: list[ControlFailure], backend: str) -> TriageSummary: ...


def _commit_runtime_outcome(
    *,
    db: AtlasDb,
    lock: SourceLock,
    source: RLSource,
    run_id: UUID,
    stage_commit_sha: str,
    runtime_mode: ExecutionMode,
    input_pin: dict[str, Any],
    backend: str,
    max_concurrency: int,
    retained_count: int,
    results: ControlRunResult,
    triage: TriageSummary,
    report_uri: str,
    report_sha256: str,
) -> StageReceipt | SourceInfraBlock:
    if triage.infra_action_items:
        with db.transaction() as tx:
            tx.record_ingest_action_items(
                run_id=run_id,
                source_id=source.source_id,
                stage=StageName.RUNTIME_CHECK,
                items=triage.infra_action_items,
                evidence_uri=report_uri,
                evidence_sha256=report_sha256,
            )
            tx.admit_registry_pending(source_id=source.source_id)
            tx.release_source_lock(lock)
        return SourceInfraBlock(
            source_id=source.source_id,
            action_items=triage.infra_action_items,
            evidence_uri=report_uri,
        )

    dropped_ids = sorted(triage.source_causal_task_ids)
    remaining = retained_count - len(dropped_ids)
    if (runtime_mode == ExecutionMode.STRICT and dropped_ids) or remaining == 0:
        reason = (
            ExclusionReason.POSITIVE_CONTROL_FAILED if results.oracle_failures_only else ExclusionReason.GRADER_BROKEN
        )
        return commit_stage_exclusion(
            db=db,
            lock=lock,
            source_id=source.source_id,
            stage=StageName.RUNTIME_CHECK,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref={
                "runtime_mode": runtime_mode.value,
                "report_uri": report_uri,
                "report_sha256": report_sha256,
            },
            exclusion_reason=reason,
        )

    if results.controls_tested <= 0:
        raise ValueError(
            f"Stage 6 runtime_check requires controls_tested > 0 for {source.source_id!r}, got {results.controls_tested}"
        )

    with db.transaction() as tx:
        tx.resolve_action_items(source.source_id, StageName.RUNTIME_CHECK)
        receipt = tx.insert_stage_receipt(
            source_id=source.source_id,
            stage=StageName.RUNTIME_CHECK,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref={
                "disposition": "pass",
                "runtime_mode": runtime_mode.value,
                "assigned_backend": backend,
                "controls_tested": results.controls_tested,
                "noop_false_positives": results.noop_false_positives,
                "oracle_status": "tested" if results.oracle_tested else "not_available",
                "oracle_pass_rate": results.oracle_pass_rate,
                "dropped_task_ids": dropped_ids,
                "concurrency_limit": max_concurrency,
                "report_uri": report_uri,
                "report_sha256": report_sha256,
            },
        )
        tx.release_source_lock(lock)
    return receipt


def run_runtime_check(
    *,
    db: AtlasDb,
    store: ObjectStore,
    runner: RuntimeControlRunner,
    triage_judge: FailureTriageJudge,
    source: RLSource,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    sample_size: int = DEFAULT_CONTROL_SAMPLE_SIZE,
    storage_root: str,
) -> StageReceipt | SourceInfraBlock:
    """Execute Stage 6 (runtime_check) atomically for a single source."""
    runtime_mode = source.modes.runtime_mode
    with db.stage_lease(
        source_id=source.source_id,
        stage=StageName.RUNTIME_CHECK,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=RUNTIME_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source.source_id, StageName.RUNTIME_CHECK):
            return existing

        dedup = db.get_valid_receipt(source.source_id, StageName.DEDUP)
        env = db.get_valid_receipt(source.source_id, StageName.BUILD_ENV)
        if (
            dedup is None
            or env is None
            or dedup.output_ref.get("disposition") != "pass"
            or env.output_ref.get("disposition") != "pass"
        ):
            raise PrerequisiteMissingError("valid dedup and build_env receipts required")

        raw_rows = store.read_parquet_verified(
            dedup.output_ref["tasks_uri"],
            expected_sha256=dedup.output_ref["tasks_sha256"],
        )
        env_dropped = set(env.output_ref.get("dropped_task_ids") or ())
        retained = [TaskSpec.from_row(r) for r in raw_rows if str(r["task_id"]) not in env_dropped]
        report_path = str(StoragePath.parse(storage_root) / "runtime" / slug(source.source_id) / f"{run_id}.json")

        input_pin = {
            "dedup_receipt_id": str(dedup.receipt_id),
            "build_env_receipt_id": str(env.receipt_id),
            "grader_digest": source.grader.digest(),
            "runtime_mode": runtime_mode.value,
            "triage_judge_pin": triage_judge.model_pin,
        }

        sample = seeded_sample(retained, n=min(sample_size, len(retained)), seed=0)

        has_oracle = bool(dedup.output_ref["has_oracle"])
        backend = str(dedup.output_ref["assigned_backend"])
        control_mode = ControlMode.NOOP_AND_ORACLE if has_oracle else ControlMode.NOOP_ONLY
        results = runner.run_controls(
            tasks=sample,
            env_output=env.output_ref,
            backend=backend,
            control_mode=control_mode,
            max_concurrency=max_concurrency,
        )

        triage = triage_judge.judge(failures=results.failures, backend=backend) if results.failures else TriageSummary()
        triage = preclassify_dependency_setup_failures(triage, results.failures)
        report_uri, report_sha256 = store.write_json_immutable(
            report_path,
            {"controls": results.summary(), "triage": triage.summary()},
        )

        return _commit_runtime_outcome(
            db=db,
            lock=lock,
            source=source,
            run_id=run_id,
            stage_commit_sha=stage_commit_sha,
            runtime_mode=runtime_mode,
            input_pin=input_pin,
            backend=backend,
            max_concurrency=max_concurrency,
            retained_count=len(retained),
            results=results,
            triage=triage,
            report_uri=report_uri,
            report_sha256=report_sha256,
        )
