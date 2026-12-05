# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 6: runtime_check (deterministic no-op/oracle controls + mandatory LLM failure triage)."""

import random
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    InfraActionItem,
    PendingInfraBlock,
    PrerequisiteMissingError,
    RLSource,
    SourceStatus,
    StageName,
    StageReceipt,
    TaskSpec,
    TriageClassification,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

RUNTIME_BUCKET_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/runtime"
RUNTIME_TRIAGE_JUDGE_PIN = "atlas-triage-judge-v1"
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
        run_noop: bool,
        run_oracle: bool,
        max_concurrency: int,
    ) -> ControlRunResult: ...


class FailureTriageJudge(Protocol):
    """Mandatory LLM judge separating deterministic source failures from infra/non-source failures."""

    @property
    def model_pin(self) -> str: ...

    def judge(
        self,
        *,
        failures: list[ControlFailure],
        backend: str,
    ) -> TriageSummary: ...


def _stratified_sample(tasks: list[TaskSpec], n: int, seed: int = 0) -> list[TaskSpec]:
    if len(tasks) <= n:
        return list(tasks)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(tasks)), n))
    return [tasks[i] for i in indices]


def _commit_runtime_exclusion(
    *,
    db: AtlasDb,
    lock: Any,
    source: RLSource,
    dedup_receipt_id: UUID,
    env_receipt_id: UUID,
    stage_commit_sha: str,
    runtime_mode: ExecutionMode,
    triage_pin: str,
    reason: str,
    report_uri: str,
    report_sha256: str,
) -> StageReceipt:
    with db.transaction() as tx:
        receipt = tx.insert_stage_receipt(
            source_id=source.source_id,
            stage=StageName.RUNTIME_CHECK,
            stage_commit_sha=stage_commit_sha,
            input_pin={
                "dedup_receipt_id": str(dedup_receipt_id),
                "build_env_receipt_id": str(env_receipt_id),
                "grader_digest": source.grader.digest(),
                "runtime_mode": runtime_mode.value,
                "triage_judge_pin": triage_pin,
            },
            output_ref={
                "disposition": "failed",
                "runtime_mode": runtime_mode.value,
                "exclusion_reason": reason,
                "report_uri": report_uri,
                "report_sha256": report_sha256,
            },
        )
        tx.set_source_status(source.source_id, SourceStatus.EXCLUDED, exclusion_reason=reason)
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
    runtime_mode: ExecutionMode = ExecutionMode.PERMISSIVE,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    sample_size: int = DEFAULT_CONTROL_SAMPLE_SIZE,
) -> StageReceipt | PendingInfraBlock:
    """Execute Stage 6 (runtime_check) atomically for a single source."""
    lock = db.acquire_source_lock(
        source_id=source.source_id,
        stage=StageName.RUNTIME_CHECK,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=1800,
    )
    try:
        with db.source_lock_heartbeat(lock, interval=60.0, ttl=1800):
            if existing := db.get_valid_receipt(source.source_id, StageName.RUNTIME_CHECK):
                db.release_source_lock(lock)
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
            sample = _stratified_sample(retained, n=min(sample_size, len(retained)), seed=0)

            has_oracle = bool(dedup.output_ref["has_oracle"])
            backend = str(dedup.output_ref["assigned_backend"])
            results = runner.run_controls(
                tasks=sample,
                env_output=env.output_ref,
                backend=backend,
                run_noop=True,
                run_oracle=has_oracle,
                max_concurrency=max_concurrency,
            )

            # Mandatory LLM triage whenever ANY failure occurred (in both permissive & strict).
            triage = (
                triage_judge.judge(failures=results.failures, backend=backend) if results.failures else TriageSummary()
            )

            report_uri, report_sha256 = store.write_json_immutable(
                f"{RUNTIME_BUCKET_PREFIX}/{slug(source.source_id)}/{run_id}.json",
                {"controls": results.summary(), "triage": triage.summary()},
            )

            # Any infra/non-source failure keeps source Pending with NO valid receipt
            # and accrues into atlas_ingest_action_items for automatic resume after fix.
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
                    tx.set_source_status(source.source_id, SourceStatus.PENDING)
                    tx.release_source_lock(lock)
                return PendingInfraBlock(
                    source_id=source.source_id,
                    action_items=triage.infra_action_items,
                    evidence_uri=report_uri,
                )

            dropped_ids = sorted(triage.source_causal_task_ids)
            remaining = len(retained) - len(dropped_ids)
            if (runtime_mode == ExecutionMode.STRICT and dropped_ids) or remaining == 0:
                reason = "positive-control-failed" if results.oracle_failures_only else "grader-broken"
                return _commit_runtime_exclusion(
                    db=db,
                    lock=lock,
                    source=source,
                    dedup_receipt_id=dedup.receipt_id,
                    env_receipt_id=env.receipt_id,
                    stage_commit_sha=stage_commit_sha,
                    runtime_mode=runtime_mode,
                    triage_pin=triage_judge.model_pin,
                    reason=reason,
                    report_uri=report_uri,
                    report_sha256=report_sha256,
                )

            with db.transaction() as tx:
                receipt = tx.insert_stage_receipt(
                    source_id=source.source_id,
                    stage=StageName.RUNTIME_CHECK,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={
                        "dedup_receipt_id": str(dedup.receipt_id),
                        "build_env_receipt_id": str(env.receipt_id),
                        "grader_digest": source.grader.digest(),
                        "runtime_mode": runtime_mode.value,
                        "triage_judge_pin": triage_judge.model_pin,
                    },
                    output_ref={
                        "disposition": "pass",
                        "runtime_mode": runtime_mode.value,
                        "assigned_backend": backend,
                        "controls_tested": results.controls_tested,
                        "noop_false_positives": results.noop_false_positives,
                        "oracle_status": "tested" if has_oracle else "not_available",
                        "oracle_pass_rate": results.oracle_pass_rate,
                        "dropped_task_ids": dropped_ids,
                        "concurrency_tested": max_concurrency,
                        "report_uri": report_uri,
                        "report_sha256": report_sha256,
                    },
                )
                tx.release_source_lock(lock)
            return receipt
    except Exception:
        db.release_source_lock(lock)
        raise
