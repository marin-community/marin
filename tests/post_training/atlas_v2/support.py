# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared external-boundary fakes and fixture builders for Atlas v2 tests."""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from experiments.post_training.atlas_v2.clean_room import LiveSourceSnapshot
from experiments.post_training.atlas_v2.models import (
    ControlMode,
    ConverterSpec,
    EnvSpec,
    GraderSpec,
    GraderType,
    RLSource,
    SourceFormat,
    SourceStatus,
    StageModes,
    StageName,
    TaskSpec,
    TriageClassification,
    UpstreamHost,
    UpstreamPin,
)
from experiments.post_training.atlas_v2.release.compat_probe import (
    ApiProbeReport,
    PlaywrightSmokeReport,
    StaticAssetReport,
)
from experiments.post_training.atlas_v2.runner import PerSourceDeps, ReleaseDeps
from experiments.post_training.atlas_v2.stages.archive import LocalDirectoryUpstreamFetcher
from experiments.post_training.atlas_v2.stages.build_env import EnvBuildResult, UniqueEnvSpec
from experiments.post_training.atlas_v2.stages.decontaminate import Decontaminator, LocalSmokeDecontaminator
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher
from experiments.post_training.atlas_v2.stages.qc_review import QcPanelJudgment
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    ControlRunResult,
    FailureTriageDecision,
    TriageSummary,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore


def recorded_available_source(
    *, source_id: str, task_count: int, grading_environment: dict[str, Any] | None = None
) -> LiveSourceSnapshot:
    return LiveSourceSnapshot(
        source_id=source_id,
        status=SourceStatus.AVAILABLE,
        task_count=task_count,
        intended_use="train",
        declared_tags=("rlvr", "single-turn"),
        grader_type=GraderType.RULE_BASED.value,
        shared_vs_separate_grader="shared",
        grading_environment=grading_environment,
        qc_verdict="GOOD",
        qc_issue_rate=0.0,
        qc_panel_uri=f"file:///fixtures/{source_id}/review.parquet",
        qc_panel_sha256="a" * 64,
    )


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now = self.now + timedelta(seconds=seconds)


@dataclass
class FakeEnvBuilder:
    startup_by_digest: dict[str, float] = field(default_factory=dict)
    fail_digests: set[str] = field(default_factory=set)
    default_startup: float = 5.0
    built_digests: list[str] = field(default_factory=list)

    def build_and_time(self, env: UniqueEnvSpec) -> EnvBuildResult:
        self.built_digests.append(env.env_digest)
        if env.env_digest in self.fail_digests:
            return EnvBuildResult(
                env_digest=env.env_digest,
                status="build_failed",
                build_seconds=12.0,
                startup_seconds=0.0,
                declared_startup_timeout=env.declared_startup_timeout,
                error="simulated Daytona build failure",
            )
        startup = self.startup_by_digest.get(env.env_digest, self.default_startup)
        return EnvBuildResult(
            env_digest=env.env_digest,
            status="ready",
            build_seconds=10.0,
            startup_seconds=startup,
            declared_startup_timeout=env.declared_startup_timeout,
        )


@dataclass
class FakeRuntimeRunner:
    failures: list[ControlFailure] = field(default_factory=list)
    observed_oracle_flags: list[bool] = field(default_factory=list)

    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> ControlRunResult:
        run_oracle = control_mode == ControlMode.NOOP_AND_ORACLE
        self.observed_oracle_flags.append(run_oracle)
        oracle_tested = len(tasks) if run_oracle else 0
        oracle_failures = [f for f in self.failures if f.control_kind == "oracle"]
        oracle_pass_rate = (oracle_tested - len(oracle_failures)) / oracle_tested if oracle_tested > 0 else None
        return ControlRunResult(
            controls_tested=len(tasks),
            noop_false_positives=sum(1 for f in self.failures if f.control_kind == "noop"),
            oracle_tested=oracle_tested,
            oracle_pass_rate=oracle_pass_rate,
            failures=list(self.failures),
        )


def infra_failure_runner(task_id: str = "t1", stderr: str = "No space left on device") -> FakeRuntimeRunner:
    """A runner whose control trial fails on infrastructure, not on the source."""
    return FakeRuntimeRunner(
        failures=[
            ControlFailure(
                task_id=task_id,
                control_kind="infra",
                reward=None,
                exit_code=137,
                stderr=stderr,
            )
        ]
    )


@dataclass
class FakeTriageJudge:
    classification_by_task: dict[str, TriageClassification] = field(default_factory=dict)
    default_classification: TriageClassification = TriageClassification.DETERMINISTIC_SOURCE_CAUSAL
    signature: str = "daytona_disk_limit"
    diagnosis: str = "sandbox disk quota exceeded"
    model_pin: str = "fake-triage-v1"

    def judge(self, *, failures: list[ControlFailure], backend: str) -> TriageSummary:
        decisions = [
            FailureTriageDecision(
                task_id=f.task_id,
                classification=self.classification_by_task.get(f.task_id, self.default_classification),
                signature=self.signature,
                diagnosis=self.diagnosis,
            )
            for f in failures
        ]
        return TriageSummary(decisions=decisions)


@dataclass
class FakeQcJudge:
    verdict: str = "Good"
    defective_task_ids: list[str] = field(default_factory=list)
    model_id: str = "fake-qc-v1"

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        defective = [t.task_id for t in tasks if t.task_id in self.defective_task_ids]
        return QcPanelJudgment(
            verdict=self.verdict,
            defective_task_ids=defective,
            defect_counts={"ambiguous": len(defective)} if defective else {},
            rows=[{"task_id": t.task_id, "defective": t.task_id in defective} for t in tasks],
        )


@dataclass
class FakeStaticAssetValidator:
    ok: bool = True

    def validate(self) -> StaticAssetReport:
        return StaticAssetReport(
            ok=self.ok,
            checked_files=3,
            errors=[] if self.ok else ["corrupt dist/measurements/summary.json"],
        )


class FakeEphemeralServerFactory:
    @contextmanager
    def start(self, *, pinned_load_id: str) -> Iterator[str]:
        yield f"http://127.0.0.1:18080/{pinned_load_id[:8]}"


@dataclass
class FakeApiProber:
    ok: bool = True
    available_sources: int | None = None

    def probe(self, *, base_url: str, live_counts: dict[str, int]) -> ApiProbeReport:
        count = (
            self.available_sources
            if self.available_sources is not None
            else max(1, live_counts.get("available_sources", 1))
        )
        return ApiProbeReport(
            ok=self.ok,
            routes_checked=[
                "/api/sources",
                "/api/status",
                "/api/source-statuses",
                "/api/difficulty",
                "/api/curriculum",
                "/api/load-meta",
            ],
            available_sources=count,
            errors=[] if self.ok else ["HTTP 500 on /api/sources"],
        )


@dataclass
class FakePlaywrightRunner:
    fail_on_prefix: str | None = None
    calls: list[str] = field(default_factory=list)

    def run_smoke(self, *, base_url: str, routes: Sequence[str]) -> PlaywrightSmokeReport:
        self.calls.append(base_url)
        should_fail = self.fail_on_prefix is not None and base_url.startswith(self.fail_on_prefix)
        return PlaywrightSmokeReport(
            ok=not should_fail,
            routes_verified=list(routes),
            row_counts={r: 5 for r in routes},
            http_errors=["500 /"] if should_fail else [],
        )


def write_jsonl_fixture(root: Path, rows: list[dict[str, Any]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "tasks.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return root


def record_available_receipts(
    tx: Any,
    *,
    source: Any,
    stage_commit_sha: str,
    grader_type: str = "rule_based",
    shared_vs_separate: str = "shared",
    grading_environment: dict[str, Any] | None = None,
    qc_panel_sha256: str = "a" * 64,
) -> None:
    """Register an Available source with the dedup grader and QC receipts a snapshot freezes."""
    tx.upsert_registry_status(
        source_id=source.source_id,
        status=SourceStatus.AVAILABLE,
        upstream=source.upstream,
        digests=source.component_digests(),
        spec_commit_sha=stage_commit_sha,
        on_main=True,
    )
    tx.insert_stage_receipt(
        source_id=source.source_id,
        stage=StageName.DEDUP,
        stage_commit_sha=stage_commit_sha,
        input_pin={},
        output_ref={
            "disposition": "pass",
            "grader_type": grader_type,
            "shared_vs_separate_grader": shared_vs_separate,
            "grading_environment": grading_environment,
        },
    )
    tx.insert_stage_receipt(
        source_id=source.source_id,
        stage=StageName.QC_REVIEW,
        stage_commit_sha=stage_commit_sha,
        input_pin={},
        output_ref={
            "disposition": "pass",
            "qc_tier": "SAMPLE",
            "verdict": "Good",
            "qc_result": "GOOD",
            "issue_rate": 0.0,
            "panel_uri": f"s3://bucket/qc/{source.source_id}/sample/panel.parquet",
            "panel_sha256": qc_panel_sha256,
        },
    )


def make_source(
    source_id: str = "demo/math-tiny",
    repo: str = "demo/math-tiny",
    revision: str = "a" * 40,
    spec_commit_sha: str = "1" * 40,
    grader_version: str = "v1",
    converter_version: str = "v1",
    env_spec: EnvSpec | None = None,
    modes: StageModes | None = None,
    intended_use: str = "train",
    declared_tags: tuple[str, ...] = ("rlvr", "single-turn"),
) -> RLSource:
    return RLSource(
        source_id=source_id,
        upstream=UpstreamPin(host=UpstreamHost.LOCAL, repo=repo, revision=revision),
        converter=ConverterSpec(
            name="jsonl_default",
            source_format=SourceFormat.JSONL,
            version=converter_version,
        ),
        grader=GraderSpec(
            name="math_exact",
            grader_type=GraderType.RULE_BASED,
            version=grader_version,
        ),
        spec_commit_sha=spec_commit_sha,
        intended_use=intended_use,
        declared_tags=declared_tags,
        env_spec=env_spec,
        modes=modes or StageModes(),
    )


def make_per_source_deps(
    *,
    store: LocalObjectStore,
    fixtures_by_repo: dict[str, Path],
    licenses_by_repo: dict[str, tuple[str, ...]],
    env_builder: FakeEnvBuilder | None = None,
    runtime_runner: FakeRuntimeRunner | None = None,
    triage_judge: FakeTriageJudge | None = None,
    qc_judge: FakeQcJudge | None = None,
    decontaminator: Decontaminator | None = None,
    on_main_commits: set[str] | None = None,
) -> PerSourceDeps:
    def _is_ancestor(commit_sha: str, main_sha: str) -> bool:
        if on_main_commits is None:
            return True
        return commit_sha in on_main_commits or commit_sha == main_sha

    return PerSourceDeps(
        storage_root=".",
        store=store,
        license_fetcher=StaticLicenseFetcher(licenses_by_repo),
        upstream_fetcher=LocalDirectoryUpstreamFetcher(fixtures_by_repo),
        env_builder=env_builder or FakeEnvBuilder(),
        runtime_runner=runtime_runner or FakeRuntimeRunner(),
        triage_judge=triage_judge or FakeTriageJudge(),
        qc_judge=qc_judge or FakeQcJudge(),
        decontaminator=decontaminator or LocalSmokeDecontaminator(),
        git_ancestor_fn=_is_ancestor,
    )


def make_release_deps(
    *,
    store: LocalObjectStore,
    playwright: FakePlaywrightRunner | None = None,
    asset_validator: FakeStaticAssetValidator | None = None,
    api_prober: FakeApiProber | None = None,
) -> ReleaseDeps:
    return ReleaseDeps(
        storage_root=".",
        store=store,
        asset_validator=asset_validator or FakeStaticAssetValidator(),
        server_factory=FakeEphemeralServerFactory(),
        api_prober=api_prober or FakeApiProber(),
        playwright=playwright or FakePlaywrightRunner(),
    )
