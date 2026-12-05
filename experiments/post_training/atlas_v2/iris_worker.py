# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region Iris worker entrypoint for Atlas v2 per-source ingestion batches."""

import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import click

from experiments.post_training.atlas_v2.adapters.daytona_env import ConcurrentRuntimeControlExecutor
from experiments.post_training.atlas_v2.adapters.hf_archive import HuggingFaceUpstreamFetcher
from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    MainTaskGraderBackend,
)
from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.atlas_v2.adapters.source_specs import (
    convert_rl_data_source,
    current_git_sha,
    extract_declaration_spdx_licenses,
)
from experiments.post_training.atlas_v2.db import AtlasDb, open_atlas_db
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    GroupedActionItem,
    RLSource,
    RunVerb,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.runner import (
    BatchRunOutcome,
    PerSourceDeps,
    format_infra_action_list,
    run_batch_pipeline,
)
from experiments.post_training.atlas_v2.stages.archive import LocalDirectoryUpstreamFetcher, UpstreamFetcher
from experiments.post_training.atlas_v2.stages.build_env import EnvBuildResult, UniqueEnvSpec
from experiments.post_training.atlas_v2.stages.decontaminate import BenchmarkCorpusPin
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher
from experiments.post_training.atlas_v2.stages.qc_review import QcPanelJudgment
from experiments.post_training.atlas_v2.stages.runtime_check import ControlFailure, TriageSummary
from experiments.post_training.atlas_v2.storage import LocalObjectStore, ObjectStore
from experiments.post_training.task_curation.sources import all_sources

_REMOTE_STORAGE_PREFIXES = ("s3://", "gs://", "r2://")


@dataclass(frozen=True)
class IrisWorkerReport:
    """Structured summary emitted by an Iris Atlas v2 ingestion worker run."""

    run_id: str
    iris_job_id: str | None
    stage_commit_sha: str
    main_commit_sha: str
    sources_processed: int
    source_statuses: dict[str, str]
    executed_stages: dict[str, list[str]]
    action_list: list[GroupedActionItem]
    action_list_text: str
    report_uri: str | None = None
    report_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "iris_job_id": self.iris_job_id,
            "stage_commit_sha": self.stage_commit_sha,
            "main_commit_sha": self.main_commit_sha,
            "sources_processed": self.sources_processed,
            "source_statuses": self.source_statuses,
            "executed_stages": self.executed_stages,
            "action_list": [asdict(item) for item in self.action_list],
            "action_list_text": self.action_list_text,
            "report_uri": self.report_uri,
            "report_sha256": self.report_sha256,
        }


def run_iris_ingest_worker(
    *,
    db: AtlasDb,
    deps: PerSourceDeps,
    specs: Sequence[RLSource],
    stage_commit_sha: str,
    main_commit_sha: str,
    iris_job_id: str | None = None,
    run_id: UUID | None = None,
    verb: RunVerb = RunVerb.INGEST,
    on_main: bool = True,
    stop_after: StageName = StageName.COMMIT_DB,
    report_uri: str | None = None,
) -> tuple[IrisWorkerReport, BatchRunOutcome]:
    """Run an Atlas v2 ingestion batch carrying iris_job_id through leases and action items."""
    batch = run_batch_pipeline(
        db=db,
        deps=deps,
        specs=specs,
        verb=verb,
        run_id=run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=main_commit_sha,
        on_main=on_main,
        stop_after=stop_after,
    )
    action_text = format_infra_action_list(batch.action_list)
    report = IrisWorkerReport(
        run_id=str(batch.run_id),
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=main_commit_sha,
        sources_processed=len(batch.outcomes),
        source_statuses={o.source_id: o.final_status.value for o in batch.outcomes},
        executed_stages={o.source_id: [s.value for s in o.executed_stages] for o in batch.outcomes},
        action_list=list(batch.action_list),
        action_list_text=action_text,
    )
    if report_uri is not None:
        written_uri, written_sha = deps.store.write_json_immutable(report_uri, report.to_dict())
        report = IrisWorkerReport(
            run_id=report.run_id,
            iris_job_id=report.iris_job_id,
            stage_commit_sha=report.stage_commit_sha,
            main_commit_sha=report.main_commit_sha,
            sources_processed=report.sources_processed,
            source_statuses=report.source_statuses,
            executed_stages=report.executed_stages,
            action_list=report.action_list,
            action_list_text=report.action_list_text,
            report_uri=written_uri,
            report_sha256=written_sha,
        )
    return report, batch


class NoopEnvBuilder:
    """Dry-run Stage 5 EnvBuilder for clean-room and local worker runs."""

    def build_and_time(self, env: UniqueEnvSpec, *, push_ghcr: bool = False) -> EnvBuildResult:
        return EnvBuildResult(
            env_digest=env.env_digest,
            status="ready",
            build_seconds=1.0,
            startup_seconds=1.0,
            declared_startup_timeout=env.declared_startup_timeout,
        )


class NoopTriageJudge:
    """Dry-run Stage 6 FailureTriageJudge for clean-room and local worker runs."""

    model_pin = "atlas-v2-noop"

    def judge(self, *, failures: list[ControlFailure], backend: str) -> TriageSummary:
        return TriageSummary()


class NoopQcJudge:
    """Dry-run Stage 7 QcJudgeClient for clean-room and local worker runs."""

    model_id = "atlas-v2-noop"

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        return QcPanelJudgment(verdict="Good", rows=[{"task_id": t.task_id, "defective": False} for t in tasks])


def _open_worker_store(storage_root: str) -> ObjectStore:
    if storage_root.startswith(_REMOTE_STORAGE_PREFIXES):
        return S3ObjectStore.for_coreweave()
    return LocalObjectStore(Path(storage_root))


@click.command(name="iris-worker")
@click.option("--source", "source_ids", multiple=True, required=True, help="origin/main source_id(s) to ingest.")
@click.option("--dsn", default=":memory:", show_default=True, help="PostgreSQL DSN or local SQLite path.")
@click.option("--storage-root", default=DEFAULT_STORAGE_ROOT, show_default=True, help="Object storage root URI/path.")
@click.option("--iris-job-id", default=None, help="Explicit Iris job ID (defaults to IRIS_JOB_ID env var at CLI).")
@click.option("--fixture-dir", type=click.Path(exists=True, path_type=Path), default=None, help="Local fixture root.")
@click.option("--report-uri", default=None, help="Optional immutable ObjectStore URI to write the worker JSON report.")
@click.option("--on-main/--no-on-main", default=True, show_default=True, help="Whether spec_commit_sha is on main.")
def main(
    source_ids: tuple[str, ...],
    dsn: str,
    storage_root: str,
    iris_job_id: str | None,
    fixture_dir: Path | None,
    report_uri: str | None,
    on_main: bool,
) -> None:
    """Execute an Atlas v2 ingestion batch inside an Iris worker (or local dry run)."""
    effective_iris_job_id = iris_job_id or os.environ.get("IRIS_JOB_ID")
    git_sha = current_git_sha()
    raw_map = all_sources()

    missing = [sid for sid in source_ids if sid not in raw_map]
    if missing:
        raise click.ClickException(f"Unknown origin/main source_id(s): {missing}")

    selected_raw = {sid: raw_map[sid] for sid in source_ids}
    specs = [convert_rl_data_source(selected_raw[sid], spec_commit_sha=git_sha) for sid in source_ids]
    licenses_by_repo = {
        spec.upstream.repo: extract_declaration_spdx_licenses(selected_raw[spec.source_id]) for spec in specs
    }

    db = open_atlas_db(dsn)
    store = _open_worker_store(storage_root)
    upstream_fetcher: UpstreamFetcher = (
        LocalDirectoryUpstreamFetcher({spec.upstream.repo: fixture_dir for spec in specs})
        if fixture_dir is not None
        else HuggingFaceUpstreamFetcher()
    )
    deps = PerSourceDeps(
        store=store,
        license_fetcher=StaticLicenseFetcher(licenses_by_repo),
        upstream_fetcher=upstream_fetcher,
        env_builder=NoopEnvBuilder(),
        runtime_runner=ConcurrentRuntimeControlExecutor(MainTaskGraderBackend()),
        triage_judge=NoopTriageJudge(),
        qc_judge=NoopQcJudge(),
        benchmark_corpus=BenchmarkCorpusPin(name="empty", benchmarks={}),
        git_ancestor_fn=lambda a, b: on_main,
        row_converter=MainRecipeRowConverter(selected_raw),
        storage_root=storage_root,
    )
    report, _ = run_iris_ingest_worker(
        db=db,
        deps=deps,
        specs=specs,
        stage_commit_sha=git_sha,
        main_commit_sha=git_sha,
        iris_job_id=effective_iris_job_id,
        on_main=on_main,
        report_uri=report_uri,
    )
    click.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
