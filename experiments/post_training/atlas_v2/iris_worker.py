# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region Iris worker entrypoint for Atlas v2 per-source ingestion batches."""

import json
import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import click
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.atlas_v2.adapters.datakit_decontamination import (
    DEFAULT_TEXT_FIELD,
    open_datakit_decontaminator,
)
from experiments.post_training.atlas_v2.adapters.daytona_env import (
    DaytonaEnvBuilder,
    DaytonaSdkBuildBackend,
    DaytonaStartProber,
)
from experiments.post_training.atlas_v2.adapters.hf_archive import HuggingFaceUpstreamFetcher
from experiments.post_training.atlas_v2.adapters.llm_judges import (
    OpenAICompatibleLlmClient,
    QcPanelJudge,
    RuntimeFailureTriageJudge,
)
from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    TaskCompendiumControlExecutor,
)
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.adapters.source_specs import (
    DeclarationLicenseFetcher,
    convert_rl_data_source,
    current_git_branch,
    current_git_sha,
    declaration_license_ids,
)
from experiments.post_training.atlas_v2.db import POSTGRES_DSN_PREFIXES, AtlasDb, open_atlas_db
from experiments.post_training.atlas_v2.models import (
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
from experiments.post_training.atlas_v2.stages.build_env import (
    BackendStartProber,
    BackendStartProbeResult,
    BackendStartTarget,
    EnvBuilder,
    EnvBuildResult,
    UniqueEnvSpec,
)
from experiments.post_training.atlas_v2.stages.commit_db import git_is_ancestor
from experiments.post_training.atlas_v2.stages.decontaminate import Decontaminator, LocalSmokeDecontaminator
from experiments.post_training.atlas_v2.stages.env_profiling import ControlsSandboxProbe
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher
from experiments.post_training.atlas_v2.stages.qc_review import QcJudgeClient, QcPanelJudgment
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    FailureTriageJudge,
    TriageSummary,
)
from experiments.post_training.glm import GLM_BULK_TOKEN_ENV, GLM_REQUEST_TIMEOUT
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.resource_blobs import ContentAddressedBlobs
from experiments.post_training.task_curation.sources import all_sources

DAYTONA_KEY_ENV = ACCOUNT_KEY_ENVS[Account.DATA]
DRY_RUN_JUDGE_MODEL = "atlas-v2-noop"
CONTROL_CONCURRENCY = 8
"""One profiling probe samples at most 8 tasks, so it never exceeds a small sandbox fleet."""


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
    spec_commit_sha: str | None = None
    worker_branch: str | None = None
    report_uri: str | None = None
    report_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "iris_job_id": self.iris_job_id,
            "stage_commit_sha": self.stage_commit_sha,
            "spec_commit_sha": self.spec_commit_sha,
            "worker_branch": self.worker_branch,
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
    spec_commit_sha: str | None = None,
    worker_branch: str | None = None,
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
        spec_commit_sha=spec_commit_sha,
        worker_branch=worker_branch,
        on_main=on_main,
        stop_after=stop_after,
    )
    action_text = format_infra_action_list(batch.action_list)
    report = IrisWorkerReport(
        run_id=str(batch.run_id),
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        spec_commit_sha=spec_commit_sha,
        worker_branch=worker_branch,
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
            spec_commit_sha=report.spec_commit_sha,
            worker_branch=report.worker_branch,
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

    def build_and_time(self, env: UniqueEnvSpec) -> EnvBuildResult:
        return EnvBuildResult(
            env_digest=env.env_digest,
            status="ready",
            build_seconds=1.0,
            startup_seconds=1.0,
            declared_startup_timeout=env.declared_startup_timeout,
        )


class NoopBackendStartProber:
    """Dry-run Stage 5 BackendStartProber for clean-room and local worker runs."""

    def probe_start(self, target: BackendStartTarget) -> BackendStartProbeResult:
        return BackendStartProbeResult.unprobed(target)


class NoopTriageJudge:
    """Dry-run Stage 6 FailureTriageJudge for clean-room and local worker runs."""

    model_pin = DRY_RUN_JUDGE_MODEL

    def judge(self, *, failures: list[ControlFailure], backend: str) -> TriageSummary:
        return TriageSummary()


class NoopQcJudge:
    """Dry-run Stage 7 QcJudgeClient for clean-room and local worker runs."""

    model_id = DRY_RUN_JUDGE_MODEL

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        return QcPanelJudgment(verdict="Good", rows=[{"task_id": t.task_id, "defective": False} for t in tasks])


@click.command(name="iris-worker")
@click.option("--source", "source_ids", multiple=True, required=True, help="origin/main source_id(s) to ingest.")
@click.option("--dsn", default=":memory:", show_default=True, help="PostgreSQL DSN or local SQLite path.")
@click.option("--storage-root", required=True, help="Object storage root URI/path.")
@click.option("--decon-keys-path", help="Pre-built regional Datakit reference-keys artifact directory.")
@click.option("--decon-text-field", default=DEFAULT_TEXT_FIELD, show_default=True, help="Task Parquet column to scan.")
@click.option("--iris-job-id", default=None, help="Explicit Iris job ID (defaults to IRIS_JOB_ID env var at CLI).")
@click.option("--fixture-dir", type=click.Path(exists=True, path_type=Path), default=None, help="Local fixture root.")
@click.option("--report-uri", default=None, help="Optional immutable ObjectStore URI to write the worker JSON report.")
@click.option("--llm-base-url", default=None, help="OpenAI-compatible LLM endpoint URL (for triage + QC judges).")
@click.option("--llm-api-key", default=None, help="LLM API key (falls back to OPENAI_API_KEY at CLI boundary).")
@click.option("--llm-model", default="gpt-5-mini", show_default=True, help="Pinned model ID for triage & QC judges.")
@click.option("--daytona-api-key", default=None, help=f"Daytona API key (defaults to {DAYTONA_KEY_ENV}).")
@click.option(
    "--spec-commit-sha",
    default=None,
    help="Git ref/SHA the RLSource definitions were synced from (defaults to origin/main in production).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Use local dry-run no-op stubs (forbidden against PostgreSQL DSNs).",
)
def main(
    source_ids: tuple[str, ...],
    dsn: str,
    storage_root: str,
    decon_keys_path: str | None,
    decon_text_field: str,
    iris_job_id: str | None,
    fixture_dir: Path | None,
    report_uri: str | None,
    llm_base_url: str | None,
    llm_api_key: str | None,
    llm_model: str,
    daytona_api_key: str | None,
    spec_commit_sha: str | None,
    dry_run: bool,
) -> None:
    """Execute an Atlas v2 ingestion batch inside an Iris worker (or local --dry-run)."""
    if dry_run and dsn.startswith(POSTGRES_DSN_PREFIXES):
        raise click.UsageError("--dry-run cannot be used against a PostgreSQL DSN")
    if dry_run and StoragePath(storage_root).is_remote:
        raise click.UsageError("--dry-run requires a local --storage-root")

    raw_map = all_sources()
    missing = [sid for sid in source_ids if sid not in raw_map]
    if missing:
        raise click.ClickException(f"Unknown source IDs: {missing}")
    selected_raw = {sid: raw_map[sid] for sid in source_ids}
    if not dry_run:
        unsupported = [sid for sid, source in selected_raw.items() if not isinstance(source.config, CurationRecipe)]
        if unsupported:
            raise click.UsageError(f"Production ingestion requires a task-curation recipe for {unsupported}")

    worker_sha = current_git_sha()
    worker_branch = current_git_branch()
    main_git_sha = worker_sha
    resolved_spec_sha = worker_sha
    if not dry_run:
        try:
            main_git_sha = current_git_sha(ref="refs/remotes/origin/main")
        except subprocess.CalledProcessError as error:
            raise click.UsageError("Production iris-worker requires a checkout with origin/main available") from error
        try:
            resolved_spec_sha = current_git_sha(ref=spec_commit_sha) if spec_commit_sha else main_git_sha
        except subprocess.CalledProcessError as error:
            raise click.UsageError(f"Unknown --spec-commit-sha ref: {spec_commit_sha!r}") from error
        if not git_is_ancestor(resolved_spec_sha, main_git_sha):
            raise click.UsageError(
                f"Production iris-worker requires spec commit ({resolved_spec_sha[:10]}) "
                f"to be an ancestor of origin/main ({main_git_sha[:10]})"
            )
        if not decon_keys_path:
            raise click.UsageError("Production iris-worker requires --decon-keys-path")

    store = open_object_store(storage_root)
    decontaminator: Decontaminator
    if dry_run:
        decontaminator = LocalSmokeDecontaminator()
    else:
        assert decon_keys_path is not None
        try:
            decontaminator = open_datakit_decontaminator(
                keys_artifact=decon_keys_path, storage_root=storage_root, text_field=decon_text_field
            )
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error

    effective_iris_job_id = iris_job_id or os.environ.get("IRIS_JOB_ID")
    effective_llm_key = llm_api_key or os.environ.get(GLM_BULK_TOKEN_ENV) or os.environ.get("OPENAI_API_KEY")
    effective_daytona_key = daytona_api_key or os.environ.get(DAYTONA_KEY_ENV)

    env_builder: EnvBuilder
    start_prober: BackendStartProber
    triage_judge: FailureTriageJudge
    qc_judge: QcJudgeClient
    open_control_machines: Callable[[], ShellboxContext] | None = None
    grader_judge: JudgeConnection | None = None
    if dry_run:
        env_builder = NoopEnvBuilder()
        start_prober = NoopBackendStartProber()
        triage_judge = NoopTriageJudge()
        qc_judge = NoopQcJudge()
    else:
        if not llm_base_url or not effective_llm_key:
            raise click.UsageError(
                f"Production iris-worker requires --llm-base-url and --llm-api-key "
                f"(or {GLM_BULK_TOKEN_ENV} / OPENAI_API_KEY); pass --dry-run for local SQLite dry runs"
            )
        if not effective_daytona_key:
            raise click.UsageError(
                f"Production iris-worker requires --daytona-api-key or {DAYTONA_KEY_ENV}. "
                "Use --dry-run with local SQLite for a smoke test."
            )
        chat_client = OpenAIChatClient(base_url=llm_base_url, token=effective_llm_key, timeout=GLM_REQUEST_TIMEOUT)
        llm_client = OpenAICompatibleLlmClient(
            base_url=llm_base_url,
            api_key=effective_llm_key,
            transport=chat_client,
        )
        daytona_client_factory = DaytonaConnection(api_key=effective_daytona_key).client_factory()
        env_builder = DaytonaEnvBuilder(DaytonaSdkBuildBackend(client_factory=daytona_client_factory))
        from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415

        daytona_factory = DaytonaMachineFactory(client_factory=daytona_client_factory)
        start_prober = DaytonaStartProber(daytona_factory)
        triage_judge = RuntimeFailureTriageJudge(llm_client, model_pin=llm_model)
        qc_judge = QcPanelJudge(chat_client, model_id=llm_model)
        grader_judge = JudgeConnection(llm_base_url, effective_llm_key, default_model=llm_model)

        def control_context() -> ShellboxContext:
            return ShellboxContext((ShellSimMachineFactory(), daytona_factory, LocalMachineFactory()))

        open_control_machines = control_context
    specs = [convert_rl_data_source(selected_raw[sid], spec_commit_sha=resolved_spec_sha) for sid in source_ids]
    licenses_by_repo = {spec.upstream.repo: declaration_license_ids(selected_raw[spec.source_id]) for spec in specs}

    db = open_atlas_db(dsn)
    upstream_fetcher: UpstreamFetcher = (
        LocalDirectoryUpstreamFetcher({spec.upstream.repo: fixture_dir for spec in specs})
        if fixture_dir is not None
        else HuggingFaceUpstreamFetcher()
    )
    controls_by_source = {
        sid: src.config.controls
        for sid, src in selected_raw.items()
        if isinstance(src.config, CurationRecipe) and src.config.controls is not None
    }
    control_executor = TaskCompendiumControlExecutor(
        controls_by_source=controls_by_source,
        open_machines=open_control_machines,
        judge_connection=grader_judge,
    )
    deps = PerSourceDeps(
        store=store,
        license_fetcher=StaticLicenseFetcher(licenses_by_repo) if dry_run else DeclarationLicenseFetcher(selected_raw),
        upstream_fetcher=upstream_fetcher,
        env_builder=env_builder,
        start_prober=start_prober,
        runtime_runner=control_executor,
        sandbox_probe=(
            None
            if dry_run
            else ControlsSandboxProbe(
                control_executor.run_controls, backend="daytona", max_concurrency=CONTROL_CONCURRENCY
            )
        ),
        triage_judge=triage_judge,
        qc_judge=qc_judge,
        decontaminator=decontaminator,
        row_converter=MainRecipeRowConverter(
            selected_raw, blobs=ContentAddressedBlobs(f"{storage_root.rstrip('/')}/resources")
        ),
        storage_root=storage_root,
    )
    report, _ = run_iris_ingest_worker(
        db=db,
        deps=deps,
        specs=specs,
        stage_commit_sha=worker_sha,
        spec_commit_sha=resolved_spec_sha,
        worker_branch=worker_branch,
        main_commit_sha=main_git_sha,
        iris_job_id=effective_iris_job_id,
        on_main=not dry_run,
        report_uri=report_uri,
    )
    click.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
