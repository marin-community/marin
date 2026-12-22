# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one named Atlas v2 ingestion wave in-region from a bundled SQLite base DB.

The Marina catalog is only reachable from a workstation (Cloudflare Access), and Iris workers
have no service token, so a wave carries (a) a SQLite snapshot of the live registry, receipts and
current load and (b) a batch manifest naming the wave's sources. Each source runs through the
unified per-source runner up to ``--stop-after``; the wave's DB and a status document are written
back to S3 after every source so the QC/Phase-2 job can pick the wave up.
"""

import json
import logging
import os
import time
import traceback
from pathlib import Path
from typing import Any

import click
import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaMachineFactory
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from verifyit.modes.grade_judge import JudgeConnection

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
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.iris_worker import run_iris_ingest_worker
from experiments.post_training.atlas_v2.models import StageName
from experiments.post_training.atlas_v2.runner import PerSourceDeps
from experiments.post_training.atlas_v2.stages.decontaminate import LocalSmokeDecontaminator
from experiments.post_training.glm import GLM_REQUEST_TIMEOUT
from experiments.post_training.task_curation.sources import all_sources

DAYTONA_KEY_ENV = ACCOUNT_KEY_ENVS[Account.DATA]
# Ruling 2026-11-23: an unserved source judge is replaced by Together GLM-5.3-Flash, named explicitly.
JUDGE_BASE_URL = "https://api.together.xyz/v1"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
# The wave stops before qc_review, so the QC endpoint only needs a reachable client for standby use.
QC_PLACEHOLDER_BASE_URL = "http://atlas-qc-standby.invalid/v1"


def _s3_download(uri: str, dest: Path) -> None:
    # A stage can replace the fsspec S3 config (``configure_coreweave_s3`` clears the instance cache and
    # rewrites the credentials found at startup), so each transfer re-asserts the job's own credentials.
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())


def _s3_write(uri: str, payload: bytes) -> None:
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "wb") as dst:
        dst.write(payload)


class _CappedControlExecutor:
    """Cap this worker's concurrent Daytona sandboxes so several wave workers share the pool."""

    def __init__(self, inner: TaskCompendiumControlExecutor, max_sandboxes: int) -> None:
        self._inner = inner
        self._cap = max_sandboxes

    def run_controls(self, *args: Any, max_concurrency: int = 16, **kwargs: Any) -> Any:
        return self._inner.run_controls(*args, max_concurrency=min(max_concurrency, self._cap), **kwargs)


@click.command()
@click.option("--batch-name", required=True)
@click.option("--base-db-uri", required=True, help="s3:// base SQLite snapshot, or a bundled local path.")
@click.option("--batches-uri", required=True, help="s3:// or local JSON manifest: {batches: {name: [ids]}}.")
@click.option("--results-prefix", required=True, help="s3:// prefix for this wave's DB and status.")
@click.option("--storage-root", required=True)
@click.option("--spec-commit-sha", required=True)
@click.option("--worker-commit-sha", required=True)
@click.option("--worker-branch", required=True)
@click.option("--max-sandboxes", default=8, show_default=True, type=int)
@click.option("--stop-after", default="runtime_check", show_default=True)
@click.option("--log-level", default="WARNING", show_default=True, help="Root logging level for stage diagnostics.")
def main(
    batch_name: str,
    base_db_uri: str,
    batches_uri: str,
    results_prefix: str,
    storage_root: str,
    spec_commit_sha: str,
    worker_commit_sha: str,
    worker_branch: str,
    max_sandboxes: int,
    stop_after: str,
    log_level: str,
) -> None:
    """Ingest one wave's sources from the base DB up to ``--stop-after``."""
    logging.basicConfig(level=log_level, format="%(levelname)s %(name)s %(message)s")
    configure_coreweave_s3()
    iris_job_id = os.environ.get("IRIS_JOB_ID")
    workdir = Path(f"/tmp/{batch_name}")
    workdir.mkdir(parents=True, exist_ok=True)
    local_db_path = workdir / "atlas_v2.db"
    if base_db_uri.startswith("s3://"):
        _s3_download(base_db_uri, local_db_path)
    else:
        local_db_path.write_bytes(Path(base_db_uri).read_bytes())
    batches_local = workdir / "batches.json"
    if batches_uri.startswith("s3://"):
        _s3_download(batches_uri, batches_local)
    else:
        batches_local.write_bytes(Path(batches_uri).read_bytes())
    source_ids: list[str] = json.loads(batches_local.read_text())["batches"][batch_name]

    daytona_key = get_secret(DAYTONA_KEY_ENV) or os.environ.get(DAYTONA_KEY_ENV)
    if not daytona_key:
        raise RuntimeError(f"Missing {DAYTONA_KEY_ENV}; pass --secret-ref secret/tasks/users/me/daytona")
    judge_key = get_secret("TOGETHER_API_KEY") or os.environ.get("TOGETHER_API_KEY")
    if not judge_key:
        raise RuntimeError("Missing TOGETHER_API_KEY; pass --secret-ref secret/tasks/users/me/evals")

    store = open_object_store(storage_root)
    stop_stage = StageName(stop_after)
    daytona_client_factory = DaytonaConnection(api_key=daytona_key).client_factory()
    daytona_factory = DaytonaMachineFactory(client_factory=daytona_client_factory)
    llm_client = OpenAICompatibleLlmClient(base_url=JUDGE_BASE_URL, api_key=judge_key, timeout=GLM_REQUEST_TIMEOUT)
    grader_judge = JudgeConnection(JUDGE_BASE_URL, judge_key, default_model=JUDGE_MODEL)

    def control_context() -> ShellboxContext:
        return ShellboxContext((ShellSimMachineFactory(), daytona_factory, LocalMachineFactory()))

    raw_map = all_sources()
    selected_raw = {sid: raw_map[sid] for sid in source_ids}
    controls_by_source = {
        sid: src.config.controls
        for sid, src in selected_raw.items()
        if getattr(src.config, "controls", None) is not None
    }
    deps = PerSourceDeps(
        store=store,
        license_fetcher=DeclarationLicenseFetcher(selected_raw),
        upstream_fetcher=HuggingFaceUpstreamFetcher(),
        env_builder=DaytonaEnvBuilder(DaytonaSdkBuildBackend(client_factory=daytona_client_factory)),
        start_prober=DaytonaStartProber(daytona_factory),
        runtime_runner=_CappedControlExecutor(
            TaskCompendiumControlExecutor(
                controls_by_source=controls_by_source,
                open_machines=control_context,
                judge_connection=grader_judge,
            ),
            max_sandboxes=max_sandboxes,
        ),
        triage_judge=RuntimeFailureTriageJudge(llm_client, model_pin=JUDGE_MODEL),
        qc_judge=QcPanelJudge(
            OpenAICompatibleLlmClient(base_url=QC_PLACEHOLDER_BASE_URL, api_key="standby"),
            model_id=JUDGE_MODEL,
        ),
        decontaminator=LocalSmokeDecontaminator(),
        row_converter=MainRecipeRowConverter(selected_raw),
        storage_root=storage_root,
    )

    db = LocalAtlasDb(str(local_db_path))
    prefix = results_prefix.rstrip("/")
    status_uri = f"{prefix}/{batch_name}/status.json"
    db_out_uri = f"{prefix}/{batch_name}/atlas_v2.db"

    state: dict[str, Any] = {
        "batch_name": batch_name,
        "iris_job_id": iris_job_id,
        "total": len(source_ids),
        "done": {},
        "failed": {},
        "in_flight": None,
        "updated_at": time.time(),
    }
    for index, sid in enumerate(source_ids, 1):
        state["in_flight"] = sid
        state["updated_at"] = time.time()
        _s3_write(status_uri, json.dumps(state, indent=2).encode("utf-8"))
        click.echo(f"[{batch_name}] ({index}/{len(source_ids)}) starting {sid}", err=True)
        started = time.time()
        try:
            spec = convert_rl_data_source(selected_raw[sid], spec_commit_sha=spec_commit_sha)
            report, _ = run_iris_ingest_worker(
                db=db,
                deps=deps,
                specs=[spec],
                stage_commit_sha=worker_commit_sha,
                spec_commit_sha=spec_commit_sha,
                worker_branch=worker_branch,
                main_commit_sha=spec_commit_sha,
                iris_job_id=iris_job_id,
                on_main=True,
                stop_after=stop_stage,
            )
            state["done"][sid] = {
                "status": report.source_statuses.get(sid),
                "executed_stages": report.executed_stages.get(sid, []),
                "dispositions": {
                    stage.value: str(receipt.output_ref.get("disposition"))
                    for stage, receipt in db.get_valid_receipts(sid).items()
                },
                "elapsed_seconds": round(time.time() - started, 1),
            }
            click.echo(f"[{batch_name}] ({index}/{len(source_ids)}) {sid} -> {state['done'][sid]}", err=True)
            if report.action_list_text and len(report.action_list_text.splitlines()) > 1:
                click.echo(f"[{batch_name}] {sid} action list:\n{report.action_list_text}", err=True)
        except Exception as error:
            state["failed"][sid] = {
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc()[-2000:],
                "elapsed_seconds": round(time.time() - started, 1),
            }
            click.echo(f"[{batch_name}] ({index}/{len(source_ids)}) {sid} FAILED: {error}", err=True)
        state["in_flight"] = None
        state["updated_at"] = time.time()
        _s3_write(db_out_uri, local_db_path.read_bytes())
        _s3_write(status_uri, json.dumps(state, indent=2).encode("utf-8"))
    click.echo(f"[{batch_name}] complete done={len(state['done'])} failed={len(state['failed'])}", err=True)


if __name__ == "__main__":
    main()
