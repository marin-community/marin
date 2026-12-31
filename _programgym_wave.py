# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one ProgramGym Atlas v2 ingestion phase in region, resuming from a SQLite run catalog.

The pipeline's production worker takes a Postgres DSN and its archive stage copies a source's declared
upstream files verbatim. ProgramGym publishes package *directories* while ``HarborRepoSource`` declares
the ``tasks/*.tar.gz`` archives the task-curation pipeline generates during acquisition, so this lane
stages those archives itself and records its stage receipts in a SQLite run catalog under the regional
results prefix. Every other boundary is the production wiring in ``atlas_v2.iris_worker``.
"""

import json
import os
import tempfile
import time
import traceback
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import click
import fsspec
from huggingface_hub import snapshot_download
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.atlas_v2.adapters.datakit_decontamination import open_datakit_decontaminator
from experiments.post_training.atlas_v2.adapters.daytona_env import (
    DaytonaEnvBuilder,
    DaytonaSdkBuildBackend,
    DaytonaStartProber,
)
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
from experiments.post_training.atlas_v2.adapters.source_specs import DeclarationLicenseFetcher, convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.iris_worker import run_iris_ingest_worker
from experiments.post_training.atlas_v2.models import StageName, UpstreamPin
from experiments.post_training.atlas_v2.runner import PerSourceDeps
from experiments.post_training.atlas_v2.stages.archive import RemoteFile
from experiments.post_training.atlas_v2.stages.env_profiling import ControlsSandboxProbe
from experiments.post_training.glm import GLM_REQUEST_TIMEOUT
from experiments.post_training.task_curation.harbor_packages import package_archive
from experiments.post_training.task_curation.sources import all_sources

SOURCE_ID = "ProgramGym:programgym-1648"
REPO = "ProgramGym/programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
MODEL_ID = "zai-org/GLM-5.3-Flash"
"""The pinned Together judge and triage model."""
LLM_BASE_URL = "https://api.together.ai/v1"
DECON_KEYS = "s3://marin-us-east-02a/marin/datakit/decontam/_keys_28c60fc2"
"""The regional Datakit reference keys the decontamination stage reads."""
CONTROL_CONCURRENCY = 8
DAYTONA_KEY_ENV = ACCOUNT_KEY_ENVS[Account.DATA]


class RepositoryPackageFetcher:
    """Stage a directory-shaped Harbor release as one archive per package.

    ``HarborRepoSource`` declares ``tasks/*.tar.gz`` because the task-curation pipeline archives each
    package directory during acquisition. Atlas v2's archive stage copies declared upstream files
    verbatim, so a release that ships package *directories* has nothing to copy. This fetcher performs
    the same acquisition step in region: it resolves the pinned snapshot (LFS content included) and
    exposes each package directory as its reproducible ``tasks/<name>.tar.gz`` archive.
    """

    def __init__(self, repo: str, revision: str) -> None:
        self._repo = repo
        self._revision = revision
        self._root: Path | None = None

    def _packages(self) -> list[Path]:
        if self._root is None:
            self._root = Path(
                snapshot_download(
                    self._repo, repo_type="dataset", revision=self._revision, local_dir="/tmp/programgym-upstream"
                )
            )
        return sorted(path.parent for path in self._root.glob("**/task.toml"))

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]:
        del files
        if (upstream.repo, upstream.revision) != (self._repo, self._revision):
            raise ValueError(f"RepositoryPackageFetcher serves {self._repo}@{self._revision}")
        packages = self._packages()
        print(f"[wave] packages {len(packages)}", flush=True)
        return self._revision, [
            RemoteFile(relpath=f"tasks/{package.name}.tar.gz", open=partial(package_archive, package))
            for package in packages
        ]


def copy(uri: str, path: Path, *, upload: bool) -> None:
    fs, remote = fsspec.core.url_to_fs(uri, skip_instance_cache=True)
    if upload:
        with path.open("rb") as source, fs.open(remote, "wb") as sink:
            sink.write(source.read())
        return
    with fs.open(remote, "rb") as source, path.open("wb") as sink:
        sink.write(source.read())


def production_deps(raw: dict, storage_root: str, *, daytona_key: str, with_probe: bool) -> PerSourceDeps:
    """Wire the production boundaries for one source, as ``atlas_v2.iris_worker`` does."""
    chat_client = OpenAIChatClient(
        base_url=LLM_BASE_URL, token=require_secret("TOGETHER_API_KEY"), timeout=GLM_REQUEST_TIMEOUT
    )
    llm_client = OpenAICompatibleLlmClient(
        base_url=LLM_BASE_URL, api_key=require_secret("TOGETHER_API_KEY"), transport=chat_client
    )
    factory = DaytonaConnection(api_key=daytona_key).client_factory()
    from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415

    daytona_machines = DaytonaMachineFactory(client_factory=factory)
    control_executor = TaskCompendiumControlExecutor(
        controls_by_source={
            source_id: source.config.controls for source_id, source in raw.items() if source.config.controls is not None
        },
        open_machines=lambda: ShellboxContext((ShellSimMachineFactory(), daytona_machines, LocalMachineFactory())),
        judge_connection=JudgeConnection(LLM_BASE_URL, require_secret("TOGETHER_API_KEY"), default_model=MODEL_ID),
    )
    return PerSourceDeps(
        store=open_object_store(storage_root),
        license_fetcher=DeclarationLicenseFetcher(raw),
        upstream_fetcher=RepositoryPackageFetcher(REPO, REVISION),
        env_builder=DaytonaEnvBuilder(DaytonaSdkBuildBackend(client_factory=factory)),
        start_prober=DaytonaStartProber(daytona_machines),
        runtime_runner=control_executor,
        triage_judge=RuntimeFailureTriageJudge(llm_client, model_pin=MODEL_ID),
        qc_judge=QcPanelJudge(chat_client, model_id=MODEL_ID),
        decontaminator=open_datakit_decontaminator(
            keys_artifact=DECON_KEYS, storage_root=storage_root, text_field="prompt"
        ),
        row_converter=MainRecipeRowConverter(raw),
        sandbox_probe=(
            ControlsSandboxProbe(control_executor.run_controls, backend="daytona", max_concurrency=CONTROL_CONCURRENCY)
            if with_probe
            else None
        ),
        storage_root=storage_root,
    )


@click.command()
@click.option("--stop-after", required=True, help="Last stage this phase runs.")
@click.option("--storage-root", required=True)
@click.option("--results-prefix", required=True)
@click.option("--spec-commit-sha", required=True)
@click.option("--worker-commit-sha", required=True)
@click.option("--no-probe", is_flag=True, help="Refuse to profile instead of creating sandboxes.")
def main(
    stop_after: str,
    storage_root: str,
    results_prefix: str,
    spec_commit_sha: str,
    worker_commit_sha: str,
    no_probe: bool,
) -> None:
    """Run one phase and record the run catalog and its status under ``results_prefix``."""
    local_dir = Path(tempfile.mkdtemp(prefix="programgym-wave-"))
    local_db = local_dir / "atlas_v2.db"
    db_uri = f"{results_prefix.rstrip('/')}/atlas_v2.db"
    status_uri = f"{results_prefix.rstrip('/')}/status.json"
    if StoragePath(db_uri).exists():
        copy(db_uri, local_db, upload=False)
        print(f"[wave] resumed catalog {db_uri} ({local_db.stat().st_size} bytes)", flush=True)

    raw = {SOURCE_ID: all_sources()[SOURCE_ID]}
    spec = convert_rl_data_source(raw[SOURCE_ID], spec_commit_sha=spec_commit_sha)
    deps = production_deps(raw, storage_root, daytona_key=require_secret(DAYTONA_KEY_ENV), with_probe=not no_probe)
    db = LocalAtlasDb(str(local_db))
    state: dict = {
        "phase": stop_after,
        "iris_job_id": os.environ.get("IRIS_JOB_ID"),
        "source_id": SOURCE_ID,
        "spec_commit_sha": spec_commit_sha,
        "worker_commit_sha": worker_commit_sha,
        "updated_at": time.time(),
    }
    started = time.time()
    try:
        report, _ = run_iris_ingest_worker(
            db=db,
            deps=deps,
            specs=[spec],
            stage_commit_sha=worker_commit_sha,
            spec_commit_sha=spec_commit_sha,
            main_commit_sha=spec_commit_sha,
            iris_job_id=os.environ.get("IRIS_JOB_ID"),
            on_main=True,
            stop_after=StageName(stop_after),
        )
        receipts = db.get_valid_receipts(SOURCE_ID)
        row = db.get_registry_row(SOURCE_ID)
        state["done"] = {
            "status": report.source_statuses.get(SOURCE_ID),
            "registry_status": None if row is None else row.status.value,
            "executed_stages": report.executed_stages.get(SOURCE_ID),
            "final_task_count": None if row is None else row.final_task_count,
            "final_tasks_uri": None if row is None else row.final_tasks_uri,
            "final_tasks_sha256": None if row is None else row.final_tasks_sha256,
            "commit_receipt_id": None if row is None else str(row.commit_receipt_id) if row.commit_receipt_id else None,
            "receipts": {
                stage.value: {
                    "receipt_id": str(receipt.receipt_id),
                    "disposition": receipt.output_ref.get("disposition"),
                    "output_ref": receipt.output_ref,
                }
                for stage, receipt in receipts.items()
            },
            "elapsed_seconds": round(time.time() - started, 1),
        }
        print(f"[wave] DONE {json.dumps(state['done'], indent=1, sort_keys=True, default=str)}", flush=True)
    except Exception as error:  # noqa: BLE001 - the phase reports its failure and keeps the catalog
        state["failed"] = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-6000:]}
        print(f"[wave] FAILED {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
    state["updated_at"] = time.time()
    copy(db_uri, local_db, upload=True)
    status = local_dir / "status.json"
    status.write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
    copy(status_uri, status, upload=True)
    print(f"[wave] catalog {db_uri} status {status_uri}", flush=True)
    if "failed" in state:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
