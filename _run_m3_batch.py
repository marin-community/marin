#!/usr/bin/env python3
"""In-region Iris worker for Milestone 3 Option A: re-ingest a disjoint batch of drifted sources."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import sys
import threading
import time
import traceback
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Ensure venv bin dir (e.g. `verifyit`) is on PATH for subprocess graders.
_venv_bin = str(Path(sys.executable).parent)
if _venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"{_venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"

import botocore.exceptions
import click
import fsspec
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from marin.inference.openai_chat import OpenAIChatClient
from rigging.secrets import get_secret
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
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.iris_worker import run_iris_ingest_worker
from experiments.post_training.atlas_v2.models import StageName
from experiments.post_training.atlas_v2.runner import PerSourceDeps
from experiments.post_training.glm import GLM_REQUEST_TIMEOUT
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.sources import all_sources

DAYTONA_KEY_ENV = ACCOUNT_KEY_ENVS[Account.DATA]
SERVE_JOB = os.environ.get("QC_VLLM_IRIS_JOB", "/benfeuer/atlas-qc-qwen36-35b-rno4")
SERVE_ENDPOINT = os.environ.get("QC_VLLM_ENDPOINT", "/serve/atlas-qc-qwen36-35b-rno4")
MODEL_ID = os.environ.get("QC_VLLM_MODEL_ID", "Qwen/Qwen3.6-35B-A3B")


def wait_for_llm_endpoint(wait_seconds: float) -> str:
    """Wait for the self-hosted vLLM server to answer 200 on /v1/models.

    Runtime triage cannot decide a control failure without the judge, so a wave parks here until the
    orchestrator's shared QC server resolves. The wait is bounded (``--llm-wait-seconds``, 0 waits
    indefinitely for the QC run) and fails with the endpoint it wanted rather than stalling silently.
    """
    client = iris_ctx().client
    if client is None:
        raise RuntimeError("Iris client unavailable inside task")
    resolver = client.resolver_for_job(JobName.from_string(SERVE_JOB))
    started = time.time()
    last_log = 0.0
    while True:
        try:
            eps = resolver.resolve(SERVE_ENDPOINT).endpoints
            if eps:
                base = eps[0].url.rstrip("/")
                base_v1 = base if base.endswith("/v1") else f"{base}/v1"
                req = urllib.request.Request(f"{base_v1}/models", method="GET")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status == 200:
                        print(f"[m3] Self-hosted vLLM ready at {base_v1}", flush=True)
                        return base_v1
        except Exception as exc:
            if time.time() - last_log >= 60:
                waited = int(time.time() - started)
                print(f"[m3] Waiting {waited}s for {SERVE_ENDPOINT} ({type(exc).__name__}: {exc})", flush=True)
                last_log = time.time()
        if wait_seconds and time.time() - started >= wait_seconds:
            raise RuntimeError(
                f"LLM endpoint {SERVE_ENDPOINT} did not answer within {int(wait_seconds)}s; "
                f"runtime triage needs the shared QC server (QC_VLLM_IRIS_JOB / QC_VLLM_ENDPOINT)"
            )
        time.sleep(15)


class _LazyOpenAIChatClient:
    """Resolve /serve/atlas-qc-qwen36-35b on first LLM call so Stages 1-6 start immediately."""

    priority = "bulk"

    def __init__(self, timeout: float = GLM_REQUEST_TIMEOUT, wait_seconds: float = 0) -> None:
        self._timeout = timeout
        self._wait_seconds = wait_seconds
        self._lock = threading.Lock()
        self._client: OpenAIChatClient | None = None
        self.base_url: str | None = None

    def _ensure(self) -> OpenAIChatClient:
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                self.base_url = wait_for_llm_endpoint(self._wait_seconds)
                self._client = OpenAIChatClient(base_url=self.base_url, token="not-needed", timeout=self._timeout)
            return self._client

    def complete(self, body: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._ensure().complete(body)


class _CappedControlExecutor:
    """Cap per-worker Daytona sandbox concurrency so N workers x cap <= 128 sandboxes."""

    def __init__(self, inner: TaskCompendiumControlExecutor, max_sandboxes: int) -> None:
        self._inner = inner
        self._cap = max_sandboxes

    def run_controls(self, *args: Any, max_concurrency: int = 16, **kwargs: Any) -> Any:
        return self._inner.run_controls(*args, max_concurrency=min(max_concurrency, self._cap), **kwargs)


def s3_download(uri: str, dest: Path) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())


def s3_upload_bytes(uri: str, data: bytes, *, attempts: int = 4) -> None:
    """Upload ``data`` to ``uri``, re-minting the pod's credential on a transient storage failure.

    The mounted S3 key is minted per call, and one wave lost its whole DB to a single
    `NoCredentialsError` on this upload while the same path had worked minutes earlier (§4p), so a
    short retry keeps a finished batch's receipts.
    """
    for attempt in range(1, attempts + 1):
        try:
            # A cached S3FileSystem keeps the first botocore session; a wave that runs past the
            # pod credential's lifetime (code-contests ran 17 min) then dies with NoCredentialsError
            # even though the credential-refresh sidecar has already minted a fresh file.
            fs, path = fsspec.core.url_to_fs(uri, skip_instance_cache=True)
            with fs.open(path, "wb") as f:
                f.write(data)
            return
        except (OSError, botocore.exceptions.BotoCoreError) as exc:
            if attempt == attempts:
                raise
            print(f"[m3] upload of {uri} failed ({type(exc).__name__}), retrying ({attempt}/{attempts})", flush=True)
            time.sleep(2**attempt)


@click.command()
@click.option("--batch-name", required=True)
@click.option("--base-db-uri", required=True)
@click.option("--batches-uri", required=True)
@click.option("--results-prefix", required=True)
@click.option("--storage-root", required=True)
@click.option("--decon-keys-path", required=True)
@click.option("--spec-commit-sha", required=True)
@click.option("--worker-commit-sha", required=True)
@click.option("--worker-branch", required=True)
@click.option("--max-sandboxes", default=8, show_default=True, type=int)
@click.option(
    "--llm-wait-seconds",
    default=7200,
    show_default=True,
    type=float,
    help="Bound the wait for the shared QC vLLM endpoint; 0 waits indefinitely for the QC run.",
)
@click.option("--stop-after", default="commit_db", show_default=True)
@click.option("--qc-max-concurrent", default=8, show_default=True, type=int)
@click.option(
    "--daytona-image-build",
    type=click.Choice(["snapshot", "declarative"]),
    default="snapshot",
    show_default=True,
    help=(
        "How a sandbox gets its image. `snapshot` builds one named account snapshot per distinct image, which "
        "counts against the account's snapshot quota; `declarative` builds per sandbox and creates no snapshot."
    ),
)
def main(
    batch_name: str,
    base_db_uri: str,
    batches_uri: str,
    results_prefix: str,
    storage_root: str,
    decon_keys_path: str,
    spec_commit_sha: str,
    worker_commit_sha: str,
    worker_branch: str,
    max_sandboxes: int,
    llm_wait_seconds: float,
    stop_after: str,
    qc_max_concurrent: int,
    daytona_image_build: str,
) -> None:
    gc.callbacks.clear()  # Prevent jax _xla_gc_callback from swallowing math_verify SIGALRM TimeoutException
    # Shellbox logs why a backend declines a spec at INFO, which is the only record of an admission refusal.
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s")
    iris_job_id = os.environ.get("IRIS_JOB_ID")
    local_db_path = Path(f"/tmp/{batch_name}_atlas_v2.db")
    batches_local = Path(f"/tmp/{batch_name}_batches.json")

    print(f"[m3:{batch_name}] Downloading base SQLite + batch manifest...", flush=True)
    s3_download(base_db_uri, local_db_path)
    s3_download(batches_uri, batches_local)
    source_ids: list[str] = json.loads(batches_local.read_text())["batches"][batch_name]
    print(
        f"[m3:{batch_name}] Assigned {len(source_ids)} sources (max_sandboxes={max_sandboxes}, job={iris_job_id})",
        flush=True,
    )

    daytona_key = get_secret(DAYTONA_KEY_ENV) or os.environ.get(DAYTONA_KEY_ENV)
    if not daytona_key:
        raise RuntimeError(f"Missing {DAYTONA_KEY_ENV} (pass --secret-ref secret/tasks/users/me/daytona)")

    store = open_object_store(storage_root)
    stop_stage = StageName(stop_after)
    decontaminator = (
        open_datakit_decontaminator(
            keys_artifact=decon_keys_path,
            storage_root=storage_root,
            text_field=DEFAULT_TEXT_FIELD,
        )
        if stop_stage in (StageName.DECONTAMINATE, StageName.COMMIT_DB)
        else None
    )
    chat_client = _LazyOpenAIChatClient(timeout=GLM_REQUEST_TIMEOUT, wait_seconds=llm_wait_seconds)
    llm_client = OpenAICompatibleLlmClient(
        base_url="http://lazy-serve-endpoint/v1",
        api_key="not-needed",
        transport=chat_client,  # type: ignore[arg-type]
    )
    daytona_client_factory = DaytonaConnection(api_key=daytona_key).client_factory()
    env_builder = DaytonaEnvBuilder(DaytonaSdkBuildBackend(client_factory=daytona_client_factory))
    from experiments.post_training.atlas_v2.stages import build_env as build_env_stage  # noqa: PLC0415
    from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory  # noqa: PLC0415
    from taskcompendium.pipeline import controls as task_controls  # noqa: PLC0415

    build_env_stage.DEFAULT_STARTUP_TIMEOUT = max(build_env_stage.DEFAULT_STARTUP_TIMEOUT, 1800.0)
    task_controls.ORACLE_TIMEOUT = max(task_controls.ORACLE_TIMEOUT, 5400.0)
    daytona_factory = DaytonaMachineFactory(
        client_factory=daytona_client_factory,
        image_build=DaytonaImageBuild(daytona_image_build),
        create_timeout=1800.0,
    )
    async def _probe_with_retry(self, target):
        retryable = ("start_failed", "setup_failed", "timeout_undersized")
        for attempt in range(4):
            try:
                result = await original_probe(self, target)
            except ConnectionError:
                if attempt == 3:
                    raise
                await asyncio.sleep(5 * (attempt + 1))
                continue
            if result.status in retryable and attempt < 3:
                await asyncio.sleep(5 * (attempt + 1))
                continue
            return result
        raise RuntimeError("Daytona start probe retries exhausted")

    from experiments.post_training.atlas_v2.adapters.daytona_env import DaytonaStartProber as _Prober  # noqa: PLC0415

    original_probe = _Prober._probe_async
    _Prober._probe_async = _probe_with_retry
    start_prober = DaytonaStartProber(daytona_factory)
    # Stage 6 triage is mandatory once a control fails. The self-hosted QC server is not up, so this
    # lane points triage at the sanctioned Together GLM substitution the grader judge already uses.
    triage_base_url = os.environ.get("TRIAGE_BASE_URL")
    triage_model = os.environ.get("TRIAGE_MODEL_ID", MODEL_ID)
    together_key_early = get_secret("TOGETHER_API_KEY") or os.environ.get("TOGETHER_API_KEY")
    if triage_base_url:
        print(f"[m3:triage] judge base_url={triage_base_url} model={triage_model}", flush=True)
        triage_llm = OpenAICompatibleLlmClient(
            base_url=triage_base_url.rstrip("/"),
            api_key=together_key_early or "not-needed",
            # A control failure report carries several suite logs; the client's 60 s default timed out
            # on a 25-failure batch and the judge fails safe to infra, which blocks the stage.
            timeout=600.0,
        )
    else:
        triage_llm = llm_client
    inner_triage_judge = RuntimeFailureTriageJudge(triage_llm, model_pin=triage_model)

    class _LoggingTriageJudge:
        @property
        def model_pin(self) -> str:
            return inner_triage_judge.model_pin

        def judge(self, *, failures, backend):
            from dataclasses import asdict  # noqa: PLC0415

            print(
                "[m3:triage] backend="
                + str(backend)
                + " failures="
                + json.dumps([asdict(failure) for failure in failures], sort_keys=True),
                flush=True,
            )
            return inner_triage_judge.judge(failures=failures, backend=backend)

    triage_judge = _LoggingTriageJudge()
    qc_judge = QcPanelJudge(chat_client, model_id=MODEL_ID, max_concurrent=qc_max_concurrent)  # type: ignore[arg-type]
    # Together GLM-5.3-Flash judge per 2026-11-23 judge substitution ruling (never silent transport alias).
    together_key = get_secret("TOGETHER_API_KEY") or os.environ.get("TOGETHER_API_KEY")
    grader_judge = (
        JudgeConnection(
            "https://api.together.xyz/v1",
            together_key,
            default_model="zai-org/GLM-5.3-Flash",
        )
        if together_key
        else None
    )

    def control_context() -> ShellboxContext:
        return ShellboxContext((ShellSimMachineFactory(), daytona_factory, LocalMachineFactory()))

    raw_map = all_sources()
    selected_raw = {sid: raw_map[sid] for sid in source_ids if sid in raw_map}
    controls_by_source = {
        sid: src.config.controls
        for sid, src in selected_raw.items()
        if isinstance(src.config, CurationRecipe) and src.config.controls is not None
    }
    raw_executor = TaskCompendiumControlExecutor(
        controls_by_source=controls_by_source,
        open_machines=control_context,
        judge_connection=grader_judge,
    )
    deps = PerSourceDeps(
        store=store,
        license_fetcher=DeclarationLicenseFetcher(selected_raw),
        upstream_fetcher=HuggingFaceUpstreamFetcher(),
        env_builder=env_builder,
        start_prober=start_prober,
        runtime_runner=_CappedControlExecutor(raw_executor, max_sandboxes=max_sandboxes),  # type: ignore[arg-type]
        triage_judge=triage_judge,
        qc_judge=qc_judge,
        decontaminator=decontaminator,
        row_converter=MainRecipeRowConverter(selected_raw),
        storage_root=storage_root,
    )

    db = LocalAtlasDb(str(local_db_path))
    status_uri = f"{results_prefix.rstrip('/')}/{batch_name}/status.json"
    db_out_uri = f"{results_prefix.rstrip('/')}/{batch_name}/atlas_v2.db"

    state: dict[str, Any] = {
        "batch_name": batch_name,
        "iris_job_id": iris_job_id,
        "total": len(source_ids),
        "done": {},
        "failed": {},
        "in_flight": None,
        "updated_at": time.time(),
    }

    for idx, sid in enumerate(source_ids, 1):
        state["in_flight"] = sid
        state["updated_at"] = time.time()
        s3_upload_bytes(status_uri, json.dumps(state, indent=2).encode("utf-8"))
        print(f"[m3:{batch_name}] ({idx}/{len(source_ids)}) Starting {sid}...", flush=True)
        t0 = time.time()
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
            final_status = report.source_statuses.get(sid, "Unknown")
            executed = report.executed_stages.get(sid, [])
            elapsed = round(time.time() - t0, 1)
            state["done"][sid] = {
                "status": final_status,
                "executed_stages": executed,
                "elapsed_seconds": elapsed,
            }
            print(
                f"[m3:{batch_name}] ({idx}/{len(source_ids)}) DONE {sid} -> {final_status} ({executed}) in {elapsed}s",
                flush=True,
            )
        except Exception as exc:
            elapsed = round(time.time() - t0, 1)
            err_msg = f"{type(exc).__name__}: {exc}"
            state["failed"][sid] = {
                "error": err_msg,
                "traceback": traceback.format_exc()[-1500:],
                "elapsed_seconds": elapsed,
            }
            print(f"[m3:{batch_name}] ({idx}/{len(source_ids)}) FAILED {sid} in {elapsed}s: {err_msg}", flush=True)

        state["in_flight"] = None
        state["updated_at"] = time.time()
        s3_upload_bytes(db_out_uri, local_db_path.read_bytes())
        s3_upload_bytes(status_uri, json.dumps(state, indent=2).encode("utf-8"))

    print(
        f"[m3:{batch_name}] BATCH COMPLETE: done={len(state['done'])}, failed={len(state['failed'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
