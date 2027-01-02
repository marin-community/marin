#!/usr/bin/env python3
"""In-region Atlas v2 Stages 1-6 wave for the promote-rev75 lane.

Runs ``run_iris_ingest_worker`` (``--stop-after runtime_check``) over an explicit source
list, uploading the mutated catalog after every source. The QC panel, decontamination and
commit do NOT run here: ``_promote_wave.py`` owns Stage 7 and Phase 2 with the pinned
Together GLM-5.3-Flash reviewer.

The LLM boundary (Stage 6 triage) is the same pinned Together GLM-5.3-Flash profile the
lane's QC receipts record, so no self-hosted vLLM is required.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
import traceback
from functools import partial
from pathlib import Path
from typing import Any, Sequence

# Ensure venv bin dir (e.g. `verifyit`) is on PATH for subprocess graders.
_venv_bin = str(Path(sys.executable).parent)
if _venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = f"{_venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"

import click
import fsspec
from iris.cli.connect import connect_controller  # noqa: F401  (kept for parity with prior lanes)
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import TransferError, copy
from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from verifyit.modes.grade_judge import JudgeConnection

from experiments.evaluation.atlas_qc_judge import ATLAS_QC_TOGETHER_JUDGE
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
from experiments.post_training.atlas_v2.models import StageName, UpstreamHost, UpstreamPin, slug
from experiments.post_training.atlas_v2.runner import PerSourceDeps
from experiments.post_training.atlas_v2.stages.archive import RemoteFile
from experiments.post_training.atlas_v2.stages.decontaminate import LocalSmokeDecontaminator
from experiments.post_training.atlas_v2.stages.env_profiling import ControlsSandboxProbe
from experiments.post_training.task_curation.harbor_hub import acquire_release
from experiments.post_training.task_curation.harbor_packages import ARCHIVE_SUFFIX, stage_repository_packages
from experiments.post_training.task_curation.pipeline import HarborHubSource, HarborRepoSource, UrlSource
from experiments.post_training.task_curation.sources import all_sources
from marin.inference.openai_chat import OpenAIChatClient

TOGETHER_BASE_URL = "https://api.together.xyz/v1"
TOGETHER_MODEL = ATLAS_QC_TOGETHER_JUDGE.model
CONTROL_JUDGE_MODEL = os.environ.get("CONTROL_JUDGE_MODEL", TOGETHER_MODEL)
"""The model that decides a judge-graded task's golden/noop control; the task's own checklist
judge is what reads its rubric, so this is the transport model, not the QC reviewer."""
DAYTONA_KEY_ENV = ACCOUNT_KEY_ENVS[Account.DATA]


def _recipe_config(source: Any) -> Any:
    """The CurationRecipe a declaration exposes, including an evaluation corpus recipe."""
    config = getattr(source, "config", None)
    return getattr(config, "recipe", config)


class UrlUpstreamFetcher:
    """Resolve one pinned URL source (a wheel or archive) from its declared digest.

    ``UrlSource`` declarations carry the download URL beside a 64-hex SHA-256 digest; the Atlas
    archive stage wants a 40-hex revision, so the digest's first 40 characters stand in as the
    resolved revision and the full digest verifies the archived bytes.
    """

    def __init__(self, files: dict[str, tuple[str, str]]) -> None:
        self._files = dict(files)

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]:
        name = str(files[0]) if files else upstream.repo
        url, sha256 = self._files[name]
        return sha256[:40], [
            RemoteFile(
                relpath=name,
                open=(lambda url=url: StoragePath.parse(url).open("rb"))
                if url.startswith(("s3://", "gs://", "r2://"))
                else (lambda url=url: fsspec.open(url, "rb").open()),
                expected_sha256=sha256,
            )
        ]


class HarborRepoUpstreamFetcher:
    """Archive each Harbor package under ``tasks/`` of a pinned Hugging Face dataset repository.

    ``HarborRepoSource`` declares package *archives* the acquisition stage produces from the
    repository's package directories, so the fetcher stages the pinned tree once and exposes one
    reproducible ``tasks/<name>.tar.gz`` per package.
    """

    def __init__(self, roots: dict[tuple[str, str], str] | None = None) -> None:
        self._root = Path(tempfile.mkdtemp(prefix="atlas-harbor-repo-"))
        self._roots = dict(roots or {})

    def handles(self, upstream: UpstreamPin) -> bool:
        return (upstream.repo, upstream.subpath or "") in self._roots

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]:
        root = self._roots.get((upstream.repo, upstream.subpath or ""), "tasks")
        output = StoragePath(str(self._root / slug(upstream.repo) / upstream.revision))
        stage_repository_packages(upstream.repo, upstream.revision, output, root=root)
        archives = sorted((Path(str(output)) / "tasks").glob(f"*{ARCHIVE_SUFFIX}"))
        if not archives:
            raise ValueError(f"{upstream.repo}@{upstream.revision} produced no package archives")
        return upstream.revision[:40], [
            RemoteFile(
                relpath=f"tasks/{archive.name}",
                open=partial(open, archive, "rb"),
                expected_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                expected_bytes=archive.stat().st_size,
            )
            for archive in archives
        ]


class HarborHubUpstreamFetcher:
    """Acquire every task archive of a pinned public Harbor Hub release."""

    def __init__(self, sources: dict[tuple[str, str], Any] | None = None) -> None:
        self._root = Path(tempfile.mkdtemp(prefix="atlas-harbor-hub-"))
        self._sources = dict(sources or {})

    def handles(self, upstream: UpstreamPin) -> bool:
        return (upstream.repo, upstream.revision) in self._sources

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]:
        output = StoragePath(str(self._root / slug(upstream.repo) / upstream.revision.replace(":", "-")))
        acquire_release(f"{upstream.repo}@{upstream.revision}", output, ())
        archives = sorted((Path(str(output)) / "tasks").glob(f"*{ARCHIVE_SUFFIX}"))
        if not archives:
            raise ValueError(f"{upstream.repo}@{upstream.revision} produced no package archives")
        revision = upstream.revision.removeprefix("sha256:")[:40]
        return revision, [
            RemoteFile(
                relpath=f"tasks/{archive.name}",
                open=partial(open, archive, "rb"),
                expected_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                expected_bytes=archive.stat().st_size,
            )
            for archive in archives
        ]


class HostRoutingUpstreamFetcher:
    """Dispatch an upstream pin to the Hugging Face, Harbor-repository or pinned-URL fetcher."""

    def __init__(
        self,
        hf: HuggingFaceUpstreamFetcher,
        url: UrlUpstreamFetcher,
        harbor: "HarborRepoUpstreamFetcher",
        hub: "HarborHubUpstreamFetcher" | None = None,
    ) -> None:
        self._hf = hf
        self._url = url
        self._harbor = harbor
        self._hub = hub or HarborHubUpstreamFetcher()

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]:
        declared = [str(name) for name in files or ()]
        if upstream.host in (UpstreamHost.URL, UpstreamHost.GITHUB):
            if self._hub.handles(upstream):
                return self._hub.resolve_and_list(upstream, files=files)
            return self._url.resolve_and_list(upstream, files=files)
        if upstream.host is UpstreamHost.HF:
            if self._harbor.handles(upstream):
                return self._harbor.resolve_and_list(upstream, files=files)
            return self._hf.resolve_and_list(upstream, files=files)
        raise ValueError(f"no upstream fetcher for host {upstream.host.value!r}")


def _url_sources(sources: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Map each pinned URL source's declared filename to its URL and digest."""
    files: dict[str, tuple[str, str]] = {}
    for source in sources.values():
        declared = getattr(_recipe_config(source), "source", None)
        if isinstance(declared, UrlSource):
            files[declared.filename] = (declared.url, declared.sha256)
    return files


class _CappedControlExecutor:
    """Cap per-worker Daytona sandbox concurrency."""

    def __init__(self, inner: TaskCompendiumControlExecutor, max_sandboxes: int) -> None:
        self._inner = inner
        self._cap = max_sandboxes

    def run_controls(self, *args: Any, max_concurrency: int = 16, **kwargs: Any) -> Any:
        return self._inner.run_controls(*args, max_concurrency=min(max_concurrency, self._cap), **kwargs)


def download(uri: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    copy(uri, str(dest))


def upload_bytes(uri: str, data: bytes, *, attempts: int = 4) -> None:
    """Upload through the routed filesystem, which re-reads the pod's rotated credential."""
    with tempfile.NamedTemporaryFile(prefix="atlas-wave-", suffix=".bin", delete=False) as handle:
        handle.write(data)
        local = Path(handle.name)
    try:
        for attempt in range(1, attempts + 1):
            try:
                copy(str(local), uri)
                return
            except (OSError, TransferError) as exc:
                if attempt == attempts:
                    raise
                print(f"[wave] upload {uri} failed ({type(exc).__name__}), retry {attempt}/{attempts}", flush=True)
                time.sleep(2**attempt)
    finally:
        local.unlink(missing_ok=True)


def build_deps(storage_root: str, sources: dict[str, Any], daytona_key: str, together_key: str, max_sandboxes: int, control_backend: str = "daytona", snapshot_recorder: list[str] | None = None, image_build: str = "declarative"):
    daytona_client_factory = DaytonaConnection(api_key=daytona_key).client_factory()
    env_builder = DaytonaEnvBuilder(DaytonaSdkBuildBackend(client_factory=daytona_client_factory))
    from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory  # noqa: PLC0415

    daytona_factory = DaytonaMachineFactory(
        client_factory=daytona_client_factory,
        image_build=DaytonaImageBuild(image_build),
    )
    start_prober = DaytonaStartProber(daytona_factory)

    chat_client = OpenAIChatClient(base_url=TOGETHER_BASE_URL, token=together_key, timeout=300.0)
    llm_client = OpenAICompatibleLlmClient(
        base_url=TOGETHER_BASE_URL, api_key=together_key, timeout=300.0, transport=chat_client
    )
    triage_judge = RuntimeFailureTriageJudge(llm_client, model_pin=TOGETHER_MODEL)
    qc_judge = QcPanelJudge(chat_client, model_id=TOGETHER_MODEL, max_concurrent=8)
    grader_judge = JudgeConnection(TOGETHER_BASE_URL, together_key, default_model=CONTROL_JUDGE_MODEL)

    controls_by_source = {}
    for source_id, source in sources.items():
        controls = getattr(_recipe_config(source), "controls", None)
        if controls is not None:
            controls_by_source[source_id] = controls
    if control_backend == "local":
        control_context = lambda: ShellboxContext((ShellSimMachineFactory(), LocalMachineFactory()))  # noqa: E731
    else:
        control_context = lambda: ShellboxContext((ShellSimMachineFactory(), daytona_factory, LocalMachineFactory()))  # noqa: E731
    executor = TaskCompendiumControlExecutor(
        controls_by_source=controls_by_source,
        open_machines=control_context,
        judge_connection=grader_judge,
    )
    from experiments.post_training.atlas_v2.scripts.env_profiling_backfill import SnapshotRecordingProbe

    probe = ControlsSandboxProbe(executor.run_controls, backend=control_backend, max_concurrency=max_sandboxes)
    if control_backend == "daytona":
        recorded_probe = SnapshotRecordingProbe(probe)
        probe = recorded_probe
        if snapshot_recorder is not None:
            snapshot_recorder.append(recorded_probe)
    harbor_roots: dict[tuple[str, str], str] = {}
    harbor_hub_sources: dict[tuple[str, str], Any] = {}
    for source in sources.values():
        declared = getattr(_recipe_config(source), "source", None)
        if isinstance(declared, HarborRepoSource):
            harbor_roots[(declared.repo, source.info.subset or "")] = declared.root
        elif isinstance(declared, HarborHubSource):
            harbor_hub_sources[(declared.name, declared.revision)] = declared
    return PerSourceDeps(
        store=open_object_store(storage_root),
        license_fetcher=DeclarationLicenseFetcher(sources),
        upstream_fetcher=HostRoutingUpstreamFetcher(
            HuggingFaceUpstreamFetcher(),
            UrlUpstreamFetcher(_url_sources(sources)),
            HarborRepoUpstreamFetcher(harbor_roots),
            HarborHubUpstreamFetcher(harbor_hub_sources),
        ),
        env_builder=env_builder,
        start_prober=start_prober,
        start_probe_concurrency=max_sandboxes,
        runtime_runner=_CappedControlExecutor(executor, max_sandboxes=max_sandboxes),
        sandbox_probe=probe,
        triage_judge=triage_judge,
        qc_judge=qc_judge,
        decontaminator=LocalSmokeDecontaminator(),
        row_converter=MainRecipeRowConverter(sources),
        storage_root=storage_root,
    )


@click.command()
@click.option("--wave", required=True)
@click.option("--sources", required=True, help="Comma-separated source ids.")
@click.option("--results-prefix", required=True)
@click.option("--storage-root", required=True)
@click.option("--base-db-uri", default=None, help="Optional catalog to resume from.")
@click.option("--spec-commit-sha", required=True, help="origin/main commit the declarations live on.")
@click.option("--worker-commit-sha", required=True)
@click.option("--worker-branch", required=True)
@click.option("--max-sandboxes", default=8, show_default=True, type=int)
@click.option("--stop-after", default="runtime_check", show_default=True)
@click.option("--control-backend", type=click.Choice(["local", "daytona"]), default="daytona", show_default=True)
@click.option("--image-build", type=click.Choice(["snapshot", "declarative"]), default="declarative", show_default=True)
def main(
    wave: str,
    sources: str,
    results_prefix: str,
    storage_root: str,
    base_db_uri: str | None,
    spec_commit_sha: str,
    worker_commit_sha: str,
    worker_branch: str,
    max_sandboxes: int,
    stop_after: str,
    control_backend: str,
    image_build: str,
) -> None:
    gc.callbacks.clear()  # Prevent jax _xla_gc_callback from swallowing math_verify SIGALRM TimeoutException
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s")
    hf_token = get_secret("HF_TOKEN") or os.environ.get("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    print(f"[wave:{wave}] hf_token_present={bool(hf_token)}", flush=True)
    iris_job_id = os.environ.get("IRIS_JOB_ID")
    local_dir = Path(tempfile.mkdtemp())
    local_db = local_dir / "atlas_v2.db"
    if base_db_uri:
        download(base_db_uri, local_db)
        print(f"[wave:{wave}] resumed from {base_db_uri} ({local_db.stat().st_size} bytes)", flush=True)
    else:
        print(f"[wave:{wave}] starting from an empty catalog", flush=True)

    source_ids = [sid.strip() for sid in sources.split(",") if sid.strip()]
    raw_map = all_sources()
    missing = [sid for sid in source_ids if sid not in raw_map]
    if missing:
        raise RuntimeError(f"declarations missing from origin/main: {missing}")
    selected = {sid: raw_map[sid] for sid in source_ids}

    daytona_key = get_secret(DAYTONA_KEY_ENV) or os.environ.get(DAYTONA_KEY_ENV)
    if not daytona_key:
        raise RuntimeError(f"Missing {DAYTONA_KEY_ENV} (pass --secret-ref secret/tasks/users/me/daytona)")
    together_key = get_secret("TOGETHER_API_KEY") or os.environ.get("TOGETHER_API_KEY", "")
    if not together_key:
        raise RuntimeError("Missing TOGETHER_API_KEY (pass --secret-ref secret/tasks/users/me/evals)")

    snapshot_recorders: list[Any] = []
    preexisting_snapshots: set[str] | None = None
    if control_backend == "daytona":
        from experiments.post_training.atlas_v2.scripts.env_profiling_backfill import (
            SNAPSHOT_QUOTA_GATE,
            _delete_snapshots,
            _snapshot_inventory,
            _snapshot_total,
        )

        total, total_error = _snapshot_total()
        print(f"[wave:{wave}] daytona snapshot total={total} error={total_error} gate={SNAPSHOT_QUOTA_GATE}", flush=True)
        if total is None or total >= SNAPSHOT_QUOTA_GATE:
            raise RuntimeError(
                f"Daytona snapshot gate blocks this wave: total={total} gate={SNAPSHOT_QUOTA_GATE} error={total_error}"
            )
        preexisting_snapshots, inventory_error = _snapshot_inventory()
        if preexisting_snapshots is None:
            raise RuntimeError(f"Daytona snapshot inventory failed; refusing to create snapshots: {inventory_error}")
        print(f"[wave:{wave}] preexisting unreferenced snapshots={len(preexisting_snapshots)}", flush=True)

    deps = build_deps(
        storage_root,
        selected,
        daytona_key,
        together_key,
        max_sandboxes,
        control_backend=control_backend,
        snapshot_recorder=snapshot_recorders,
        image_build=image_build,
    )
    db = LocalAtlasDb(str(local_db))
    stop_stage = StageName(stop_after)
    db_out_uri = f"{results_prefix.rstrip('/')}/{wave}/atlas_v2.db"
    status_uri = f"{results_prefix.rstrip('/')}/{wave}/status.json"
    state: dict[str, Any] = {
        "wave": wave,
        "iris_job_id": iris_job_id,
        "total": len(source_ids),
        "done": {},
        "failed": {},
        "updated_at": time.time(),
    }

    for index, source_id in enumerate(source_ids, 1):
        print(f"[wave:{wave}] ({index}/{len(source_ids)}) start {source_id}", flush=True)
        started = time.time()
        try:
            spec = convert_rl_data_source(selected[source_id], spec_commit_sha=spec_commit_sha)
            if os.environ.get("ATLAS_WAVE_DEBUG_LICENSE"):
                probe = deps.license_fetcher.fetch(spec.upstream, source_id=source_id)
                print(
                    f"[wave:{wave}] license probe {source_id}: ids={probe.spdx_ids} "
                    f"receipt={probe.pinned_receipt is not None} host={spec.upstream.host.value}",
                    flush=True,
                )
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
            final_status = report.source_statuses.get(source_id, "Unknown")
            executed = report.executed_stages.get(source_id, [])
            elapsed = round(time.time() - started, 1)
            state["done"][source_id] = {
                "status": final_status,
                "executed_stages": executed,
                "elapsed_seconds": elapsed,
            }
            print(f"[wave:{wave}] ({index}/{len(source_ids)}) DONE {source_id} -> {final_status} ({executed}) in {elapsed}s",
                  flush=True)
        except Exception as error:  # noqa: BLE001 - every source is reported, never fatal to the wave
            elapsed = round(time.time() - started, 1)
            state["failed"][source_id] = {
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc()[-2000:],
                "elapsed_seconds": elapsed,
            }
            print(f"[wave:{wave}] ({index}/{len(source_ids)}) FAILED {source_id} in {elapsed}s: "
                  f"{type(error).__name__}: {error}", flush=True)
            traceback.print_exc()

        state["updated_at"] = time.time()
        upload_bytes(db_out_uri, local_db.read_bytes())
        upload_bytes(status_uri, json.dumps(state, indent=2, sort_keys=True, default=str).encode())

    if control_backend == "daytona":
        from experiments.post_training.atlas_v2.scripts.env_profiling_backfill import _delete_snapshots

        recorded = sorted({name for recorder in snapshot_recorders for name in recorder.names})
        deleted: list[str] = []
        cleanup_error: str | None = None
        if recorded and preexisting_snapshots is not None:
            try:
                deleted = _delete_snapshots(set(recorded), keep=preexisting_snapshots)
            except (RuntimeError, OSError, ValueError) as error:
                cleanup_error = f"{type(error).__name__}: {error}"
        state["snapshot_recorded"] = recorded
        state["snapshot_deleted"] = deleted
        state["snapshot_cleanup_error"] = cleanup_error
        upload_bytes(status_uri, json.dumps(state, indent=2, sort_keys=True, default=str).encode())
        print(
            f"[wave:{wave}] snapshots recorded={len(recorded)} deleted={len(deleted)} cleanup_error={cleanup_error}",
            flush=True,
        )
    print(f"[wave:{wave}] COMPLETE done={len(state['done'])} failed={len(state['failed'])}", flush=True)
    print(json.dumps(state, indent=2, sort_keys=True, default=str), flush=True)


if __name__ == "__main__":
    main()
