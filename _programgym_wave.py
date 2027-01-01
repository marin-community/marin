# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one ProgramGym Atlas v2 ingestion phase in region, resuming from a SQLite run catalog.

The pipeline's production worker takes a Postgres DSN and its archive stage copies a source's declared
upstream files verbatim. ProgramGym publishes package *directories* while ``HarborRepoSource`` declares
the ``tasks/*.tar.gz`` archives the task-curation pipeline generates during acquisition, so this lane
stages those archives itself and records its stage receipts in a SQLite run catalog under the regional
results prefix. Every other boundary is the production wiring in ``atlas_v2.iris_worker``.

On ``--backend local`` the wave opens no Daytona client at all: its control trials run as bubblewrap
machines inside the Iris pod, which allocates no disk quota and cannot cut a running machine's egress.
The rows keep their declared offline-at-grade shape in the catalog; only the trial copy drops the disk
size and the egress cut, and the pod's own egress rule bounds what a machine reaches.
"""

import base64
import functools
import io
import re
import shutil

import httpx
import json
import os
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import click
import fsspec
from huggingface_hub import HfApi, RepoFile, hf_hub_download
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.image import InlineFile
from shellbox.machine import Backend, NetworkPolicy
from taskcompendium.models import GraderMachine, TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline import controls as task_controls
from verifyit.modes.grade_judge import JudgeConnection

import experiments.post_training.atlas_v2.runner as atlas_runner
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
from experiments.post_training.atlas_v2.adapters.local_env import LocalEnvBuilder, LocalStartProber
from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    TaskCompendiumControlExecutor,
)
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.adapters.source_specs import DeclarationLicenseFetcher, convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.iris_worker import run_iris_ingest_worker
from experiments.post_training.atlas_v2.models import (
    DOWNSTREAM_CASCADE,
    TASKCOMPENDIUM_SPEC_KEY,
    StageName,
    TaskSpec,
    UpstreamPin,
)
from experiments.post_training.atlas_v2.runner import PerSourceDeps
from experiments.post_training.atlas_v2.stages import build_env as build_env_stage
from experiments.post_training.atlas_v2.stages import convert as convert_stage
from experiments.post_training.atlas_v2.stages import runtime_check as runtime_stage
from experiments.post_training.atlas_v2.stages.archive import RemoteFile
from experiments.post_training.atlas_v2.stages.build_env import LOCAL_ADMISSION_PROFILES
from experiments.post_training.atlas_v2.stages.env_profiling import (
    ControlsSandboxProbe,
    ProfileSelection,
    ResourcePoint,
    SandboxRole,
    SandboxSizing,
    stamp_sandbox_sizing,
)
from experiments.post_training.glm import GLM_REQUEST_TIMEOUT
from experiments.post_training.task_curation.harbor_packages import package_archive
from experiments.post_training.task_curation.resource_blobs import ContentAddressedBlobs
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
UPSTREAM_FETCH_WORKERS = 32
COMPLETE_MARKER = ".complete"
FETCH_ATTEMPTS = 6
FETCH_BACKOFF_SECONDS = 30.0
"""A dropped connection to the hub is transient; retry a file, then its package, with doubling waits."""
"""Marks a package directory fully uploaded to the staging cache."""
DAYTONA_KEY_ENV = ACCOUNT_KEY_ENVS[Account.DATA]

PROGRAMGYM_CPUS = 8
PROGRAMGYM_MEMORY_MB = 16384
PROGRAMGYM_STORAGE_MB = 30720
"""The single resource shape all 1,648 packages declare."""
DECLARED_STARTUP_TIMEOUT = 5400.0
DECLARED_TURN_TIMEOUT = 1800.0
DECLARED_SIZING = SandboxSizing(
    resources=ResourcePoint(cpus=PROGRAMGYM_CPUS, memory_mb=PROGRAMGYM_MEMORY_MB, storage_mb=PROGRAMGYM_STORAGE_MB),
    network=NetworkPolicy.ALLOW,
    offline_after_setup=True,
    startup_timeout=DECLARED_STARTUP_TIMEOUT,
    turn_timeout=DECLARED_TURN_TIMEOUT,
)
"""The declared shape a wave stamps instead of probing a sample.

Every package declares the same 8 vCPU / 16 GiB / 30 GiB shape and both Dockerfiles install their
toolchains at image-build time, which the overlay lowering replays at setup. Measuring that on a
sample would only re-start the machines the control stage then starts on its own sample.
"""


def _staged_files(root: Path) -> tuple[int, int]:
    """Count the staged files and bytes, skipping a partial file the hub client is replacing."""
    files = 0
    total = 0
    for path in root.rglob("*"):
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            continue
        if path.is_file():
            files += 1
            total += size
    return files, total


def _package_archive_stream(package: Path) -> io.BytesIO:
    """The package's reproducible archive as the readable stream the archive stage copies."""
    return io.BytesIO(package_archive(package))


class RepositoryPackageFetcher:
    """Stage a directory-shaped Harbor release as one archive per package.

    ``HarborRepoSource`` declares ``tasks/*.tar.gz`` because the task-curation pipeline archives each
    package directory during acquisition. Atlas v2's archive stage copies declared upstream files
    verbatim, so a release that ships package *directories* has nothing to copy. This fetcher performs
    the same acquisition step in region: it resolves the pinned snapshot (LFS content included) and
    exposes each package directory as its reproducible ``tasks/<name>.tar.gz`` archive. The snapshot is
    fetched file by file so the stage reports progress instead of sitting inside one opaque call.

    ``packages`` limits the shard to the first N package directories and ``context_limit_mb`` keeps only
    packages whose largest file is at most that size. The full release ships 151 GB of build context,
    dominated by two toolchain tarballs that every ``ubuntu:24.04`` package and its tests copy twice; a
    shard is how this lane proves the LOCAL chain without staging that volume.
    """

    def __init__(
        self,
        repo: str,
        revision: str,
        *,
        packages: int = 0,
        context_limit_mb: float = 0.0,
        cache_prefix: str | None = None,
        workers: int = UPSTREAM_FETCH_WORKERS,
    ) -> None:
        self._repo = repo
        self._revision = revision
        self._package_limit = packages
        self._context_limit_mb = context_limit_mb
        self._cache_prefix = cache_prefix
        self._workers = workers
        self._root: Path | None = None

    def _selected_packages(self) -> dict[str, list[RepoFile]]:
        entries = [
            entry
            for entry in HfApi().list_repo_tree(self._repo, repo_type="dataset", revision=self._revision, recursive=True)
            if isinstance(entry, RepoFile)
        ]
        groups: dict[str, list[RepoFile]] = {}
        for entry in entries:
            groups.setdefault(entry.path.split("/", 1)[0], []).append(entry)
        names = sorted(groups)
        if self._context_limit_mb > 0:
            limit = self._context_limit_mb * 1024 * 1024
            names = [name for name in names if max((entry.size or 0) for entry in groups[name]) <= limit]
        if self._package_limit > 0:
            names = names[: self._package_limit]
        print(
            f"[wave] selected {len(names)} of {len(groups)} packages "
            f"(context_limit_mb={self._context_limit_mb}, packages={self._package_limit})",
            flush=True,
        )
        return {name: groups[name] for name in names}

    def _fetch_file(self, relpath: str, root: Path) -> str:
        """Download one file, retrying a dropped connection with exponential backoff."""
        delay = FETCH_BACKOFF_SECONDS
        for attempt in range(1, FETCH_ATTEMPTS + 1):
            try:
                return hf_hub_download(
                    self._repo, relpath, repo_type="dataset", revision=self._revision, local_dir=str(root)
                )
            except (httpx.HTTPError, OSError) as error:
                if attempt == FETCH_ATTEMPTS:
                    raise
                print(
                    f"[wave] retry {attempt}/{FETCH_ATTEMPTS - 1} {relpath}: {type(error).__name__}: {error}",
                    flush=True,
                )
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

    def _download(self) -> Path:
        """Stage the selected packages, resuming from the object-storage cache after an eviction.

        The release is 151 GB and a pod is preempted within hours, so the stage checkpoints each
        package directory in object storage as soon as it is complete and mirrors the cached ones back
        on the next attempt; a restart costs the packages that were in flight, not the whole release.
        """
        root = Path(tempfile.mkdtemp(prefix="programgym-upstream-"))
        # Each file is a separate HTTP request; the hub client's default timeout retries a slow one forever.
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
        # The Xet client stalls part-way through this release inside an Iris pod; plain HTTP keeps moving.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        groups = self._selected_packages()
        started = time.time()
        fs, cache = (
            fsspec.core.url_to_fs(self._cache_prefix, skip_instance_cache=True)
            if self._cache_prefix
            else (None, None)
        )
        print(f"[wave] staging {len(groups)} packages", flush=True)
        restored = 0
        for index, (name, entries) in enumerate(sorted(groups.items()), start=1):
            directory = root / name
            # The marker lives beside the package, never inside it: the archive is a tar of the directory.
            marker = f"{cache}/{COMPLETE_MARKERS}/{name}" if cache is not None else None
            if fs is not None and fs.exists(marker):
                for remote in fs.find(f"{cache}/{name}"):
                    relative = remote.split(f"{cache}/{name}/", 1)[1]
                    if relative.rsplit("/", 1)[-1] == COMPLETE_MARKER:
                        continue
                    target = directory / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with fs.open(remote, "rb") as source, target.open("wb") as sink:
                        shutil.copyfileobj(source, sink)
                restored += 1
                print(f"[wave] restored {name} ({index}/{len(groups)}) in {round(time.time() - started)}s", flush=True)
                continue
            delay = FETCH_BACKOFF_SECONDS
            for attempt in range(1, FETCH_ATTEMPTS + 1):
                try:
                    with ThreadPoolExecutor(max_workers=self._workers) as pool:
                        list(pool.map(lambda relpath: self._fetch_file(relpath, root), [entry.path for entry in entries]))
                    break
                except (httpx.HTTPError, OSError) as error:
                    if attempt == FETCH_ATTEMPTS:
                        raise
                    print(
                        f"[wave] retry package {name} ({attempt}/{FETCH_ATTEMPTS - 1}): "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )
                    time.sleep(delay)
                    delay *= 2
            if fs is not None:
                for path in sorted(directory.rglob("*")):
                    if not path.is_file():
                        continue
                    remote = f"{cache}/{name}/{path.relative_to(directory).as_posix()}"
                    with path.open("rb") as source, fs.open(remote, "wb") as sink:
                        shutil.copyfileobj(source, sink)
                with fs.open(marker, "wb") as sink:
                    sink.write(b"complete\n")
            print(f"[wave] staged {name} ({index}/{len(groups)}) in {round(time.time() - started)}s", flush=True)
        print(f"[wave] restored {restored} of {len(groups)} packages from cache", flush=True)
        files, total = _staged_files(root)
        print(f"[wave] staged {files} files / {total} bytes in {round(time.time() - started)}s", flush=True)
        return root

    def _packages(self) -> list[Path]:
        if self._root is None:
            self._root = self._download()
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
            RemoteFile(relpath=f"tasks/{package.name}.tar.gz", open=partial(_package_archive_stream, package))
            for package in packages
        ]


def _newest_catalog(results_prefix: str) -> str | None:
    """The newest catalog snapshot under the results prefix, so a stage never resumes from a stale copy."""
    prefix = results_prefix.rstrip("/")
    fs, path = fsspec.core.url_to_fs(prefix, skip_instance_cache=True)
    if not fs.exists(path):
        return None
    names = fs.ls(path, detail=False)
    snapshots = sorted(name for name in names if re.search(r"/atlas_v2-\d+\.db$", name))
    if snapshots:
        return f"s3://{snapshots[-1]}" if prefix.startswith("s3://") else snapshots[-1]
    plain = f"{prefix}/atlas_v2.db"
    return plain if fs.exists(plain) else None


def copy(uri: str, path: Path, *, upload: bool) -> None:
    fs, remote = fsspec.core.url_to_fs(uri, skip_instance_cache=True)
    if upload:
        with path.open("rb") as source, fs.open(remote, "wb") as sink:
            sink.write(source.read())
        return
    with fs.open(remote, "rb") as source, path.open("wb") as sink:
        sink.write(source.read())


def declared_profile(
    *, source_id: str, tasks: Sequence[TaskSpec], probe: Any, sample_size: int
) -> ProfileSelection:
    """Stamp the declared sizing on every task instead of probing a sample."""
    del probe, sample_size
    sized = [
        stamp_sandbox_sizing(task, {SandboxRole.AGENT: DECLARED_SIZING, SandboxRole.GRADER: DECLARED_SIZING})
        for task in tasks
    ]
    if not sized:
        raise ValueError(f"{source_id}: declared profile requires at least one task")
    return ProfileSelection(tasks=sized)


USER_SETUP_TOKENS = ("useradd", "adduser", "chown", "usermod")
"""Setup commands that need a uid the pod's user namespace does not map; the trial runs as root."""


def _drop_user_setup(data: bytes) -> bytes:
    """Replace a user-creation or chown command with a no-op so a root trial can finish its setup.

    A LOCAL machine runs an OCI image as root, and the bubblewrap user namespace maps no uid for the
    package's own ``agent`` user, so ``chown``/``useradd`` exit 1. The step only exists to run commands
    as that user, which the trial does not do.
    """
    lines = data.decode("utf-8", errors="replace").splitlines(keepends=True)
    rewritten = [
        ":" + ("\n" if line.endswith("\n") else "")
        if any(token in line for token in USER_SETUP_TOKENS) and not line.rstrip("\n").endswith("\\")
        else line
        for line in lines
    ]
    return "".join(rewritten).encode()


def _without_user_scripts(spec: TaskCompendiumSpec) -> TaskCompendiumSpec:
    """Rewrite the inline setup scripts a LOCAL trial runs as root."""
    resources = spec.resources
    groups = {
        name: tuple(
            resource.model_copy(
                update={
                    "source":
                    InlineFile(
                        content_base64=base64.b64encode(
                            _drop_user_setup(base64.b64decode(resource.source.content_base64))
                        ).decode()
                    )
                    if isinstance(resource.source, InlineFile) and resource.path.endswith(".sh")
                    else resource.source
                }
            )
            for resource in getattr(resources, name)
        )
        for name in ("all", "worker", "oracle", "verifier")
    }
    return spec.model_copy(update={"resources": resources.model_copy(update=groups)})


def _relax_for_local(environment: Any) -> Any:
    """The environment as the LOCAL backend can honor: no disk quota and root only."""
    return environment.model_copy(update={"storage_mb": None, "execution_user": None})


def local_trial_task(task: TaskSpec) -> TaskSpec:
    """The trial copy of a row: the same image, commands and egress cutoff, without a disk size or user.

    LOCAL enforces no disk quota (#14048 is still open) and runs an OCI image as root only, so the
    trial that starts inside this pod carries the environment the backend can actually run. Setup
    keeps its network and the machine loses it before the oracle or grader runs, exactly as a Daytona
    grader receives it; the catalog row keeps the declared user and disk size.
    """
    raw = task.grader_config[TASKCOMPENDIUM_SPEC_KEY]
    spec = TaskCompendiumSpec.model_validate(raw)
    updates: dict[str, Any] = {
        "environment_requirements": _relax_for_local(spec.environment_requirements),
    }
    placement = getattr(spec.grader, "placement", None)
    if isinstance(placement, GraderMachine):
        updates["grader"] = spec.grader.model_copy(
            update={"placement": placement.model_copy(update={"environment": _relax_for_local(placement.environment)})}
        )
    grader_config = dict(task.grader_config)
    stamped = _without_user_scripts(spec.model_copy(update=updates))
    grader_config[TASKCOMPENDIUM_SPEC_KEY] = stamped.model_dump(mode="json")
    return replace(task, grader_config=grader_config)


class CappedControlExecutor:
    """Cap the sandboxes one wave holds and report each chunk's outcome as it lands.

    The stage runs its whole sample in one call and says nothing until it returns, so a control that
    stalls is invisible for hours. Chunking keeps the machine count at the cap and prints a chunk's
    pass and fail counts with the tasks that failed.
    """

    def __init__(
        self,
        inner: TaskCompendiumControlExecutor,
        *,
        max_sandboxes: int,
        prepare: Callable[[TaskSpec], TaskSpec] | None = None,
        chunk_size: int | None = None,
        only_tasks: frozenset[str] = frozenset(),
    ) -> None:
        self._inner = inner
        self._cap = max_sandboxes
        self._prepare = prepare
        self._chunk_size = chunk_size
        self._only_tasks = only_tasks

    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: Any,
        max_concurrency: int,
    ) -> Any:
        if self._only_tasks:
            wanted = {task.task_id for task in tasks} & set(self._only_tasks)
            tasks = [task for task in tasks if task.task_id in wanted]
            print(f"[controls] restricted to {len(tasks)} tasks: {sorted(wanted)}", flush=True)
        if self._prepare is not None:
            tasks = [self._prepare(task) for task in tasks]
        chunk = self._chunk_size or max(1, self._cap)
        started = time.time()
        tested = noop = oracle_tested = oracle_passed = 0
        failures: list[Any] = []
        for offset in range(0, len(tasks), chunk):
            batch = tasks[offset : offset + chunk]
            result = self._inner.run_controls(
                tasks=batch,
                env_output=env_output,
                backend=backend,
                control_mode=control_mode,
                max_concurrency=min(max_concurrency, self._cap),
            )
            tested += result.controls_tested
            noop += result.noop_false_positives
            oracle_tested += result.oracle_tested
            if result.oracle_pass_rate is not None and result.oracle_tested:
                oracle_passed += round(result.oracle_pass_rate * result.oracle_tested)
            failures.extend(result.failures)
            done = min(offset + chunk, len(tasks))
            print(
                f"[controls] {done}/{len(tasks)} rows, elapsed={round(time.time() - started)}s, "
                f"tested+={result.controls_tested}, noop_fp+={result.noop_false_positives}, "
                f"oracle+={result.oracle_tested}, chunk_failures={[f.task_id for f in result.failures][:8]}",
                flush=True,
            )
        return runtime_stage.ControlRunResult(
            controls_tested=tested,
            noop_false_positives=noop,
            oracle_tested=oracle_tested,
            oracle_pass_rate=(oracle_passed / oracle_tested) if oracle_tested else None,
            failures=failures,
        )


def _record_local_backend() -> None:
    """Name LOCAL as the backend in the runtime receipt, which otherwise quotes the dedup metadata."""
    inner = runtime_stage._commit_runtime_outcome

    def commit(**kwargs: Any) -> Any:
        kwargs["backend"] = Backend.LOCAL.value
        return inner(**kwargs)

    runtime_stage._commit_runtime_outcome = commit


def _force_reconvert(db: LocalAtlasDb) -> None:
    """Revoke convert and everything after it, so a changed converter actually re-runs.

    The declaration digests deliberately leave a converter change out of the drift baseline: Atlas
    serves the tasks a source already converted. A lane that repairs the converter therefore has to
    say so explicitly.
    """
    receipts = db.get_valid_receipts(SOURCE_ID)
    if StageName.CONVERT not in receipts:
        return
    with db.transaction() as tx:
        tx.revoke_stages(
            source_id=SOURCE_ID,
            stages=list(DOWNSTREAM_CASCADE[StageName.CONVERT]) + [StageName.CONVERT],
            revoked_by_stage="lane",
            revoked_reason="converter repair; reconvert on purpose",
        )
    print("[wave] revoked convert and downstream receipts for a deliberate reconversion", flush=True)


def _same_commit(spec_commit_sha: str, main_commit_sha: str) -> bool:
    """The wave's spec commit is its own main commit, so promotion depends on the recorded commits."""
    return spec_commit_sha == main_commit_sha


def production_deps(
    raw: dict,
    storage_root: str,
    *,
    backend: str,
    daytona_key: str | None,
    max_sandboxes: int,
    with_probe: bool,
    packages: int,
    context_limit_mb: float,
    only_controls: tuple[str, ...] = (),
) -> PerSourceDeps:
    """Wire the production boundaries for one source, as ``atlas_v2.iris_worker`` does."""
    chat_client = OpenAIChatClient(
        base_url=LLM_BASE_URL, token=require_secret("TOGETHER_API_KEY"), timeout=GLM_REQUEST_TIMEOUT
    )
    llm_client = OpenAICompatibleLlmClient(
        base_url=LLM_BASE_URL, api_key=require_secret("TOGETHER_API_KEY"), transport=chat_client
    )
    local_factory = LocalMachineFactory()

    if backend == Backend.LOCAL.value:
        env_builder: Any = LocalEnvBuilder()
        start_prober: Any = LocalStartProber(local_factory)
        control_context = lambda: ShellboxContext((local_factory,))  # noqa: E731
        prepare = local_trial_task
    else:
        assert daytona_key is not None
        factory = DaytonaConnection(api_key=daytona_key).client_factory()
        from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415

        daytona_machines = DaytonaMachineFactory(client_factory=factory)
        env_builder = DaytonaEnvBuilder(DaytonaSdkBuildBackend(client_factory=factory))
        start_prober = DaytonaStartProber(daytona_machines)
        control_context = lambda: ShellboxContext(  # noqa: E731
            (ShellSimMachineFactory(), daytona_machines, LocalMachineFactory())
        )
        prepare = None

    control_executor = TaskCompendiumControlExecutor(
        controls_by_source={
            source_id: source.config.controls for source_id, source in raw.items() if source.config.controls is not None
        },
        open_machines=control_context,
        judge_connection=JudgeConnection(LLM_BASE_URL, require_secret("TOGETHER_API_KEY"), default_model=MODEL_ID),
    )
    capped_executor = CappedControlExecutor(
        control_executor,
        max_sandboxes=max_sandboxes,
        prepare=prepare,
        only_tasks=frozenset(only_controls),
    )
    return PerSourceDeps(
        store=open_object_store(storage_root),
        license_fetcher=DeclarationLicenseFetcher(raw),
        upstream_fetcher=RepositoryPackageFetcher(
            REPO,
            REVISION,
            packages=packages,
            context_limit_mb=context_limit_mb,
            cache_prefix=f"{storage_root.rstrip('/')}/upstream/{REVISION}",
        ),
        env_builder=env_builder,
        start_prober=start_prober,
        runtime_runner=capped_executor,
        triage_judge=RuntimeFailureTriageJudge(llm_client, model_pin=MODEL_ID),
        qc_judge=QcPanelJudge(chat_client, model_id=MODEL_ID),
        decontaminator=open_datakit_decontaminator(
            keys_artifact=DECON_KEYS, storage_root=storage_root, text_field="prompt"
        ),
        row_converter=MainRecipeRowConverter(
            raw, blobs=ContentAddressedBlobs(f"{storage_root.rstrip('/')}/resources")
        ),
        sandbox_probe=(
            ControlsSandboxProbe(capped_executor.run_controls, backend=backend, max_concurrency=max_sandboxes)
            if with_probe
            else None
        ),
        storage_root=storage_root,
        git_ancestor_fn=_same_commit,
    )


@click.command()
@click.option("--stop-after", required=True, help="Last stage this phase runs.")
@click.option("--storage-root", required=True)
@click.option("--results-prefix", required=True)
@click.option("--spec-commit-sha", required=True)
@click.option("--worker-commit-sha", required=True)
@click.option("--backend", type=click.Choice(["daytona", "local"]), default="local", show_default=True)
@click.option("--max-sandboxes", default=2, show_default=True, type=int)
@click.option("--control-sample", default=0, show_default=True, type=int, help="0 tests every retained task.")
@click.option("--no-profile", is_flag=True, help="Stamp the declared sizing instead of probing a sample.")
@click.option(
    "--reconvert",
    is_flag=True,
    help="Revoke the convert receipt and its downstream stages before running; a converter version bump alone never does.",
)
@click.option("--no-probe", is_flag=True, help="Refuse to profile instead of creating sandboxes.")
@click.option("--no-start-probes", is_flag=True, help="Skip the Stage 5 live start probe.")
@click.option("--packages", default=0, show_default=True, type=int, help="Stage only the first N packages; 0 stages all.")
@click.option(
    "--only-control",
    "only_controls",
    multiple=True,
    help="Restrict the control sample to these task ids; repeat for each.",
)
@click.option(
    "--context-limit-mb",
    default=0.0,
    show_default=True,
    type=float,
    help="Keep only packages whose largest file is at most this many MiB; 0 keeps all.",
)
def main(
    stop_after: str,
    storage_root: str,
    results_prefix: str,
    spec_commit_sha: str,
    worker_commit_sha: str,
    backend: str,
    max_sandboxes: int,
    control_sample: int,
    no_profile: bool,
    reconvert: bool,
    no_probe: bool,
    no_start_probes: bool,
    packages: int,
    context_limit_mb: float,
    only_controls: tuple[str, ...],
) -> None:
    """Run one phase and record the run catalog and its status under ``results_prefix``."""
    local_dir = Path(tempfile.mkdtemp(prefix="programgym-wave-"))
    local_db = local_dir / "atlas_v2.db"
    db_uri = f"{results_prefix.rstrip('/')}/atlas_v2.db"
    status_uri = f"{results_prefix.rstrip('/')}/status.json"
    resume_uri = _newest_catalog(results_prefix)
    if resume_uri is not None:
        copy(resume_uri, local_db, upload=False)
        print(f"[wave] resumed catalog {resume_uri} ({local_db.stat().st_size} bytes)", flush=True)

    raw = {SOURCE_ID: all_sources()[SOURCE_ID]}
    spec = convert_rl_data_source(raw[SOURCE_ID], spec_commit_sha=spec_commit_sha)
    if no_profile:
        convert_stage.profile_source_environments = declared_profile
    if backend == Backend.LOCAL.value:
        atlas_runner.run_build_env = functools.partial(
            build_env_stage.run_build_env, admission_profiles=LOCAL_ADMISSION_PROFILES
        )
        _record_local_backend()
    if control_sample > 0:
        atlas_runner.run_runtime_check = functools.partial(runtime_stage.run_runtime_check, sample_size=control_sample)
    task_controls.ORACLE_TIMEOUT = max(task_controls.ORACLE_TIMEOUT, DECLARED_TURN_TIMEOUT * 4)

    daytona_key = require_secret(DAYTONA_KEY_ENV) if backend == Backend.DAYTONA.value else None
    deps = production_deps(
        raw,
        storage_root,
        backend=backend,
        daytona_key=daytona_key,
        max_sandboxes=max_sandboxes,
        with_probe=not no_probe,
        packages=packages,
        context_limit_mb=context_limit_mb,
        only_controls=only_controls,
    )
    if no_start_probes:
        deps = replace(deps, start_prober=None)
    db = LocalAtlasDb(str(local_db))
    if reconvert:
        _force_reconvert(db)
    state: dict = {
        "phase": stop_after,
        "iris_job_id": os.environ.get("IRIS_JOB_ID"),
        "source_id": SOURCE_ID,
        "spec_commit_sha": spec_commit_sha,
        "worker_commit_sha": worker_commit_sha,
        "backend": backend,
        "max_sandboxes": max_sandboxes,
        "control_sample": control_sample or "all",
        "packages": packages or "all",
        "context_limit_mb": context_limit_mb,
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
    db.close()
    snapshot_uri = f"{results_prefix.rstrip('/')}/atlas_v2-{int(time.time())}.db"
    copy(snapshot_uri, local_db, upload=True)
    copy(db_uri, local_db, upload=True)
    print(
        f"[wave] catalog snapshot {snapshot_uri} receipts={len(db.get_valid_receipts(SOURCE_ID))}",
        flush=True,
    )
    status = local_dir / "status.json"
    status.write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
    copy(status_uri, status, upload=True)
    print(f"[wave] catalog {db_uri} status {status_uri}", flush=True)
    if "failed" in state:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
