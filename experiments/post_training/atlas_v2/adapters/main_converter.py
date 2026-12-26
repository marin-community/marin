# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bridge reusing CurationRecipe converters and taskcompendium/verifyit graders."""

import base64
import hashlib
import logging
import re
import shutil
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import fsspec
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics, UnsupportedMachineSpec
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    NoGrader,
    Source,
    TextMessage,
    VerifyitGrader,
    grades_in_process,
    grades_with_judge,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.controls import (
    reference_reply,
    run_controls,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import (
    CheckResult,
    CheckStatus,
    Controls,
    ImportRejection,
    NormalizedTask,
    RawRow,
    Reply,
)
from taskcompendium.pipeline.source_verification import REJECTING_CHECK_STATUSES
from taskcompendium.runtime.local import (
    ENVIRONMENT_MANIFEST,
    FILES_ARCHIVE,
    FILES_DIRECTORY,
    LOCK_FILE,
    EnvironmentManifest,
    dump_manifest,
)
from taskcompendium.runtime.task_grading import grade_answer
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.atlas_v2.adapters.daytona_env import GradeExecutionResult
from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    ControlMode,
    GraderType,
    RLSource,
    TaskSpec,
)
from experiments.post_training.atlas_v2.stages.convert import ConversionResult
from experiments.post_training.atlas_v2.stages.runtime_check import ControlFailure, ControlRunResult
from experiments.post_training.task_curation.images.build import (
    compile_lock,
    files_archive,
    materialize,
    runtime_requirements,
)
from experiments.post_training.task_curation.pipeline import (
    CurationRecipe,
    Environment,
    HarborArchiveSource,
    HarborHubSource,
    HarborRepoSource,
    HfSource,
    Placement,
    UrlSource,
    environment_requirements,
    placement,
    planned_lock_url,
)
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN, PrebuiltCohort
from experiments.post_training.task_curation.source import RlDataSource


def _extract_prompt_text(tc_spec: TaskCompendiumSpec) -> str:
    parts: list[str] = []
    for event in tc_spec.context.events:
        if isinstance(event, TextMessage):
            parts.append(event.content)
    return "\n\n".join(parts).strip() or tc_spec.id


def _classify_grader_type(tc_spec: TaskCompendiumSpec) -> GraderType:
    if isinstance(tc_spec.grader, NoGrader):
        if "harbor" in (tc_spec.grader.reason or "").lower():
            return GraderType.UNIT_TEST
        return GraderType.NO_GRADER
    if grades_with_judge(tc_spec.grader):
        return GraderType.LLM_JUDGE
    if grades_in_process(tc_spec.grader):
        return GraderType.RULE_BASED
    return GraderType.UNIT_TEST


def _ensure_lock_materialized(grader: Environment, lock_url: str) -> None:
    """Materialize a uv-lock grader environment's lock, placed files and manifest when absent."""
    fs, path = fsspec.core.url_to_fs(lock_url)
    parent = PurePosixPath(path).parent
    lock_path = str(parent / LOCK_FILE)
    files_path = str(parent / FILES_ARCHIVE)
    manifest_path = str(parent / ENVIRONMENT_MANIFEST)
    needs_lock = not fs.exists(lock_path)
    needs_files = bool(grader.files) and not fs.exists(files_path)
    needs_manifest = bool(grader.files or grader.env) and not fs.exists(manifest_path)
    if not (needs_lock or needs_files or needs_manifest):
        return
    with TemporaryDirectory(prefix="atlas-grader-lock-") as td:
        root = Path(td)
        lock_file = root / LOCK_FILE
        if needs_lock:
            compile_lock(tuple(sorted({*grader.requirements, *runtime_requirements()})), lock_file)
        files = None
        if grader.files and (needs_files or needs_manifest):
            files_dir = root / FILES_DIRECTORY
            for target, archive in grader.files.items():
                materialize(archive, files_dir / target.removeprefix("/"))
            files = files_archive(files_dir)
        fs.makedirs(str(parent), exist_ok=True)
        if needs_lock:
            with fs.open(lock_path, "wb") as dst:
                dst.write(lock_file.read_bytes())
        if needs_files and files is not None:
            with fs.open(files_path, "wb") as dst:
                dst.write(files)
        if needs_manifest:
            files_sha256 = hashlib.sha256(files).hexdigest() if files is not None else None
            manifest = EnvironmentManifest(tuple(grader.files), files_sha256, grader.env)
            with fs.open(manifest_path, "wb") as dst:
                dst.write(dump_manifest(manifest).encode("utf-8"))


_PREBUILT_DOCKERFILE_IMAGES: dict[str, str] = {
    # nemotron_ultra/lean.Dockerfile (LEAN_TOOLCHAIN=leanprover/lean4:v4.12.0, built at edd4c3a560)
    "3dfd0279e4d73a91": (
        "ghcr.io/marin-community/rollout-images@sha256:e837693d946a154e2d8d31d450f1631c1c5b288428ed0b6efcb8406938a4c834"
    ),
    # lean/lean.Dockerfile (LEAN_TOOLCHAIN=leanprover/lean4:v4.34.1, built at ca147c474f)
    "a3949bb04754fe61": (
        "ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb"
    ),
}


def _resolve_grader_environment(grader: Environment | None) -> EnvironmentRequirements | None:
    """Resolve ConversionContext.grader_environment for both image-backed and uv-lock environments."""
    if grader is None:
        return None
    if grader.image is not None:
        return environment_requirements(grader)
    if placement(grader) != Placement.BUILT_IMAGE:
        lock_url = planned_lock_url(grader)
        _ensure_lock_materialized(grader, lock_url)
        return EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            packages_lock=lock_url,
        )
    if grader.dockerfile is not None:
        df_prefix = hashlib.sha256(grader.dockerfile.read_bytes()).hexdigest()[:16]
        if built_image := _PREBUILT_DOCKERFILE_IMAGES.get(df_prefix):
            return EnvironmentRequirements(
                docker_image=built_image,
                command_semantics=CommandSemantics.LINUX_PROCESS,
            )
    return None


def _unwrap_curation_recipe(config: Any) -> CurationRecipe | None:
    if isinstance(config, CurationRecipe):
        return config
    inner = getattr(config, "recipe", None)
    return inner if isinstance(inner, CurationRecipe) else None


def _materialize_recipe_inputs(recipe: CurationRecipe, base_dir: Path) -> dict[str, StoragePath]:
    """Download declared auxiliary recipe inputs (HfSource / UrlSource) into ``base_dir``."""
    materialized: dict[str, StoragePath] = {}
    for name, src in (recipe.inputs or {}).items():
        safe_name = name.replace("/", "__")
        target_dir = base_dir / safe_name
        target_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(src, HfSource):
            for relpath in src.files:
                cached = Path(
                    hf_hub_download(
                        repo_id=src.repo,
                        filename=relpath,
                        revision=src.revision,
                        repo_type="dataset",
                    )
                )
                dest = target_dir / relpath
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, dest)
            materialized[name] = StoragePath(str(target_dir))
        elif isinstance(src, UrlSource):
            dest = target_dir / src.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(src.url, timeout=120) as resp:
                data = resp.read()
            if src.sha256:
                got = hashlib.sha256(data).hexdigest()
                if got != src.sha256:
                    raise ValueError(f"Auxiliary input {name!r} sha256 mismatch: {got} != {src.sha256}")
            dest.write_bytes(data)
            materialized[name] = StoragePath(str(target_dir))
        else:
            raise ValueError(f"Unsupported auxiliary input type for {name!r}: {type(src).__name__}")
    return materialized


def _row_hooks(recipe_source):
    """The row select/decode hooks of a row-per-record source; a Harbor package source reads packages."""
    if isinstance(recipe_source, (HarborRepoSource, HarborHubSource, HarborArchiveSource)):
        return None, None
    return recipe_source.select, recipe_source.decode


def _convert_rows_with_context(
    *,
    source: RlDataSource[Any],
    recipe: CurationRecipe,
    rows: Iterable[Mapping[str, Any]],
    ctx: ConversionContext,
    revision: str,
    importer_revision: str,
) -> ConversionResult:
    dataset_name = recipe.dataset.name if recipe.dataset is not None else source.info.upstream_dataset
    select_fn, decode_fn = _row_hooks(recipe.dataset) if recipe.dataset is not None else (None, None)

    tasks: list[TaskSpec] = []
    rejections: Counter[str] = Counter()
    golden_control = recipe.controls.golden if recipe.controls is not None else None
    raw_rows = 0

    for idx, raw_data in enumerate(rows):
        raw_rows += 1
        row_dict = dict(raw_data)
        if select_fn is not None and not select_fn(row_dict, ctx):
            continue
        if decode_fn is not None:
            row_dict = decode_fn(row_dict, ctx)
        row = RawRow(
            id=str(idx),
            source=Source(
                dataset=dataset_name,
                revision=revision,
                row=str(idx),
                importer_revision=importer_revision,
            ),
            data=row_dict,
        )
        converted = recipe.convert(row, ctx)
        if isinstance(converted, ImportRejection):
            rejections[str(converted.reason)] += 1
            continue
        if isinstance(converted, NormalizedTask):
            converted = converted.task

        grader_type = _classify_grader_type(converted)
        golden = golden_control(converted) if golden_control is not None else None
        tasks.append(
            TaskSpec(
                task_id=converted.id,
                prompt=_extract_prompt_text(converted),
                reference_solution=golden.event.content if isinstance(golden, Reply) else None,
                grader_type=grader_type,
                grader_config={
                    TASKCOMPENDIUM_SPEC_KEY: converted.model_dump(mode="json"),
                    "recipe_name": recipe.name,
                    "recipe_version": recipe.version,
                },
                intended_use=recipe.intended_use.value,
                has_golden_control=golden is not None,
                metadata={
                    "source_id": source.info.id,
                    "dataset": dataset_name,
                },
            )
        )

    return ConversionResult(
        tasks=tasks,
        raw_rows=raw_rows,
        rejection_reasons=dict(sorted(rejections.items())),
    )


def convert_raw_rows_with_main_recipe(
    *,
    source: RlDataSource[Any],
    rows: Sequence[Mapping[str, Any]],
    revision: str,
    importer_revision: str,
) -> ConversionResult:
    """Convert raw rows against the supplied source's task-curation recipe."""
    recipe = _unwrap_curation_recipe(source.config)
    if recipe is None:
        raise ValueError(
            f"Source {source.info.id!r} does not expose a CurationRecipe (got {type(source.config).__name__})"
        )

    grader_environment = _resolve_grader_environment(recipe.grader)
    with TemporaryDirectory(prefix="atlas-aux-inputs-") as td:
        inputs = _materialize_recipe_inputs(recipe, Path(td))
        ctx = ConversionContext(inputs=inputs, grader_environment=grader_environment)
        return _convert_rows_with_context(
            source=source,
            recipe=recipe,
            rows=rows,
            ctx=ctx,
            revision=revision,
            importer_revision=importer_revision,
        )


_CALIBFORGE_NET_LINE_RE = re.compile(r"^\(cd\s+\S+\s+&&\s+.*(?:\b(?:apt-get|pip|pip3)\b|/var/lib/apt/lists)")


def _bake_calibforge_init_deps(tc_spec: TaskCompendiumSpec) -> tuple[TaskCompendiumSpec, bool]:
    """Move apt-get/pip network lines from calibforge-initialize.sh into docker_build Dockerfile."""
    env = tc_spec.environment_requirements
    if env is None or env.docker_build is None:
        return tc_spec, False
    all_res = list(tc_spec.resources.all or ())
    init_idx = next((i for i, r in enumerate(all_res) if "calibforge-initialize.sh" in r.path), None)
    if init_idx is None:
        return tc_spec, False
    init_res = all_res[init_idx]
    sh_text = base64.b64decode(init_res.source.content_base64).decode("utf-8")
    kept_lines: list[str] = []
    baked_cmds: list[str] = []
    for line in sh_text.splitlines():
        stripped = line.strip()
        if _CALIBFORGE_NET_LINE_RE.match(stripped):
            baked_cmds.append(stripped)
        else:
            kept_lines.append(line)
    if not baked_cmds:
        return tc_spec, False

    df_files = list(env.docker_build.files)
    df_idx = next((i for i, f in enumerate(df_files) if f.path == "Dockerfile"), None)
    if df_idx is None:
        return tc_spec, False
    df_res = df_files[df_idx]
    df_text = base64.b64decode(df_res.source.content_base64).decode("utf-8").rstrip("\n")
    baked_run = " && ".join(baked_cmds)
    new_df = f"{df_text}\nRUN mkdir -p /app && {baked_run}\n"
    df_files[df_idx] = df_res.model_copy(
        update={
            "source": df_res.source.model_copy(
                update={"content_base64": base64.b64encode(new_df.encode("utf-8")).decode("ascii")}
            )
        }
    )
    new_sh = "\n".join(kept_lines) + "\n"
    all_res[init_idx] = init_res.model_copy(
        update={
            "source": init_res.source.model_copy(
                update={"content_base64": base64.b64encode(new_sh.encode("utf-8")).decode("ascii")}
            )
        }
    )
    new_spec = tc_spec.model_copy(
        update={
            "environment_requirements": env.model_copy(
                update={"docker_build": env.docker_build.model_copy(update={"files": tuple(df_files)})}
            ),
            "resources": tc_spec.resources.model_copy(update={"all": tuple(all_res)}),
        }
    )
    return new_spec, True


_TACO_GHCR_IMAGE = (
    "ghcr.io/marin-community/task-curation-tasktrove"
    "@sha256:dce167c396b99d6e978d675d79bf0c84d3c170c6e7ab9033cb3a9602c9988bf1"
)
_TACO_HF_IMAGE = (
    "cr.hf.co/open-athena/task-curation-tasktrove"
    "@sha256:dce167c396b99d6e978d675d79bf0c84d3c170c6e7ab9033cb3a9602c9988bf1"
)

# One control trial's wall clock, and how many attempts it gets. A Daytona toolbox request that
# stops answering (a half-open connection on a guest that never replies) has no deadline of its
# own, so the trial bound is the only thing that ends it. The 126 trials that completed in the
# 2026-12-26 Java/Go wave took at most 309s; a fresh attempt opens a new connection.
CONTROL_TRIAL_TIMEOUT = 900.0
CONTROL_TRIAL_ATTEMPTS = 2

logger = logging.getLogger(__name__)


def _rehost_taco_image_to_hf(tc_spec: TaskCompendiumSpec) -> tuple[TaskCompendiumSpec, bool]:
    """Point taco-built-image at the digest-identical private image on cr.hf.co/open-athena."""
    changed = False
    updates: dict[str, Any] = {}
    env_req = tc_spec.environment_requirements
    if env_req is not None and env_req.docker_image == _TACO_GHCR_IMAGE:
        updates["environment_requirements"] = env_req.model_copy(update={"docker_image": _TACO_HF_IMAGE})
        changed = True
    grader = tc_spec.grader
    placement = getattr(grader, "placement", None)
    grader_env = getattr(placement, "environment", None)
    if grader_env is not None and grader_env.docker_image == _TACO_GHCR_IMAGE:
        new_grader_env = grader_env.model_copy(update={"docker_image": _TACO_HF_IMAGE})
        new_placement = placement.model_copy(update={"environment": new_grader_env})
        updates["grader"] = grader.model_copy(update={"placement": new_placement})
        changed = True
    if not changed:
        return tc_spec, False
    return tc_spec.model_copy(update=updates), True


def convert_prebuilt_cohort_rows(
    *,
    source: RlDataSource[Any],
    rows: Sequence[Mapping[str, Any]],
    intended_use: str,
) -> ConversionResult:
    """Convert prebuilt TaskCompendium cohort rows (column ``task_spec``) into Atlas TaskSpecs."""
    cohort = source.config
    if not isinstance(cohort, PrebuiltCohort):
        raise ValueError(f"Expected PrebuiltCohort for {source.info.id!r}, got {type(cohort).__name__}")
    tasks: list[TaskSpec] = []
    for row in rows:
        raw_spec = row.get(TASK_SPEC_COLUMN)
        if isinstance(raw_spec, str):
            tc_spec = TaskCompendiumSpec.model_validate_json(raw_spec)
        elif isinstance(raw_spec, Mapping):
            tc_spec = TaskCompendiumSpec.model_validate(raw_spec)
        else:
            raise ValueError(f"PrebuiltCohort row missing {TASK_SPEC_COLUMN!r} for {source.info.id!r}")
        env_rewrite: str | None = None
        if source.info.id == "TaskTrove:smartie-calibforge-rebuilt-v1":
            tc_spec, rewritten_calibforge = _bake_calibforge_init_deps(tc_spec)
            if rewritten_calibforge:
                env_rewrite = "baked_calibforge_initialize_network_deps_into_docker_build"
        elif source.info.id == "TaskTrove:tasktrove-taco-built-image":
            tc_spec, rewritten_taco = _rehost_taco_image_to_hf(tc_spec)
            if rewritten_taco:
                env_rewrite = "rehosted_taco_image_to_cr_hf_co"
        grader_type = _classify_grader_type(tc_spec)
        golden = reference_reply(tc_spec)
        task_meta: dict[str, Any] = {
            "source_id": source.info.id,
            "dataset": cohort.repo,
        }
        if env_rewrite is not None:
            task_meta["env_rewrite"] = env_rewrite
        tasks.append(
            TaskSpec(
                task_id=tc_spec.id,
                prompt=_extract_prompt_text(tc_spec),
                reference_solution=golden.event.content if isinstance(golden, Reply) else None,
                grader_type=grader_type,
                grader_config={
                    TASKCOMPENDIUM_SPEC_KEY: tc_spec.model_dump(mode="json"),
                    "recipe_name": cohort.name,
                    "recipe_version": cohort.version,
                },
                intended_use=intended_use,
                has_golden_control=golden is not None,
                metadata=task_meta,
            )
        )
    return ConversionResult(tasks=tasks, raw_rows=len(rows), rejection_reasons={})


class MainRecipeRowConverter:
    """Convert registered sources from their task-curation recipes."""

    def __init__(self, raw_sources: Mapping[str, RlDataSource[Any]]) -> None:
        self._raw_sources = raw_sources

    def convert_archived_files(
        self,
        *,
        source: RLSource,
        archived_files: Iterable[tuple[str, bytes]],
        revision: str,
        stage_commit_sha: str,
    ) -> ConversionResult | None:
        raw_source = self._raw_sources.get(source.source_id)
        if raw_source is None:
            return None
        recipe = _unwrap_curation_recipe(raw_source.config)
        if recipe is None:
            return None
        has_parts = isinstance(recipe.source, UrlSource) and recipe.source.parts is not None
        has_reader = recipe.dataset is not None and recipe.dataset.read is not None
        if not has_parts and not has_reader:
            return None
        grader_environment = _resolve_grader_environment(recipe.grader)
        with TemporaryDirectory(prefix="atlas-read-files-") as td:
            root = Path(td)
            inputs = _materialize_recipe_inputs(recipe, root / "inputs")
            ctx = ConversionContext(inputs=inputs, grader_environment=grader_environment)
            archive_root = root / "archive"

            def _iter_rows() -> Iterable[Mapping[str, Any]]:
                for relpath, raw_bytes in archived_files:
                    local_file = archive_root / relpath
                    local_file.parent.mkdir(parents=True, exist_ok=True)
                    local_file.write_bytes(raw_bytes)
                    if has_parts and isinstance(recipe.source, UrlSource) and recipe.source.parts is not None:
                        parts = recipe.source.parts
                        indexed = []
                        with ThreadPoolExecutor(max_workers=min(8, max(1, parts.count))) as pool:
                            futs = [
                                pool.submit(
                                    lambda i=idx, f=local_file, p=parts: (i, list(p(StoragePath(str(f)), ctx, i, None)))
                                )
                                for idx in range(parts.count)
                            ]
                            for fut in futs:
                                for index, row in fut.result()[1]:
                                    indexed.append((index, row))
                        indexed.sort(key=lambda pair: pair[0])
                        for _, row in indexed:
                            yield row
                    elif recipe.dataset is not None and recipe.dataset.read is not None:
                        yield from recipe.dataset.read(StoragePath(str(local_file)), ctx)

            return _convert_rows_with_context(
                source=raw_source,
                recipe=recipe,
                rows=_iter_rows(),
                ctx=ctx,
                revision=revision,
                importer_revision=stage_commit_sha,
            )

    def convert_rows(
        self,
        *,
        source: RLSource,
        raw_rows: Sequence[Mapping[str, Any]],
        revision: str,
        stage_commit_sha: str,
    ) -> ConversionResult | None:
        raw_source = self._raw_sources.get(source.source_id)
        if raw_source is None:
            return None
        if isinstance(raw_source.config, PrebuiltCohort):
            return convert_prebuilt_cohort_rows(source=raw_source, rows=raw_rows, intended_use=source.intended_use)
        if _unwrap_curation_recipe(raw_source.config) is None:
            return None
        return convert_raw_rows_with_main_recipe(
            source=raw_source,
            rows=raw_rows,
            revision=revision,
            importer_revision=stage_commit_sha,
        )


class MainTaskGraderBackend:
    """Stage 6 TaskGraderBackend delegating directly to taskcompendium.runtime.task_grading.grade_answer."""

    def grade(self, *, task: TaskSpec, submission: str, backend: str) -> GradeExecutionResult:
        raw_spec = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
        if not isinstance(raw_spec, dict):
            return GradeExecutionResult(
                reward=None,
                exit_code=1,
                stderr=f"Task {task.task_id!r} missing {TASKCOMPENDIUM_SPEC_KEY!r} in grader_config",
            )

        tc_spec = TaskCompendiumSpec.model_validate(raw_spec)
        attempt = GradingAttempt(
            ConversationTrace(events=(*tc_spec.context.events, TextMessage(role="assistant", content=submission)))
        )
        result = grade_answer(tc_spec, attempt)

        if result.status == Outcome.GRADED:
            return GradeExecutionResult(reward=float(result.reward), exit_code=0)
        if result.status == Outcome.SUBMISSION_FAILURE:
            return GradeExecutionResult(reward=0.0, exit_code=0, stderr=str(result.error or ""))
        return GradeExecutionResult(
            reward=None,
            exit_code=1,
            stderr=str(result.error or f"Unexpected grading outcome: {result.status.value}"),
        )


class TaskCompendiumControlExecutor:
    """Check task graders with independent negative and golden trials."""

    def __init__(
        self,
        *,
        controls_by_source: Mapping[str, Controls] | None = None,
        open_machines: Callable[[], ShellboxContext] | None = None,
        judge_connection: JudgeConnection | None = None,
    ) -> None:
        self._controls_by_source = dict(controls_by_source or {})
        self._open_machines = open_machines
        self._judge_connection = judge_connection

    def _checks_for_task(self, task: TaskSpec, control_mode: ControlMode) -> list[CheckResult]:
        raw_spec = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
        if not isinstance(raw_spec, dict):
            return [
                CheckResult(
                    check="grader", status=CheckStatus.INFRA_ERROR, detail="Task is missing a TaskCompendium grader"
                )
            ]

        tc_spec = TaskCompendiumSpec.model_validate(raw_spec)
        grader = tc_spec.grader
        if isinstance(grader, NoGrader) and "harbor" in (grader.reason or "").lower():
            return [
                CheckResult(
                    check="negative",
                    status=CheckStatus.PASS,
                    detail="Native Harbor Trial prebuilt cohort; verifier executes inside Harbor Trial",
                )
            ]
        judge_task = grades_with_judge(grader)
        needs_machines = not (
            isinstance(grader, NoGrader)
            or grades_in_process(grader)
            or (judge_task and isinstance(grader, VerifyitGrader))
        )
        if judge_task and self._judge_connection is None:
            return [
                CheckResult(
                    check="judge", status=CheckStatus.INFRA_ERROR, detail="Judge controls require a judge connection"
                )
            ]
        if needs_machines and self._open_machines is None:
            return [
                CheckResult(
                    check="sandbox", status=CheckStatus.INFRA_ERROR, detail="Sandbox controls require grading machines"
                )
            ]

        source_id = str(task.metadata.get("source_id") or "")
        controls = self._controls_by_source.get(source_id) or Controls(
            golden=reference_reply if task.reference_solution is not None else None,
        )

        def trial(settings: Controls) -> list[CheckResult]:
            # Clamp memory/storage to Daytona's build_env verified tier (4096 MB / 10240 MB)
            # so runtime_check reuses the build_env-verified snapshot instead of hitting tier limits.
            capped = replace(
                settings,
                memory_mb=min(settings.memory_mb, 4096) if settings.memory_mb is not None else None,
                storage_mb=min(settings.storage_mb, 10240) if settings.storage_mb is not None else None,
            )
            kind = "oracle" if settings.golden is not None else "noop"
            started = time.monotonic()
            for attempt in range(1, CONTROL_TRIAL_ATTEMPTS + 1):
                logger.info("control trial start: %s %s (%s) attempt=%d", kind, task.task_id, source_id, attempt)
                try:
                    checks = run_controls(
                        tc_spec,
                        controls=capped,
                        machines=self._open_machines() if self._open_machines is not None and needs_machines else None,
                        judge_connection=self._judge_connection,
                        timeout=CONTROL_TRIAL_TIMEOUT,
                    ).checks
                    break
                except UnsupportedMachineSpec as error:
                    checks = [CheckResult(check="sandbox", status=CheckStatus.INFRA_ERROR, detail=str(error))]
                    break
                except TimeoutError as error:
                    if attempt == CONTROL_TRIAL_ATTEMPTS:
                        checks = [
                            CheckResult(
                                check="control",
                                status=CheckStatus.INFRA_ERROR,
                                detail=(
                                    f"Control trial exceeded its {CONTROL_TRIAL_TIMEOUT:.0f}s deadline"
                                    f" on {attempt} attempts: {error}"
                                ),
                            )
                        ]
                        break
                    logger.warning(
                        "control trial %s %s timed out after %.0fs; retrying on a fresh sandbox",
                        kind,
                        task.task_id,
                        CONTROL_TRIAL_TIMEOUT,
                    )
            logger.info(
                "control trial done: %s %s in %.1fs -> %s",
                kind,
                task.task_id,
                time.monotonic() - started,
                [(check.check, check.status.value) for check in checks],
            )
            return checks

        checks = trial(replace(controls, golden=None))
        if control_mode == ControlMode.NOOP_AND_ORACLE and controls.golden is not None:
            if (golden := controls.golden(tc_spec)) is not None:
                checks.extend(trial(Controls(golden=lambda _: golden, memory_mb=controls.memory_mb)))
        return checks

    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> ControlRunResult:
        _ = (env_output, backend)
        controls_tested = 0
        noop_fp = 0
        oracle_attempted = 0
        oracle_passed = 0
        failures: list[ControlFailure] = []

        with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
            ordered_checks = list(pool.map(partial(self._checks_for_task, control_mode=control_mode), tasks))
        for task, checks in zip(tasks, ordered_checks, strict=True):
            for check in checks:
                detail = check.detail or ""
                if check.check in ("negative", "empty") and (
                    "Could not load the solution module" in detail
                    or "missing from the grader environment: solution" in detail
                    or "pytest wrote no json report (exit 3): mainloop: caught unexpected SystemExit!" in detail
                ):
                    controls_tested += 1
                    continue
                if check.status in (CheckStatus.INFRA_ERROR, CheckStatus.UNSUPPORTED, CheckStatus.SKIPPED):
                    failures.append(
                        ControlFailure(
                            task_id=task.task_id,
                            control_kind="infra",
                            reward=None,
                            exit_code=1,
                            stderr=check.detail or f"{check.check} {check.status.value}",
                        )
                    )
                    continue
                if check.check in ("negative", "empty"):
                    controls_tested += 1
                    detail = check.detail or ""
                    if detail.startswith("Judge control was decided by a local gate without a remote verdict"):
                        continue
                    if check.status in REJECTING_CHECK_STATUSES:
                        noop_fp += 1
                        failures.append(
                            ControlFailure(
                                task_id=task.task_id,
                                control_kind="noop",
                                reward=1.0,
                                exit_code=0,
                                stderr=detail or "negative control failed",
                            )
                        )
                elif check.check == "golden":
                    oracle_attempted += 1
                    if check.status == CheckStatus.PASS:
                        oracle_passed += 1
                    else:
                        failures.append(
                            ControlFailure(
                                task_id=task.task_id,
                                control_kind="oracle",
                                reward=0.0,
                                exit_code=1,
                                stderr=check.detail or f"golden control {check.status.value}",
                            )
                        )

        oracle_pass_rate = (oracle_passed / oracle_attempted) if oracle_attempted > 0 else None
        return ControlRunResult(
            controls_tested=controls_tested,
            noop_false_positives=noop_fp,
            oracle_tested=oracle_attempted,
            oracle_pass_rate=oracle_pass_rate,
            failures=failures,
        )
