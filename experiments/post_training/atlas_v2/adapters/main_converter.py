# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bridge reusing CurationRecipe converters and taskcompendium/verifyit graders."""

import hashlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import fsspec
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
from taskcompendium.runtime.local import LOCK_FILE
from taskcompendium.runtime.task_grading import grade_answer
from verifyit.modes.grade_judge import JudgeConnection

from experiments.evaluation.preparation import EvaluationCorpusRecipe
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
from experiments.post_training.task_curation.images.build import built_environment, compile_lock
from experiments.post_training.task_curation.prebuilt import (
    TASK_SPEC_COLUMN,
    TASK_SPEC_SHA256_COLUMN,
    PrebuiltCohort,
    import_canonical_prebuilt,
)
from experiments.post_training.task_curation.pipeline import (
    CurationRecipe,
    Environment,
    Placement,
    environment_requirements,
    placement,
    planned_lock_url,
)
from experiments.post_training.task_curation.source import RlDataSource


def _extract_prompt_text(tc_spec: TaskCompendiumSpec) -> str:
    parts: list[str] = []
    for event in tc_spec.context.events:
        if isinstance(event, TextMessage):
            parts.append(event.content)
    return "\n\n".join(parts).strip() or tc_spec.id


def _classify_grader_type(tc_spec: TaskCompendiumSpec) -> GraderType:
    if isinstance(tc_spec.grader, NoGrader):
        return GraderType.NO_GRADER
    if grades_with_judge(tc_spec.grader):
        return GraderType.LLM_JUDGE
    if grades_in_process(tc_spec.grader):
        return GraderType.RULE_BASED
    return GraderType.UNIT_TEST


def _ensure_lock_materialized(grader: Environment, lock_url: str) -> None:
    """Compile and upload ``requirements.lock`` once when a uv-lock grader artifact is not yet built."""
    fs, path = fsspec.core.url_to_fs(lock_url)
    if fs.exists(path):
        return
    with TemporaryDirectory(prefix="atlas-grader-lock-") as td:
        lock_file = Path(td) / LOCK_FILE
        compile_lock(grader, lock_file)
        fs.makedirs(str(PurePosixPath(path).parent), exist_ok=True)
        with fs.open(path, "wb") as dst:
            dst.write(lock_file.read_bytes())


def _resolve_grader_environment(grader: Environment | None) -> EnvironmentRequirements | None:
    """Resolve ConversionContext.grader_environment for image, built-image and uv-lock environments."""
    if grader is None:
        return None
    if grader.image is not None:
        return environment_requirements(grader)
    if placement(grader) == Placement.BUILT_IMAGE:
        return environment_requirements(grader, built_environment(grader))
    lock_url = planned_lock_url(grader)
    _ensure_lock_materialized(grader, lock_url)
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        packages_lock=lock_url,
    )


def _atlas_task(
    converted: TaskCompendiumSpec,
    *,
    source_id: str,
    dataset: str,
    recipe_name: str,
    recipe_version: str,
    intended_use: str,
    golden: Reply | None,
) -> TaskSpec:
    """Map one TaskCompendium task onto the Atlas row that serves it."""
    return TaskSpec(
        task_id=converted.id,
        prompt=_extract_prompt_text(converted),
        reference_solution=golden.event.content if isinstance(golden, Reply) else None,
        grader_type=_classify_grader_type(converted),
        grader_config={
            TASKCOMPENDIUM_SPEC_KEY: converted.model_dump(mode="json"),
            "recipe_name": recipe_name,
            "recipe_version": recipe_version,
        },
        intended_use=intended_use,
        has_golden_control=golden is not None,
        metadata={"source_id": source_id, "dataset": dataset},
    )


def convert_canonical_cohort_rows(
    *,
    source: RlDataSource[PrebuiltCohort],
    rows: Sequence[Mapping[str, Any]],
) -> ConversionResult:
    """Read a published canonical cohort back as Atlas tasks.

    ``import_canonical_prebuilt`` validates every published row as a TaskSpec document and admits
    it unchanged; the Atlas conversion is the same row, so the document is re-validated here and a
    row whose recorded digest disagrees is refused instead of served.
    """
    config = source.config
    assert isinstance(config, PrebuiltCohort)
    tasks: list[TaskSpec] = []
    rejections: Counter[str] = Counter()
    for row in rows:
        document = row.get(TASK_SPEC_COLUMN)
        recorded = row.get(TASK_SPEC_SHA256_COLUMN)
        if not isinstance(document, str):
            rejections["missing_task_spec"] += 1
            continue
        if isinstance(recorded, str) and recorded and hashlib.sha256(document.encode()).hexdigest() != recorded:
            rejections["task_spec_digest_mismatch"] += 1
            continue
        try:
            converted = TaskCompendiumSpec.model_validate_json(document)
        except ValueError:
            rejections["invalid_task_spec"] += 1
            continue
        tasks.append(
            _atlas_task(
                converted,
                source_id=source.info.id,
                dataset=config.name,
                recipe_name=config.name,
                recipe_version=config.version,
                intended_use=config.intended_use.value,
                golden=None,
            )
        )
    return ConversionResult(tasks=tasks, raw_rows=len(rows), rejection_reasons=dict(sorted(rejections.items())))


def convert_raw_rows_with_main_recipe(
    *,
    source: RlDataSource[Any],
    rows: Sequence[Mapping[str, Any]],
    revision: str,
    importer_revision: str,
    raw_dir: Path | None = None,
) -> ConversionResult:
    """Convert raw rows against the supplied source's task-curation recipe."""
    if not isinstance(source.config, CurationRecipe):
        raise ValueError(
            f"Source {source.info.id!r} does not expose a CurationRecipe (got {type(source.config).__name__})"
        )

    recipe = source.config
    dataset_name = recipe.dataset.name if recipe.dataset is not None else source.info.upstream_dataset
    grader_environment = _resolve_grader_environment(recipe.grader)
    declared_inputs = dict(recipe.inputs or {})
    if declared_inputs and raw_dir is None:
        raise ValueError(
            f"Source {source.info.id!r} declares inputs {sorted(declared_inputs)}; the conversion needs "
            "the archived files they live beside"
        )
    ctx = ConversionContext(
        inputs={name: raw_dir for name in declared_inputs} if raw_dir is not None else {},
        grader_environment=grader_environment,
    )
    select_fn = getattr(recipe.dataset, "select", None) if recipe.dataset is not None else None
    decode_fn = getattr(recipe.dataset, "decode", None) if recipe.dataset is not None else None

    tasks: list[TaskSpec] = []
    rejections: Counter[str] = Counter()
    golden_control = recipe.controls.golden if recipe.controls is not None else None

    read_fn = getattr(recipe.dataset, "read", None) if recipe.dataset is not None else None
    if read_fn is not None:
        if raw_dir is None:
            raise ValueError(f"Source {source.info.id!r} declares a read over its archived files, not raw rows")
        rows = []
        for pattern in (str(name) for name in recipe.dataset.files):
            matched = sorted(raw_dir.glob(pattern)) if any(ch in pattern for ch in "*?[") else [raw_dir / pattern]
            present = [path for path in matched if path.exists()]
            if not present:
                raise ValueError(
                    f"Source {source.info.id!r} declares read input {pattern!r} but no archived file matches it"
                )
            for path in present:
                rows.extend(read_fn(path, ctx))

    for idx, raw_data in enumerate(rows):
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

        golden = golden_control(converted) if golden_control is not None else None
        tasks.append(
            _atlas_task(
                converted,
                source_id=source.info.id,
                dataset=dataset_name,
                recipe_name=recipe.name,
                recipe_version=recipe.version,
                intended_use=recipe.intended_use.value,
                golden=golden,
            )
        )

    return ConversionResult(
        tasks=tasks,
        raw_rows=len(rows),
        rejection_reasons=dict(sorted(rejections.items())),
    )


class MainRecipeRowConverter:
    """Convert registered sources from their task-curation recipes."""

    def __init__(self, raw_sources: Mapping[str, RlDataSource[Any]]) -> None:
        self._raw_sources = raw_sources

    def convert_rows(
        self,
        *,
        source: RLSource,
        raw_rows: Sequence[Mapping[str, Any]],
        revision: str,
        stage_commit_sha: str,
        raw_dir: Path | None = None,
    ) -> ConversionResult | None:
        raw_source = self._raw_sources.get(source.source_id)
        if raw_source is None:
            return None
        if isinstance(raw_source.config, PrebuiltCohort):
            if raw_source.pipeline is not import_canonical_prebuilt:
                raise ValueError(
                    f"{source.source_id}: the declared pipeline is not the canonical prebuilt import; "
                    "a cohort that lowers its packages needs its own reader"
                )
            return convert_canonical_cohort_rows(source=raw_source, rows=raw_rows)
        config = raw_source.config
        if isinstance(config, EvaluationCorpusRecipe):
            raw_source = replace(raw_source, config=config.recipe)
            config = raw_source.config
        if not isinstance(config, CurationRecipe):
            return None
        return convert_raw_rows_with_main_recipe(
            source=raw_source,
            rows=raw_rows,
            revision=revision,
            importer_revision=stage_commit_sha,
            raw_dir=raw_dir,
        )


class MainTaskGraderBackend:
    """Grade one submission with taskcompendium's in-process grader.

    Returns the graded reward, 0.0 for a rejected submission, and no reward with a diagnostic for
    any other grading outcome.
    """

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


INFRA_CONTROL_RETRIES = 4
"""Retries of a control trial whose sandbox failed for provider or transport reasons."""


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
            try:
                return run_controls(
                    tc_spec,
                    controls=settings,
                    machines=self._open_machines() if self._open_machines is not None and needs_machines else None,
                    judge_connection=self._judge_connection,
                ).checks
            except UnsupportedMachineSpec as error:
                return [CheckResult(check="sandbox", status=CheckStatus.INFRA_ERROR, detail=str(error))]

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

        def run_tasks(batch: list[TaskSpec]) -> list[list[CheckResult]]:
            with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
                return list(pool.map(partial(self._checks_for_task, control_mode=control_mode), batch))

        ordered_checks = run_tasks(tasks)
        for _ in range(INFRA_CONTROL_RETRIES):
            retry_indices = [
                index
                for index, checks in enumerate(ordered_checks)
                if any(check.status == CheckStatus.INFRA_ERROR for check in checks)
            ]
            if not retry_indices:
                break
            retried = run_tasks([tasks[index] for index in retry_indices])
            for index, checks in zip(retry_indices, retried, strict=True):
                ordered_checks[index] = checks
        for task, checks in zip(tasks, ordered_checks, strict=True):
            for check in checks:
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
                    if check.status in REJECTING_CHECK_STATUSES:
                        noop_fp += 1
                        failures.append(
                            ControlFailure(
                                task_id=task.task_id,
                                control_kind="noop",
                                reward=1.0,
                                exit_code=0,
                                stderr=check.detail or "negative control failed",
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
