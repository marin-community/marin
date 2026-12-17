# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bridge reusing CurationRecipe converters and taskcompendium/verifyit graders."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import Any

from shellbox.context import ShellboxContext
from shellbox.machine import UnsupportedMachineSpec
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ConversationTrace,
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
from taskcompendium.pipeline.models import CheckResult, CheckStatus, Controls, ImportRejection, RawRow, Reply
from taskcompendium.pipeline.source_verification import REJECTING_CHECK_STATUSES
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
from experiments.post_training.task_curation.pipeline import CurationRecipe, environment_requirements
from experiments.post_training.task_curation.source import RlDataSource


def _extract_prompt_text(tc_spec: TaskCompendiumSpec) -> str:
    parts: list[str] = []
    for event in tc_spec.context.events:
        if isinstance(event, TextMessage):
            parts.append(event.content)
    return "\n\n".join(parts).strip() or tc_spec.id


def _extract_reference_solution(tc_spec: TaskCompendiumSpec, recipe: CurationRecipe) -> str | None:
    if recipe.controls is not None and recipe.controls.golden is not None:
        submission = recipe.controls.golden(tc_spec)
        if isinstance(submission, Reply):
            return submission.event.content
    return None


def _classify_grader_type(tc_spec: TaskCompendiumSpec) -> GraderType:
    if isinstance(tc_spec.grader, NoGrader):
        return GraderType.NO_GRADER
    if grades_with_judge(tc_spec.grader):
        return GraderType.LLM_JUDGE
    if grades_in_process(tc_spec.grader):
        return GraderType.RULE_BASED
    return GraderType.UNIT_TEST


def convert_raw_rows_with_main_recipe(
    *,
    source: RlDataSource[Any],
    rows: Sequence[Mapping[str, Any]],
    revision: str,
    importer_revision: str,
) -> ConversionResult:
    """Convert raw dataset rows using origin/main's CurationRecipe.convert directly."""
    if not isinstance(source.config, CurationRecipe):
        raise ValueError(
            f"Source {source.info.id!r} does not expose a CurationRecipe (got {type(source.config).__name__})"
        )

    recipe = source.config
    dataset_name = recipe.dataset.name if recipe.dataset is not None else source.info.upstream_dataset
    grader_environment = (
        environment_requirements(recipe.grader)
        if recipe.grader is not None and recipe.grader.image is not None
        else None
    )
    ctx = ConversionContext(inputs={}, grader_environment=grader_environment)

    tasks: list[TaskSpec] = []
    rejections: Counter[str] = Counter()

    for idx, raw_data in enumerate(rows):
        row = RawRow(
            id=str(idx),
            source=Source(
                dataset=dataset_name,
                revision=revision,
                row=str(idx),
                importer_revision=importer_revision,
            ),
            data=raw_data,
        )
        converted = recipe.convert(row, ctx)
        if isinstance(converted, ImportRejection):
            rejections[str(converted.reason)] += 1
            continue

        grader_type = _classify_grader_type(converted)
        reference_solution = _extract_reference_solution(converted, recipe)
        tasks.append(
            TaskSpec(
                task_id=converted.id,
                prompt=_extract_prompt_text(converted),
                reference_solution=reference_solution,
                grader_type=grader_type,
                grader_config={
                    TASKCOMPENDIUM_SPEC_KEY: converted.model_dump(mode="json"),
                    "recipe_name": recipe.name,
                    "recipe_version": recipe.version,
                },
                intended_use=recipe.intended_use.value,
                metadata={
                    "source_id": source.info.id,
                    "dataset": dataset_name,
                },
            )
        )

    return ConversionResult(
        tasks=tasks,
        raw_rows=len(rows),
        rejection_reasons=dict(sorted(rejections.items())),
    )


class MainRecipeRowConverter:
    """Stage 3 RowConverter delegating to origin/main CurationRecipe.convert for registered sources."""

    def __init__(self, raw_sources: Mapping[str, RlDataSource[Any]]) -> None:
        self._raw_sources = raw_sources

    def convert_rows(
        self,
        *,
        source: RLSource,
        raw_rows: Sequence[Mapping[str, Any]],
        revision: str,
        stage_commit_sha: str,
    ) -> ConversionResult | None:
        raw_source = self._raw_sources.get(source.source_id)
        if raw_source is None or not isinstance(raw_source.config, CurationRecipe):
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

        with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
            ordered_checks = list(pool.map(partial(self._checks_for_task, control_mode=control_mode), tasks))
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
