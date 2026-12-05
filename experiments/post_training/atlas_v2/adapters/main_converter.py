# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bridge reusing origin/main CurationRecipe converters and taskcompendium/verifyit graders."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ConversationTrace,
    GradingAttempt,
    NoGrader,
    Source,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow, Reply
from taskcompendium.runtime.task_grading import grade_answer

from experiments.post_training.atlas_v2.adapters.daytona_env import GradeExecutionResult
from experiments.post_training.atlas_v2.models import GraderType, RLSource, TaskSpec
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.source import RlDataSource

TASKCOMPENDIUM_SPEC_KEY = "taskcompendium_spec"


@dataclass(frozen=True)
class MainConversionResult:
    """Outcome of converting raw rows through an origin/main CurationRecipe."""

    tasks: list[TaskSpec]
    raw_rows: int
    rejected_rows: int
    rejection_reasons: dict[str, int]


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
    if isinstance(tc_spec.grader, VerifyitGrader):
        return GraderType.RULE_BASED
    return GraderType.UNIT_TEST


def convert_raw_rows_with_main_recipe(
    *,
    source: RlDataSource[Any],
    rows: Sequence[Mapping[str, Any]],
    revision: str,
    importer_revision: str,
) -> MainConversionResult:
    """Convert raw dataset rows using origin/main's CurationRecipe.convert directly."""
    if not isinstance(source.config, CurationRecipe):
        raise ValueError(
            f"Source {source.info.id!r} does not expose a CurationRecipe (got {type(source.config).__name__})"
        )

    recipe = source.config
    dataset_name = recipe.dataset.name if recipe.dataset is not None else source.info.upstream_dataset
    ctx = ConversionContext(inputs={}, grader_environment=None)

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
                metadata={
                    "source_id": source.info.id,
                    "dataset": dataset_name,
                },
            )
        )

    return MainConversionResult(
        tasks=tasks,
        raw_rows=len(rows),
        rejected_rows=sum(rejections.values()),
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
    ) -> list[TaskSpec] | None:
        raw_source = self._raw_sources.get(source.source_id)
        if raw_source is None or not isinstance(raw_source.config, CurationRecipe):
            return None
        return convert_raw_rows_with_main_recipe(
            source=raw_source,
            rows=raw_rows,
            revision=revision,
            importer_revision=stage_commit_sha,
        ).tasks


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
