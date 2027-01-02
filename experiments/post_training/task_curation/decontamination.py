# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Remove training tasks that pose an evaluation question from a selection, however each importer words it.

Each selection source is matched in memory against the Datakit eval item table
(``experiments.datakit.decontam.items``), plus the recipe's heldout panels and its decontamination ``targets``
(including ``held_out_sets`` and any extra evaluation panels such as the converted corpora of an eval policy), using
shingle containment (:mod:`experiments.post_training.task_curation.decon_shingles`). Training drop lists in
``exclusions`` are not used as evaluation questions.

The step writes one ``flagged.parquet`` file listing every flagged task digest, its source, its best overlap score,
and the evals and items it matched. Selection drops the flagged digests before sampling. Kept separate from
:mod:`selection` so RL launch code importing selection does not load the Datakit eval code.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace

from finestore.schema import arrow_schema
from marin.datakit.decon import ITEMS_SUBDIR
from marin.execution.artifact import Artifact, is_mutable_version
from marin.execution.lazy import ArtifactStep, StepContext
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.identity import stored_task_digest
from taskcompendium.models import TaskSpec, TextMessage
from zephyr.writers import write_parquet_file

from experiments.datakit.decontam.items import ITEMS_BUILT, ITEMS_RELATIVE, ITEMS_VERSION
from experiments.post_training.task_curation.decon_shingles import (
    SHINGLE_RULE_VERSION,
    Pair,
    Question,
    QuestionShingles,
    item_questions,
    posed_pairs,
    question_shingles,
)
from experiments.post_training.task_curation.selection import (
    DECONTAMINATION_DIGEST_COLUMN,
    DECONTAMINATION_FILENAME,
    DECONTAMINATION_VERSION_METADATA,
    HeldoutSource,
    PanelFormat,
    ReleasedSource,
    SelectionInput,
    SelectionRecipe,
    TaskSource,
    _grader_environments,
    _panel_source_tasks,
    _pinned_inputs,
    selection_inputs,
    task_selection_step,
)

logger = logging.getLogger(__name__)

DECONTAMINATION_PREFIX = "rl-data/decontamination"
# The eval item table and matcher a decontaminated selection was built with; locks record it.
DECONTAMINATION_VERSION = f"{ITEMS_VERSION}+shingles-v{SHINGLE_RULE_VERSION}"


class FlaggedTask(BaseModel):
    """One training task flagged as posing an evaluation question."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    task_digest: str
    max_overlap: float
    matched_evals: list[str]
    matched_items: list[str]


assert DECONTAMINATION_DIGEST_COLUMN in FlaggedTask.model_fields
FLAGGED_SCHEMA = arrow_schema(FlaggedTask)


def task_text(task: TaskSpec) -> str:
    """The user messages of *task*, or all its text messages if it has no user turn."""
    messages = [event for event in task.context.events if isinstance(event, TextMessage)]
    users = [message for message in messages if message.role == "user"]
    return "\n".join(message.content for message in users or messages)


@dataclass(frozen=True)
class DecontaminationConfig:
    sources: tuple[SelectionInput, ...]
    released: tuple[ReleasedSource, ...]
    panels: tuple[tuple[str, HeldoutSource], ...]
    items: str
    output_path: str
    # Fingerprints the matcher, so a rule change rebuilds the step.
    version: str


def _flagged_rows(source: TaskSource, questions: QuestionShingles) -> Iterator[FlaggedTask]:
    """The flagged task rows of *source* against *questions*."""
    distinct = list({stored_task_digest(task_json): task_text(task) for task, task_json in source.records()}.items())
    if not distinct:
        return
    by_digest: dict[str, list[Pair]] = {}
    for pair in posed_pairs(questions, [text for _, text in distinct]):
        by_digest.setdefault(distinct[pair.text][0], []).append(pair)
    for digest, pairs in sorted(by_digest.items()):
        ranked = sorted(pairs, key=lambda pair: (-pair.overlap, pair.item_id))
        yield FlaggedTask(
            source_id=source.source_id,
            task_digest=digest,
            max_overlap=ranked[0].overlap,
            matched_evals=sorted({pair.eval for pair in ranked}),
            matched_items=list(dict.fromkeys(pair.item_id for pair in ranked)),
        )


def decontaminate(config: DecontaminationConfig) -> None:
    """Flag each training task of the selection that poses an item-table or panel question."""
    environments = _grader_environments(config.sources)
    panel = [
        Question(label, f"{label}:{task.id}", task_text(task))
        for label, source in config.panels
        for task in _panel_source_tasks(source, environments)
    ]
    questions = question_shingles((*item_questions(prefix_join(config.items, ITEMS_SUBDIR)), *panel))
    inputs: tuple[TaskSource, ...] = (*config.sources, *config.released)
    flagged = []
    for index, source in enumerate(inputs, start=1):
        logger.info("Scanning source %d/%d for evaluation questions: %s", index, len(inputs), source.source_id)
        flagged.extend(row.model_dump() for row in _flagged_rows(source, questions))
    write_parquet_file(
        iter(flagged),
        prefix_join(config.output_path, DECONTAMINATION_FILENAME),
        schema=FLAGGED_SCHEMA.with_metadata({DECONTAMINATION_VERSION_METADATA: config.version.encode()}),
    )


def eval_items_step() -> ArtifactStep[Artifact]:
    """The Datakit eval item table under the storage prefix the step runs with; every region holds a copy."""
    return ArtifactStep.adopt(ITEMS_RELATIVE, ITEMS_BUILT, ITEMS_RELATIVE, read_only=True)


def decontamination_step(curated: dict[str, ArtifactStep], recipe: SelectionRecipe) -> ArtifactStep[Artifact]:
    """Flag the recipe's training tasks against the eval item table, its panels and its extra targets."""
    if recipe.decontamination is None:
        raise ValueError(f"Selection recipe {recipe.name} does not declare decontamination")
    recipe, inputs = selection_inputs(curated, recipe)
    assert recipe.decontamination is not None
    labelled = (
        ("heldout", recipe.heldout),
        ("target", recipe.decontamination.targets),
    )
    for _, sources in labelled:
        for source in sources:
            if source.format == PanelFormat.TASK_DIGEST:
                raise ValueError(
                    f"Decontamination panels require task text, not {PanelFormat.TASK_DIGEST}: {source.uri}"
                )
    panels = tuple(
        (f"{kind}-{index}", source, step)
        for kind, sources in labelled
        for index, (source, step) in enumerate(
            zip(sources, _pinned_inputs(f"{recipe.name}-decontamination-{kind}", sources), strict=True)
        )
    )
    items = eval_items_step()

    def build_config(ctx: StepContext) -> DecontaminationConfig:
        def input_path(step: ArtifactStep) -> str:
            # Lock adopts the same corpus under each selection version. Fingerprint the pinned files so
            # changing sampling quotas or the seed can reuse the scan.
            if ctx.is_fingerprint and (pin := step.adopt_source or step.override_path):
                return pin
            return ctx.artifact_path(step)

        return DecontaminationConfig(
            tuple(
                SelectionInput(source_id, recipe.sources[source_id], input_path(step))
                for source_id, step in inputs.items()
            ),
            recipe.released,
            tuple((label, source.model_copy(update={"uri": input_path(step)})) for label, source, step in panels),
            input_path(items),
            ctx.output_path,
            DECONTAMINATION_VERSION,
        )

    step = ArtifactStep(
        name=f"{DECONTAMINATION_PREFIX}/{recipe.name}",
        version="dev",
        artifact_type=Artifact,
        deps=(*inputs.values(), *(step for *_, step in panels), items),
        run=decontaminate,
        build_config=build_config,
    )
    if any(is_mutable_version(dep.version) for dep in step.deps):
        return step
    # Anchor the calendar version to the item table. The revision covers the sources, panels and matcher.
    return replace(step, version=f"{ITEMS_BUILT}.{int(step.fingerprint(), 16)}")


def selection_step(curated: dict[str, ArtifactStep], recipe: SelectionRecipe) -> ArtifactStep[Artifact]:
    """Bind a training selection, decontaminated first when its recipe declares it."""
    if recipe.decontamination is None:
        return task_selection_step(curated, recipe)
    return task_selection_step(curated, recipe, decontamination_step(curated, recipe))
