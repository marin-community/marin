# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Remove training tasks that pose an evaluation question from a selection, however each importer words it.

The stage runs the post-training path of Data Kit decontamination (:mod:`marin.datakit.decon`): each selection source
is written as a normalized source whose record IDs are task digests and whose text is a task's user messages, scored
by shingle containment (:mod:`marin.datakit.decon_shingles`) and marked by the Data Kit mark step. The evaluation side
is the Data Kit eval item table (``experiments.datakit.decontam.items``), plus the recipe's heldout and exclusion
panels and its decontamination ``targets``, such as the converted corpora of an eval policy.

The step keeps each source's normalized records, scores and marks under ``sources/``. Selection drops the
contaminated digests before sampling; each source's flagged records keep the evals and items they matched. Only the
task-set lock command imports this module, so RL launch code that imports :mod:`selection` does not load the Data Kit
eval code.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from fray.types import ResourceConfig
from marin.datakit.decon import ITEMS_SUBDIR, mark_source
from marin.datakit.decon_shingles import (
    MIN_OVERLAP,
    SHINGLE_RULE_VERSION,
    Question,
    item_questions,
    question_shingles,
    score_shingles,
)
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.identity import stored_task_digest
from taskcompendium.models import TaskSpec, TextMessage
from zephyr.context import ZephyrContext
from zephyr.runners import InlineRunner
from zephyr.writers import write_parquet_file

from experiments.datakit.decontam.items import ITEMS_RELATIVE, ITEMS_VERSION
from experiments.post_training.task_curation.selection import (
    HeldoutSource,
    PanelFormat,
    ReleasedSource,
    SelectionInput,
    SelectionRecipe,
    _admitted_records,
    _grader_environments,
    _panel_source_tasks,
    _pinned_inputs,
    _release_tasks,
    selection_inputs,
    task_selection_step,
)

DECONTAMINATION_PREFIX = "rl-data/decontamination"
# Build date of the item table at ``ITEMS_RELATIVE``; the adopted step's name carries the table's identity.
ITEMS_BUILT = "2026.11.24"
# The eval item table and matcher a decontaminated selection was built with; locks record it.
DECONTAMINATION_VERSION = f"{ITEMS_VERSION}+shingles-v{SHINGLE_RULE_VERSION}"
# Each source is marked in the selection step's own process.
MARK_RESOURCES = ResourceConfig(cpu=1, ram="4g")


def task_text(task: TaskSpec) -> str:
    """The text of every user message of *task*."""
    return "\n".join(
        event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
    )


@dataclass(frozen=True)
class DecontaminationConfig:
    sources: tuple[SelectionInput, ...]
    released: tuple[ReleasedSource, ...]
    panels: tuple[tuple[str, HeldoutSource], ...]
    items: str
    output_path: str
    # Fingerprints the matcher, so a rule change rebuilds the step.
    version: str = DECONTAMINATION_VERSION


def _training_rows(source: SelectionInput, releases: Mapping[str, ReleasedSource]) -> Iterator[dict]:
    """The normalized record (digest ID, user-message text) of each task of *source*."""
    release = releases.get(source.source_id)
    rows = _release_tasks(release) if release is not None else _admitted_records(source)
    for task, task_json in rows:
        yield {"id": stored_task_digest(task_json), "text": task_text(task)}


def decontaminate(config: DecontaminationConfig) -> None:
    """Score and mark each training source of the selection against the item table and the panels."""
    environments = _grader_environments(config.sources)
    panel = [
        Question(label, f"{label}:{task.id}", task_text(task))
        for label, source in config.panels
        for task in _panel_source_tasks(source, environments)
    ]
    questions = question_shingles((*item_questions(prefix_join(config.items, ITEMS_SUBDIR)), *panel))
    releases = {source.uri: source for source in config.released}
    inputs = (*config.sources, *(SelectionInput(uri, source.family, uri) for uri, source in releases.items()))
    for index, source in enumerate(inputs):
        root = prefix_join(config.output_path, f"sources/{index:03d}")
        training = list(_training_rows(source, releases))
        if not training:
            continue
        records_dir = prefix_join(root, "normalized")
        write_parquet_file(iter(training), prefix_join(records_dir, "part-00000.parquet"))
        normalized = NormalizedData(main_output_dir=records_dir, dup_output_dir="", counters={})
        scores = score_shingles(normalized=normalized, questions=questions, output_path=prefix_join(root, "score"))
        mark_source(
            normalized=normalized,
            scores=scores,
            cutoff=MIN_OVERLAP,
            flagged_sample_size=len(training),
            output_path=prefix_join(root, "marks"),
            worker_resources=MARK_RESOURCES,
            max_workers=1,
            zephyr_context=ZephyrContext(
                name="decon-mark", resources=MARK_RESOURCES, max_workers=1, stage_runner_factory=InlineRunner
            ),
        )


def eval_items_step() -> ArtifactStep[Artifact]:
    """The Data Kit eval item table under the storage prefix the step runs with; every region holds a copy."""
    return ArtifactStep.adopt(ITEMS_RELATIVE, ITEMS_BUILT, ITEMS_RELATIVE, read_only=True)


def decontamination_step(curated: dict[str, ArtifactStep], recipe: SelectionRecipe) -> ArtifactStep[Artifact]:
    """Flag the recipe's training tasks against the eval item table, its panels and its extra targets."""
    if recipe.decontamination is None:
        raise ValueError(f"Selection recipe {recipe.name} does not declare decontamination")
    recipe, inputs = selection_inputs(curated, recipe)
    assert recipe.decontamination is not None
    labelled = (
        ("heldout", recipe.heldout),
        ("exclusion", recipe.exclusions),
        ("target", recipe.decontamination.targets),
    )
    panels = tuple(
        (f"{kind}-{index}", source, step)
        for kind, sources in labelled
        for index, (source, step) in enumerate(
            zip(sources, _pinned_inputs(f"{recipe.name}-decontamination-{kind}", sources), strict=True)
        )
        # Digest exclusions list training tasks, not evaluation text.
        if source.format != PanelFormat.TASK_DIGEST
    )
    items = eval_items_step()

    def build_config(ctx: StepContext) -> DecontaminationConfig:
        return DecontaminationConfig(
            tuple(
                SelectionInput(source_id, recipe.sources[source_id], ctx.artifact_path(step))
                for source_id, step in inputs.items()
            ),
            recipe.released,
            tuple((label, source.model_copy(update={"uri": ctx.artifact_path(step)})) for label, source, step in panels),
            ctx.artifact_path(items),
            ctx.output_path,
        )

    return ArtifactStep(
        name=f"{DECONTAMINATION_PREFIX}/{recipe.name}",
        version=recipe.version,
        artifact_type=Artifact,
        deps=(*inputs.values(), *(step for *_, step in panels), items),
        run=decontaminate,
        build_config=build_config,
    )


def selection_step(curated: dict[str, ArtifactStep], recipe: SelectionRecipe) -> ArtifactStep[Artifact]:
    """Bind a training selection, decontaminated first when its recipe declares it."""
    if recipe.decontamination is None:
        return task_selection_step(curated, recipe)
    return task_selection_step(curated, recipe, decontamination_step(curated, recipe))
