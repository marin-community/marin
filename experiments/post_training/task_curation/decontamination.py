# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Remove training tasks that pose an evaluation question from a selection, however each importer words it.

The evaluation side is the Data Kit eval item table (``experiments.datakit.decontam.items``), pinned by
``ITEMS_VERSION``, plus the recipe's heldout and exclusion panels and its decontamination ``targets``, such as
the converted corpora of an eval policy. Each selection source is one training source of the Data Kit shingle
matcher (:mod:`marin.datakit.decon_shingles`), which drops each source's generator templates and each eval's prompt
before comparing; a task's text is its user messages.

The step writes ``flagged.parquet`` (source, task ID, task digest, overlap, and the evals and item IDs it matched) and
``summary.json``; selection drops the flagged digests before sampling. Only the task-set lock command imports
this module, so RL launch code that imports :mod:`selection` does not load the Data Kit eval code.
"""

import json
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import pyarrow as pa
from marin.datakit.decon import ITEMS_SUBDIR
from marin.datakit.decon_shingles import (
    MIN_OVERLAP,
    MIN_SHINGLES,
    SHINGLE_TOKENS,
    TEMPLATE_COUNT,
    TEMPLATE_SHARE,
    Flag,
    Question,
    flag_records,
    item_questions,
)
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, TextMessage
from zephyr.writers import write_parquet_file

from experiments.datakit.decontam.items import ITEMS_RELATIVE, ITEMS_VERSION
from experiments.post_training.task_curation.selection import (
    FLAGGED_FILENAME,
    SUMMARY_FILENAME,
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
# Build date of the item table at ``ITEMS_VERSION``; the adopted step's name carries the table's identity.
ITEMS_BUILT = "2026.11.24"
FLAGGED_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("task_id", pa.string(), nullable=False),
        pa.field("task_digest", pa.string(), nullable=False),
        pa.field("overlap", pa.float64(), nullable=False),
        pa.field("evals", pa.list_(pa.string()), nullable=False),
        pa.field("item_ids", pa.list_(pa.string()), nullable=False),
    ]
)


@dataclass(frozen=True)
class TrainingText:
    """One training task as decontamination sees it: the digest selection compares and its prompt text."""

    task_id: str
    task_digest: str
    text: str


def task_text(task: TaskSpec) -> str:
    """The text of every user message of *task*."""
    return "\n".join(
        event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
    )


def write_flags(
    flags: list[Flag[TrainingText]], sources: Mapping[str, int], panel_questions: int, output_path: str
) -> dict:
    """Write ``flagged.parquet`` and ``summary.json`` under *output_path*; return the summary."""
    rows = (
        {
            "source_id": flag.source,
            "task_id": flag.record.task_id,
            "task_digest": flag.record.task_digest,
            "overlap": flag.overlap,
            "evals": sorted({eval_name for eval_name, _ in flag.questions}),
            "item_ids": [item_id for _, item_id in flag.questions],
        }
        for flag in flags
    )
    write_parquet_file(rows, prefix_join(output_path, FLAGGED_FILENAME), schema=FLAGGED_SCHEMA)
    evals = Counter(eval_name for flag in flags for eval_name in {eval_name for eval_name, _ in flag.questions})
    summary = {
        "eval_items": ITEMS_VERSION,
        "rule": {
            "shingle_tokens": SHINGLE_TOKENS,
            "min_shingles": MIN_SHINGLES,
            "min_overlap": MIN_OVERLAP,
            "template_count": TEMPLATE_COUNT,
            "template_share": TEMPLATE_SHARE,
        },
        "panel_questions": panel_questions,
        "sources": {
            source_id: {"tasks": count, "flagged": sum(flag.source == source_id for flag in flags)}
            for source_id, count in sorted(sources.items())
        },
        "flagged_by_eval": dict(sorted(evals.items())),
    }
    StoragePath(prefix_join(output_path, SUMMARY_FILENAME)).write_text(json.dumps(summary, indent=2))
    return summary


@dataclass(frozen=True)
class DecontaminationConfig:
    sources: tuple[SelectionInput, ...]
    released: tuple[ReleasedSource, ...]
    panels: tuple[tuple[str, HeldoutSource], ...]
    items: str
    output_path: str


def _training_texts(source: SelectionInput, releases: Mapping[str, ReleasedSource]) -> Iterator[TrainingText]:
    release = releases.get(source.source_id)
    rows = _release_tasks(release) if release is not None else _admitted_records(source)
    for task, task_json in rows:
        yield TrainingText(task.id, canonical_sha256(json.loads(task_json)), task_text(task))


def decontaminate(config: DecontaminationConfig) -> None:
    """Flag the selection's training tasks that pose a question of the item table or of its panels."""
    environments = _grader_environments(config.sources)
    panel = [
        Question(label, f"{label}:{task.id}", task_text(task))
        for label, source in config.panels
        for task in _panel_source_tasks(source, environments)
    ]
    releases = {source.uri: source for source in config.released}
    inputs = (*config.sources, *(SelectionInput(uri, source.family, uri) for uri, source in releases.items()))
    training = {source.source_id: list(_training_texts(source, releases)) for source in inputs}
    questions = (*item_questions(prefix_join(config.items, ITEMS_SUBDIR)), *panel)
    flags = flag_records(questions, training)
    write_flags(flags, {source_id: len(rows) for source_id, rows in training.items()}, len(panel), config.output_path)


def eval_items_step() -> ArtifactStep[Artifact]:
    """The Data Kit eval item table of the current storage prefix, which every region holds a copy of."""
    return ArtifactStep.adopt(ITEMS_RELATIVE, ITEMS_BUILT, prefix_join(marin_prefix(), ITEMS_RELATIVE), read_only=True)


def decontamination_step(curated: dict[str, ArtifactStep], recipe: SelectionRecipe) -> ArtifactStep[Artifact]:
    """Flag the recipe's training tasks against the eval item table, its panels and its extra targets."""
    if recipe.decontamination is None:
        raise ValueError(f"Selection recipe {recipe.name} does not declare decontamination")
    if recipe.decontamination.eval_items != ITEMS_VERSION:
        raise ValueError(
            f"Decontamination recipe pins eval items {recipe.decontamination.eval_items}, "
            f"but the code reads {ITEMS_VERSION}"
        )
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
