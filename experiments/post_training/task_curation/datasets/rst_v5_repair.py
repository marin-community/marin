# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert the served RST pin onto the v5 multi-arch digest-pinned images.

The served release (``…20261117of1``) declares every row's actor and grader
environment as a Docker build context the Daytona backend cannot build, so the
sealed actor census measured the whole population unsafe (623/623 machine slots
failed; 503 distinct contexts) and the source derives Excluded with a
``no-supported-backend`` claim (the 2026-11-30 census-safety gate). The v5
campaign built every context in-region, verified it on both platforms, and
published the republished release with every environment re-pinned to its
manifest-list image digest (coordinator rulings ``bbad2b9aa9`` for the cut,
``cce1a071`` for routing this work through atlas-repair).

This converter reproduces that release's rows from the served pin's bytes: the
heredoc introducers normalize exactly as the campaign's repair did (the shared
``shell-heredoc-repair-v1`` lineage, regenerated from the served bytes and
asserted against the published receipts), the environments re-pin to the
checked-in per-row digest map. The two ruled port-3000 rows carry no v5 image
(the campaign never built the contexts the ruling excludes): they convert as
their served bytes so they reach the population — the backend stage waives
their sampled controls (the next same-stratum task replaces them) and the
retained publication drops them as typed plan drops. The conversion claims no
new contract: every field outside the environment surface and the repair's own
provenance is byte-identical to the served row.
"""

import json
from functools import cache
from pathlib import Path

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions
from experiments.post_training.task_curation.shell_heredoc_repair import repair_task

SOURCE_ID = "RST:laion/rts-1k-rootless-apptainer"

IMAGES_DOCUMENT_RELPATH = Path("experiments/post_training/task_curation/datasets/rst_v5_images.json")

# The ruled port-3000 rows (tasks.parquet:18/:89) pass through as served bytes
# (see _ruled_passthrough): the backend waives their controls and the
# publication's plan drop removes the ruled ones.


@cache
def image_map() -> dict[str, str]:
    """The served row id to its v5 manifest-list image digest, from the checked-in document."""
    document = json.loads(IMAGES_DOCUMENT_RELPATH.read_bytes())
    return dict(document["images"])


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One served row onto its v5 image, through the campaign's own repair steps."""
    task = TaskSpec.model_validate_json(row.data["task_spec"])
    if task.id != row.data["id"]:
        raise ValueError(f"the staged row's id differs from its TaskSpec: {row.data['id']} vs {task.id}")
    digest = image_map().get(task.id)
    if digest is None:
        return _ruled_passthrough(task, row)
    task = repair_task(task)
    environment = task.environment_requirements
    grader = task.grader
    actor = environment.model_copy(update={"docker_build": None, "docker_image": digest})
    updated_grader = (
        grader.model_copy(
            update={"environment": grader.environment.model_copy(update={"docker_build": None, "docker_image": digest})}
        )
        if grader.environment is not None
        else grader
    )
    repaired, changes = retarget_row_identity(
        task.model_copy(update={"environment_requirements": actor, "grader": updated_grader}), row
    )
    return NormalizedTask(repaired, changes)


def _ruled_passthrough(task: TaskSpec, row: RawRow) -> NormalizedTask:
    """A ruled row converts as its served bytes; the plan drops it, never this converter.

    The ruled rows (the checked-in ruled-exclusion document names their locators)
    have no v5 image: the campaign never built the contexts the ruling excludes.
    They must still reach the population — the backend stage waives their sampled
    controls by swapping the next same-stratum task and the retained publication
    drops them as typed plan drops, and ``ruled_plan_drop`` refuses a ruled row
    that is absent from the population. A row without a v5 image that the
    document does not name is a map defect and refuses.
    """
    ruled = {entry.task_id for entry in load_ruled_exclusions(SOURCE_ID)}
    if row.source.row not in ruled:
        raise ValueError(
            f"the served row {task.id} has no v5 image and the ruled document does not name "
            f"its locator {row.source.row}: the digest map is incomplete"
        )
    repaired, changes = retarget_row_identity(task, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
)
