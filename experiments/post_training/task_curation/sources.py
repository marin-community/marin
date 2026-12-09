# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task catalog: training and evaluation dataset declarations, keyed by name."""

import logging
from collections.abc import Iterable

from finestore.rl.source_identity import canonical_source_id

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.post_training.task_curation.datasets import (
    campaign_releases,
    facet_terminal,
    fweindel,
    nemo_tool_calls,
    structure_closure,
    taskforge,
    thoughtcrime,
    unconverted,
    workplace,
)
from experiments.post_training.task_curation.datasets.arc import arc
from experiments.post_training.task_curation.datasets.cascade import tasks as cascade
from experiments.post_training.task_curation.datasets.lean import goedel as lean_goedel
from experiments.post_training.task_curation.datasets.lean import numina as lean_numina
from experiments.post_training.task_curation.datasets.lean import proofs as lean_proofs
from experiments.post_training.task_curation.datasets.litmus import tasks as litmus
from experiments.post_training.task_curation.datasets.nemotron_ultra import components as nemotron_ultra
from experiments.post_training.task_curation.datasets.reasoning_gym import tasks as reasoning_gym
from experiments.post_training.task_curation.datasets.skyrl import code as skyrl_code
from experiments.post_training.task_curation.datasets.skyrl import ifeval as skyrl_ifeval
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from experiments.post_training.task_curation.datasets.skyrl import mcq as skyrl_mcq
from experiments.post_training.task_curation.datasets.skyrl import preference as skyrl_preference
from experiments.post_training.task_curation.datasets.swe_rebench_v2 import sealed as swe_rebench_sealed
from experiments.post_training.task_curation.datasets.tasktrove import calendar as tasktrove_calendar
from experiments.post_training.task_curation.datasets.tasktrove import code as tasktrove_code
from experiments.post_training.task_curation.datasets.tasktrove import identity_following as tasktrove_identity_following
from experiments.post_training.task_curation.datasets.tasktrove import instruction_following as tasktrove_instructions
from experiments.post_training.task_curation.datasets.tasktrove import judged as tasktrove_judged
from experiments.post_training.task_curation.datasets.tasktrove import math as tasktrove_math
from experiments.post_training.task_curation.datasets.tasktrove import multichallenge as tasktrove_multichallenge
from experiments.post_training.task_curation.datasets.tasktrove import nl2bash as tasktrove_nl2bash
from experiments.post_training.task_curation.datasets.tasktrove import puzzles as tasktrove_puzzles
from experiments.post_training.task_curation.datasets.tasktrove import python_tests as tasktrove_python_tests
from experiments.post_training.task_curation.datasets.tasktrove import qa as tasktrove_qa
from experiments.post_training.task_curation.datasets.tasktrove import repositories as tasktrove_repositories
from experiments.post_training.task_curation.datasets.tasktrove import structured_outputs as tasktrove_structured_outputs
from experiments.post_training.task_curation.source import GRANDFATHERED_MARINSKYRL_SOURCES, RlDataSource, TaskFormat

# Declaration status shared by a published, runnable catalog source.
AVAILABLE_STATUS = "Available"
logger = logging.getLogger(__name__)


def all_sources() -> dict[str, RlDataSource]:
    evaluation_sources = {}
    for benchmark in evaluation_benchmarks().values():
        # Shot/chat variants share invocation IDs. Keep their defaults, plus separately
        # named populations such as MRCR's context bins.
        for source in (
            *benchmark.resolve(),
            *(source for variant in benchmark.variants for source in benchmark.build(variant)),
        ):
            evaluation_sources.setdefault(source.info.id, source)
    sources = [
        *evaluation_sources.values(),
        *skyrl_math.sources(),
        *skyrl_code.sources(),
        *skyrl_ifeval.sources(),
        *skyrl_mcq.sources(),
        *skyrl_preference.sources(),
        *tasktrove_code.sources(),
        *tasktrove_python_tests.sources(),
        *tasktrove_nl2bash.sources(),
        *tasktrove_structured_outputs.sources(),
        *tasktrove_repositories.sources(),
        *tasktrove_math.sources(),
        *tasktrove_judged.sources(),
        *tasktrove_qa.sources(),
        *tasktrove_calendar.sources(),
        *tasktrove_instructions.sources(),
        *tasktrove_multichallenge.sources(),
        *tasktrove_puzzles.sources(),
        *tasktrove_identity_following.sources(),
        *lean_proofs.sources(),
        *lean_numina.sources(),
        *lean_goedel.sources(),
        *arc.sources(),
        *reasoning_gym.sources(),
        *nemotron_ultra.sources(),
        *cascade.sources(),
        *litmus.sources(),
        *workplace.sources(),
        *facet_terminal.sources(),
        *fweindel.sources(),
        *swe_rebench_sealed.sources(),
        *structure_closure.sources(),
        *thoughtcrime.sources(),
        *taskforge.sources(),
        *nemo_tool_calls.sources(),
        *campaign_releases.sources(),
        *unconverted.sources(),
    ]
    identifiers = [source.info.id for source in sources]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate RL source identifiers")
    return {source.info.id: source for source in sources}


def require_accepted_task_format(source: RlDataSource) -> None:
    """Reject an agentic source whose payload is not an accepted task format.

    New agentic sources must ingest TaskCompendium or Harbor task directories.
    MarinSkyRL's internal blend format is accepted only for the frozen
    grandfather list, so a new internal-format source fails selection.
    """
    if "agentic" not in source.info.tags:
        return
    task_format = source.info.task_format
    if task_format is None:
        raise ValueError(
            f"Agentic source {source.info.id} declares no task format; "
            "declare TaskFormat.TASKCOMPENDIUM or TaskFormat.HARBOR"
        )
    if task_format is TaskFormat.MARINSKYRL and source.info.id not in GRANDFATHERED_MARINSKYRL_SOURCES:
        raise ValueError(
            f"Agentic source {source.info.id} ingests MarinSkyRL's internal format and is not grandfathered"
        )


def runnable_sources() -> dict[str, RlDataSource]:
    """Available sources with dataset-owned execution, keyed by invocation name."""
    sources = [source for source in all_sources().values() if source.declaration.status == AVAILABLE_STATUS]
    for source in sources:
        require_accepted_task_format(source)
    names = [source.name for source in sources]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate RL pipeline names")
    return {source.name: source for source in sources}


def warn_non_available_sources(source_ids: Iterable[str]) -> None:
    """Log a non-blocking warning for each named source the catalog does not mark Available.

    Selection proceeds either way: a release whose declared source is pending,
    missing or no longer published is reported at launch, not refused.
    """
    resolved = [canonical_source_id(source_id) for source_id in dict.fromkeys(source_ids)]
    if not resolved:
        return
    catalog = all_sources()
    for source_id in resolved:
        source = catalog.get(source_id)
        status = "missing" if source is None else source.declaration.status
        if status != AVAILABLE_STATUS:
            logger.warning(
                "Source %s is not Available in the Atlas catalog (status=%s); proceeding anyway.",
                source_id,
                status,
            )
