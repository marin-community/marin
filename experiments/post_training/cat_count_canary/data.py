# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic procedural parquet for the CatCountCanary environment.

Each row asks for ``n`` repetitions of one word and is graded in process by verifyit's
instruction-following checks: a reply earns the share of "at least k" thresholds it
meets, so a canary run has reward variance to learn from instead of one 0/1 verdict.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

from fray.types import ResourceConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep
from marin.execution.remote import remote
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.convert.answers import answer_task, source_row
from verifyit.spec import Constraint, IfevalAggregation, IfevalSpec
from zephyr.writers import write_parquet_file

logger = logging.getLogger(__name__)

TRAIN_FILENAME = "train.parquet"
VALIDATION_FILENAME = "validation.parquet"
CAT_COUNT_SOURCE = "cat_count_canary"
CAT_COUNT_REVISION = "cat-count-canary-v1"
CAT_COUNT_IMPORTER_REVISION = "skyrl-answer-task-v1"
TARGET_WORD = "cat"
HELDOUT_NS = (3, 5, 13, 16)
EXTRAPOLATION_NS = (24, 28)
DEFAULT_TRAIN_NS = tuple(n for n in range(1, 21) if n not in HELDOUT_NS)


@dataclass(frozen=True)
class CatCountDataConfig:
    output_path: str
    train_ns: tuple[int, ...]
    train_rows: int
    seed: int

    def __post_init__(self) -> None:
        if not self.train_ns or len(set(self.train_ns)) != len(self.train_ns) or min(self.train_ns) <= 0:
            raise ValueError("train_ns must contain distinct positive integers")
        if set(self.train_ns) & set((*HELDOUT_NS, *EXTRAPOLATION_NS)):
            raise ValueError("evaluation-only N must not appear in the training split")
        if self.train_rows <= 0:
            raise ValueError("train_rows must be positive")


def cat_count_data_source(n: int) -> str:
    return f"cat_count_n{n}"


def cat_count_eval_ns(train_ns: tuple[int, ...]) -> tuple[int, ...]:
    return (*train_ns, *HELDOUT_NS, *EXTRAPOLATION_NS)


def count_constraints(n: int) -> tuple[Constraint, ...]:
    """One "at least k" threshold for every count up to ``n``, so partial counts score."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return tuple(
        Constraint("keywords:frequency", {"keyword": TARGET_WORD, "frequency": k, "relation": "at least"})
        for k in range(1, n + 1)
    )


def cat_count_record(n: int, split: str, index: int) -> dict[str, object]:
    """One counting task that scores the share of its repetition thresholds the reply meets."""
    prompt = f"Reply with the word cat exactly {n} times, separated by single spaces. Nothing else."
    spec = IfevalSpec(count_constraints(n), aggregation=IfevalAggregation.FRACTION)
    task = answer_task(
        source_row(CAT_COUNT_SOURCE, CAT_COUNT_REVISION, index, CAT_COUNT_IMPORTER_REVISION), prompt=prompt, spec=spec
    )
    return {"task_spec": task.model_dump_json(), "data_source": cat_count_data_source(n)}


def cat_count_rows(config: CatCountDataConfig) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = random.Random(config.seed)
    schedule: list[int] = []
    while len(schedule) < config.train_rows:
        cycle = list(config.train_ns)
        rng.shuffle(cycle)
        schedule.extend(cycle)
    train = [cat_count_record(n, "train", index) for index, n in enumerate(schedule[: config.train_rows])]
    eval_ns = cat_count_eval_ns(config.train_ns)
    validation = [cat_count_record(n, "validation", index) for index, n in enumerate(eval_ns)]
    return train, validation


def write_cat_count_parquet(config: CatCountDataConfig) -> None:
    train, validation = cat_count_rows(config)
    for filename, records in ((TRAIN_FILENAME, train), (VALIDATION_FILENAME, validation)):
        destination = prefix_join(config.output_path, filename)
        write_parquet_file(records, destination)
        logger.info("Wrote %d CatCountCanary rows to %s", len(records), destination)


def cat_count_data_step(
    name: str, version: str, *, train_ns: tuple[int, ...], train_rows: int, seed: int
) -> ArtifactStep[Artifact]:
    return ArtifactStep(
        name=name,
        version=version,
        artifact_type=Artifact,
        run=remote(write_cat_count_parquet, resources=ResourceConfig.with_cpu(cpu=2, ram="8g", disk="8g")),
        build_config=lambda ctx: CatCountDataConfig(
            output_path=ctx.output_path,
            train_ns=train_ns,
            train_rows=train_rows,
            seed=seed,
        ),
    )
