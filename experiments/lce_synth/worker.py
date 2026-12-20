# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Worker-process state for the generation job.

Kept in its own module so ``ProcessPoolExecutor`` can pickle the initializer and
the shard function by import path (the ``__main__`` module is not importable in a
spawned worker).
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from experiments.lce_synth import build, decon, vocab
from experiments.lce_synth.families.base import FamilyContext, NaturalExcerpt, NaturalPool
from experiments.lce_synth.text import MARIN_TOKENIZER, HFTokenCounter, UnitFactory

logger = logging.getLogger(__name__)


@dataclass
class GenerateConfig:
    """What a worker process needs; picklable so it can be sent to a pool."""

    prefix: str
    split: str
    seed: int
    natural_source: str
    natural_excerpts: list[NaturalExcerpt]
    decon_prefix: str | None
    eval_names: list[str]


class DeconCheckerProxy:
    """Loads the frozen manifests lazily on first use and reports their names."""

    def __init__(self, config: GenerateConfig):
        self._config = config
        self._checker: decon.DeconChecker | None = None

    def _load(self) -> decon.DeconChecker:
        if self._checker is None:
            self._checker = decon.DeconChecker.load(self._config.decon_prefix, self._config.eval_names)
        return self._checker

    @property
    def names(self) -> list[str]:
        return self._load().names

    def check_ids(self, token_ids: np.ndarray) -> dict[str, int]:
        return self._load().check_ids(token_ids)


@dataclass
class WorkerState:
    """Per-process collaborators, created once by the pool initializer."""

    counter: HFTokenCounter
    ctx: FamilyContext
    checker: DeconCheckerProxy | None


@dataclass
class ShardReport:
    """One shard's result, sent back to the parent process."""

    path: str
    stats: dict[str, Any] = field(default_factory=dict)
    preview: str = ""


_STATE: WorkerState | None = None


def worker_init(config: GenerateConfig) -> None:
    """Open the tokenizer, the haystack pool and the decon checker once per process."""
    global _STATE
    counter = HFTokenCounter(MARIN_TOKENIZER)
    natural = None
    if config.natural_excerpts:
        natural = NaturalPool(config.natural_excerpts, config.natural_source)
    _STATE = WorkerState(
        counter=counter,
        ctx=FamilyContext(
            factory=UnitFactory(counter),
            counter=counter,
            split=config.split,
            subject_pool=tuple(vocab.build_subject_pool("svc", config.split, 4000)),
            natural=natural,
        ),
        checker=DeconCheckerProxy(config) if config.decon_prefix else None,
    )


def run_shard(task: build.ShardTask, output_prefix: str) -> ShardReport:
    """Build, verify and write one shard; return its summary and preview."""
    if _STATE is None:
        raise RuntimeError("run_shard called before worker_init")
    result = build.build_shard(
        task,
        ctx=_STATE.ctx,
        counter=_STATE.counter,
        checker=_STATE.checker,
        git_sha=build.generator_git_sha(),
        generated_at=dt.datetime.now(dt.UTC).isoformat(),
    )
    path = build.write_shard(result, output_prefix)
    logger.info("wrote %s (%s samples, %s tokens)", path, len(result.rows), result.stats["tokens"]["total"])
    return ShardReport(path=path, stats=result.stats, preview=build.preview_markdown(result))
