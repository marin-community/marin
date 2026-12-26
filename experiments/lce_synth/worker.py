# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Worker-process state for the generation job.

Kept in its own module so ``ProcessPoolExecutor`` can pickle the initializer and
the shard function by import path (the ``__main__`` module is not importable in a
spawned worker). The pool initializer is the only writer of the module state, and
it writes it once; ``run_shard`` reads a frozen ``WorkerState`` and fails loudly if
it is called before initialization.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass

import numpy as np

from experiments.lce_synth import build, decon, vocab
from experiments.lce_synth.families.base import FamilyContext, NaturalPool
from experiments.lce_synth.text import MARIN_TOKENIZER, HFTokenCounter, UnitFactory

logger = logging.getLogger(__name__)

SUBJECT_POOL_SIZE = 4_000


@dataclass(frozen=True)
class GenerateConfig:
    """What a worker process needs; picklable so it can be sent to a pool."""

    split: str
    natural: NaturalPool | None
    decon_prefix: str | None
    eval_names: list[str]
    git_sha: str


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


@dataclass(frozen=True)
class WorkerState:
    """Per-process collaborators, created once by the pool initializer."""

    counter: HFTokenCounter
    ctx: FamilyContext
    checker: DeconCheckerProxy | None
    git_sha: str


@dataclass(frozen=True)
class ShardReport:
    """One shard's result, sent back to the parent process."""

    path: str
    stats: build.ShardStats
    preview: str


_state: WorkerState | None = None


def worker_init(config: GenerateConfig) -> None:
    """Open the tokenizer, the haystack pool and the decon checker once per process."""
    global _state
    counter = HFTokenCounter(MARIN_TOKENIZER)
    _state = WorkerState(
        counter=counter,
        ctx=FamilyContext(
            factory=UnitFactory(counter),
            counter=counter,
            split=config.split,
            subject_pool=tuple(vocab.build_subject_pool(config.split, SUBJECT_POOL_SIZE)),
            natural=config.natural,
        ),
        checker=DeconCheckerProxy(config) if config.decon_prefix else None,
        git_sha=config.git_sha,
    )


def _worker_state() -> WorkerState:
    if _state is None:
        raise RuntimeError("run_shard called before worker_init")
    return _state


def run_shard(task: build.ShardTask, output_prefix: str) -> ShardReport:
    """Build, verify and write one shard; return its summary and preview."""
    state = _worker_state()
    result = build.build_shard(
        task,
        ctx=state.ctx,
        counter=state.counter,
        checker=state.checker,
        git_sha=state.git_sha,
        generated_at=dt.datetime.now(dt.UTC).isoformat(),
    )
    preview = build.preview_markdown(result)
    path = build.write_shard(result, output_prefix, preview=preview)
    if result.stats is None:
        raise RuntimeError(f"shard {task.chunk_name} produced no statistics")
    logger.info("wrote %s (%s samples, %s tokens)", path, len(result.rows), result.stats.tokens.total)
    return ShardReport(path=path, stats=result.stats, preview=preview)
