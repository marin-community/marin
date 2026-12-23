# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The per-task chat-or-agentic contract a seed-pool shard checks before it rolls a task out.

A seed-pool row carries the mode its builder decided (``MODE``) and the evidence for it (``MODE_BASIS``).
The row's mode is authoritative at run time: this module only checks that a row runs the way its shard says
it does, so a chat shard cannot swallow an agentic task and an agentic shard cannot run a task that is
still waiting for its environment.

The rules that decide a mode per source and per mixed-source split live with the pool builder in
``experiments/seed_rollouts/modes.py``; they are data the pool publishes, not something a rollout re-derives.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

POOL_TASK_KEY = "POOL_TASK_KEY"
MODE_COLUMN = "MODE"
MODE_BASIS_COLUMN = "MODE_BASIS"


class TaskMode(StrEnum):
    """How a task is rolled out."""

    CHAT = "chat"
    AGENTIC = "agentic"


class ModeBasis(StrEnum):
    """What the mode rests on."""

    ROW_ENVIRONMENT = "row_environment"
    SPECIAL_RUNNER = "special_runner"
    HOSTED_ENVIRONMENT = "hosted_environment"
    BLUEPRINT_READY = "blueprint_ready"
    BLUEPRINT_PROPOSED = "blueprint_proposed"
    IMAGE_INPUT_CORDON = "image_input_cordon"
    """Agentic and environment-bound, but a task whose input is an image: cordoned until the user lifts it."""
    NO_EXECUTOR = "no_executor"


# A pool revision that predates the mode column. A shard pinned to one of these still runs per source, so
# its mixed-source rows are recorded for discard rather than rerun under the wrong mode.
LEGACY_POOL_REVISIONS = frozenset({"bb4ae0f9bcde881d11ac92a4c9671865e167a272031eeb7b60291e605c595fa8"})

HELD_BASES = frozenset({ModeBasis.BLUEPRINT_PROPOSED, ModeBasis.HOSTED_ENVIRONMENT, ModeBasis.IMAGE_INPUT_CORDON})


def is_held_row(row: Mapping[str, Any]) -> bool:
    """True when the row is agentic but cannot run yet: its environment is to be built or still unbound."""
    if row.get(MODE_COLUMN) != TaskMode.AGENTIC.value:
        return False
    basis = row.get(MODE_BASIS_COLUMN)
    if basis is None:
        raise ValueError(f"pool row {row.get(POOL_TASK_KEY)} records an agentic mode without {MODE_BASIS_COLUMN}")
    return basis in HELD_BASES


def task_mode_of_row(row: Mapping[str, Any], *, pool_revision: str) -> TaskMode | None:
    """The row's recorded mode, or None for a shard on a pool revision that predates the mode column."""
    key = row.get(POOL_TASK_KEY)
    recorded = row.get(MODE_COLUMN)
    if recorded is None:
        if pool_revision not in LEGACY_POOL_REVISIONS:
            raise ValueError(
                f"pool row {key} has no {MODE_COLUMN} and pool revision {pool_revision} is not a frozen legacy revision"
            )
        return None
    try:
        return TaskMode(recorded)
    except ValueError as error:
        raise ValueError(f"pool row {key} records mode {recorded!r}, which is not a task mode") from error


def require_task_mode(row: Mapping[str, Any], *, mode: TaskMode, pool_revision: str) -> TaskMode | None:
    """Check that one pool row runs the way its shard says, returning the row's mode.

    A row from a legacy pool revision returns None: the shard runs per source, and the manifest marks those
    shards for discard instead of pretending they were classified per task.
    """
    recorded = task_mode_of_row(row, pool_revision=pool_revision)
    if recorded is None:
        return None
    if recorded is not mode:
        raise ValueError(f"pool row {row.get(POOL_TASK_KEY)} is {recorded} but its shard runs as {mode}")
    if mode is TaskMode.AGENTIC and is_held_row(row):
        raise ValueError(f"pool row {row.get(POOL_TASK_KEY)} is held until its environment exists")
    return recorded
