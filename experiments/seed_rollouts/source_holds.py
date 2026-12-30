# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source and task admission holds for seed rollouts."""

from collections.abc import Iterable
from itertools import chain

LEGACY_SILICONGYM_TASK_PREFIX = "silicon_evol_silicongym_data:"

AGGREGATE_ONLY_SOURCES = (
    "EnvCommons/EnigmaDecrypt",
    "harness-hub/UltraCyber",
    "LiteFold/RetroEnv-Curated",
    "EnvCommons/BioActive",
    "wanglab/bioreason-pro-rl-reasoning-data",
)

# Preserve prior SFT rollouts while skipping new work that has no runnable verifier.
CHAT_ADMISSION_BLOCKED_SOURCES = (
    *AGGREGATE_ONLY_SOURCES,
    "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B",
)


def includes_legacy_silicongym_tasks(task_ids: Iterable[str], task_keys: Iterable[str]) -> bool:
    """Identify SiliconGym tasks built from manifest rows with unrelated RTL references."""
    return any(key.startswith(LEGACY_SILICONGYM_TASK_PREFIX) for key in chain(task_ids, task_keys))
