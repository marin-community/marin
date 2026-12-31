# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source and task admission holds for seed rollouts."""

from collections.abc import Iterable
from itertools import chain

SILICONGYM_SOURCE = "silicon-evol/SiliconGym-Data"
SILICONGYM_ATLAS_POOL_REVISION = "1784bc078b8f8e707411934bc3434920f5056e2ec7c36446fda39261913a16ea"
SILICONGYM_TASK_PREFIX = "silicon_evol_silicongym_data:"

AGGREGATE_ONLY_SOURCES = (
    "EnvCommons/EnigmaDecrypt",
    "harness-hub/UltraCyber",
    "LiteFold/RetroEnv-Curated",
    "EnvCommons/BioActive",
    "wanglab/bioreason-pro-rl-reasoning-data",
)

# Atlas exclusions apply to admission while preserving existing rollout artifacts.
ATLAS_EXCLUDED_SOURCES = (
    "Alibaba-NLP/Open-DeepResearch",
    "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL",
    "OpenStellarTeam/Chinese-SimpleQA (fuzzed)",
    "WebUniverse-NSL/WebUniverse-Env (fuzzed)",
    "artillerywu/DeepResearch-9K",
    "cyberagent/AdTEC (fuzzed)",
    "facebook/AdvancedIF (fuzzed)",
    "harness-hub/automation-adapter-envs",
    "ricdomolm/caselawqa-8k",
)

CHAT_ADMISSION_BLOCKED_SOURCES = (
    *AGGREGATE_ONLY_SOURCES,
    *ATLAS_EXCLUDED_SOURCES,
    "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B",
)


def includes_legacy_silicongym_tasks(
    task_ids: Iterable[str], task_keys: Iterable[str], *, pool_revision: str | None = None
) -> bool:
    """Fence positional SiliconGym ids and keys from every unapproved pool."""
    return any(
        key.startswith(SILICONGYM_TASK_PREFIX)
        and (pool_revision != SILICONGYM_ATLAS_POOL_REVISION or key.removeprefix(SILICONGYM_TASK_PREFIX).isdecimal())
        for key in chain(task_ids, task_keys)
    )
