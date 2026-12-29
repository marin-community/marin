# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sources that remain visible only in aggregate coverage."""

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
