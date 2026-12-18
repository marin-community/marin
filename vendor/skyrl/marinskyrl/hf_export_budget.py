# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Memory budgets shared by the native CPU converter and its launcher."""

DEFAULT_READ_HOST_BUDGET_BYTES = 96 * 1024**3
DEFAULT_EXPORT_HOST_BUDGET_BYTES = 32 * 1024**3

# Committed Mochi learner checkpoints can store a whole expert bank in one chunk.
MOCHI_LEARNER_READ_HOST_BUDGET_BYTES = 384 * 1024**3
MOCHI_LEARNER_EXPORT_MEMORY_BYTES = (
    MOCHI_LEARNER_READ_HOST_BUDGET_BYTES + DEFAULT_EXPORT_HOST_BUDGET_BYTES + 32 * 1024**3
)
