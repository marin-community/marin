#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# Launch marin-2026-11-30-mini on a Mochi checkpoint: launch_checkpoint.sh CHECKPOINT NAME PRIORITY [launch options]
set -euo pipefail

if (($# < 3)); then
    echo "usage: $0 CHECKPOINT NAME PRIORITY [launch options, such as --dry-run or --limit 2]" >&2
    exit 2
fi
checkpoint=$1 name=$2 priority=$3
shift 3
exec uv run python -m experiments.evaluation.policy.cli launch --policy marin-2026-11-30-mini \
    --checkpoint "$checkpoint" --serve-like mochi-sft-step400407 --name "$name" --priority "$priority" "$@"
