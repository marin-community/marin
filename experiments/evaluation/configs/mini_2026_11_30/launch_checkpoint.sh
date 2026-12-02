#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# Run the marin-2026-11-30 mini on a Mochi checkpoint, on two servers:
#   launch_checkpoint.sh CHECKPOINT NAME PRIORITY [launch options, such as --dry-run or --limit 2]
set -euo pipefail

if (($# < 3)); then
    echo "usage: $0 CHECKPOINT NAME PRIORITY [launch options, such as --dry-run or --limit 2]" >&2
    exit 2
fi
checkpoint=$1 name=$2 priority=$3
shift 3
here=$(dirname "$0")
# Every evaluation of a server runs at once: each is small, so its slowest reply or episode sets its length.
for document in "$here/chat.yaml" "$here/agent.yaml"; do
    count=$(uv run python -c 'import sys, yaml; print(len(yaml.safe_load(open(sys.argv[1]))["evaluations"]))' "$document")
    uv run python -m experiments.evaluation.cli launch \
        --model mochi-sft-step400407 --checkpoint "$checkpoint" --name "$name" \
        --evaluation-config "$document" --max-concurrent "$count" \
        --version marin-2026-11-30-mini --priority "$priority" --no-wait "$@"
done
