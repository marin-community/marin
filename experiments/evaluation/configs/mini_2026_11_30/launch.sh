#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# Run the marin-2026-11-30 mini on one model, on two servers:
#   launch.sh PRIORITY (--model KEY | --model-config FILE) [launch options, such as --dry-run or --limit 2]
set -euo pipefail

if (($# < 3)); then
    echo "usage: $0 PRIORITY (--model KEY | --model-config FILE) [launch options]" >&2
    exit 2
fi
priority=$1
shift
for argument in "$@"; do
    if [[ $argument == --evals || $argument == --evals=* ]]; then
        echo "$0 runs the whole mini; to run some of its evaluations, launch chat.yaml or agent.yaml directly" >&2
        exit 2
    fi
done
here=$(dirname "$0")

launch() {
    # Every evaluation of a server runs at once: each is small, so its slowest reply or episode sets its length.
    for document in "$here/chat.yaml" "$here/agent.yaml"; do
        count=$(uv run python -c 'import sys, yaml; print(len(yaml.safe_load(open(sys.argv[1]))["evaluations"]))' "$document")
        uv run python -m experiments.evaluation.cli launch --evaluation-config "$document" --max-concurrent "$count" \
            --version marin-2026-11-30-mini --priority "$priority" --no-wait "$@"
    done
}

if [[ " $* " == *" --dry-run "* ]]; then
    launch "$@"
else
    # Check both servers before submitting either, so that a failure leaves no server running.
    launch --dry-run "$@" >/dev/null
    launch "$@"
fi
