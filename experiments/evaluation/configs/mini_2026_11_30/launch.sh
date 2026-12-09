#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# Run the marin-2026-11-30 mini on one model, on two servers:
#   launch.sh PRIORITY (--model KEY | --model-config FILE) [--chat-lanes N] [launch options, such as --dry-run]
set -euo pipefail

if (($# < 3)); then
    echo "usage: $0 PRIORITY (--model KEY | --model-config FILE) [--chat-lanes N] [launch options]" >&2
    exit 2
fi
priority=$1
shift
# Chat evaluations run this many at a time: each keeps up to 64 requests in flight, and a single-machine server's
# request queue holds 256.
chat_lanes=4
options=()
while (($#)); do
    case $1 in
    --chat-lanes)
        chat_lanes=$2
        shift 2
        ;;
    --evals | --evals=*)
        echo "$0 runs the whole mini; to run some of its evaluations, launch chat.yaml or agent.yaml directly" >&2
        exit 2
        ;;
    *)
        options+=("$1")
        shift
        ;;
    esac
done
here=$(dirname "$0")
# Every agent evaluation runs at once: each is small, so its slowest episode sets its length.
agent_lanes=$(uv run python -c 'import sys, yaml; print(len(yaml.safe_load(open(sys.argv[1]))["evaluations"]))' "$here/agent.yaml")

launch() {
    uv run python -m experiments.evaluation.cli launch --evaluation-config "$here/chat.yaml" --max-concurrent "$chat_lanes" \
        --version marin-2026-11-30-mini --priority "$priority" --no-wait "$@"
    uv run python -m experiments.evaluation.cli launch --evaluation-config "$here/agent.yaml" --max-concurrent "$agent_lanes" \
        --version marin-2026-11-30-mini --priority "$priority" --no-wait "$@"
}

if [[ " ${options[*]} " == *" --dry-run "* ]]; then
    launch "${options[@]}"
else
    # Check both servers before submitting either, so that a failure leaves no server running.
    launch --dry-run "${options[@]}" >/dev/null
    launch "${options[@]}"
fi
