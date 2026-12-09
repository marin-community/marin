#!/bin/bash
# Cancel this user's live AgenticBPB jobs whose name matches a regex, e.g. cancel_jobs.sh 'bpb-ab-|bpb-pv-'.
# Usage: cancel_jobs.sh <name regex>
cd "$(dirname "$0")/.." || exit 1
uv run iris --cluster=marin job list --prefix /david.lundgren@openathena.ai/bpb --limit 500 2>/dev/null \
  | awk '$2 == "running" || $2 == "pending" {print $1}' | grep -E "$1" | while read -r job; do
  uv run iris --cluster=marin job cancel "$job" >/dev/null 2>&1 &
done
wait
uv run iris --cluster=marin job list --prefix /david.lundgren@openathena.ai/bpb --limit 500 2>/dev/null \
  | awk '$2 == "running" || $2 == "pending" {print $1, $2}'
