#!/bin/bash
# Submit one in-cluster next-action sampler on Reno (production) across a server prefix's replicas.
# Usage: sample.sh <serve-prefix> <format> <label> <requests> <out> [tag] [extra sampler args...]
cd /Users/dml/src/marin/marin/.claude/worktrees/agent-acb1f3fc3a747c837 || exit 1
prefix=$1 fmt=$2 label=$3 requests=$4 out=$5 tag=${6:-}
shift 6 2>/dev/null || shift $#
urls=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null \
  | awk -v r="/serve/$prefix-r" 'index($1, r) == 1 {print $4}' | paste -sd, -)
echo "$label: $(tr ',' '\n' <<<"$urls" | grep -c http) replicas"
bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh bash -c '
uv run iris --cluster=marin job run --no-wait --target-cluster "$7" --priority "$8" \
  --cpu 4 --memory 16GB --enable-extra-resources --job-name "nap-sample-$1$5" \
  -e CW_KEY_ID "$CW_KEY_ID" -e CW_KEY_SECRET "$CW_KEY_SECRET" \
  -- python -m scratch_nap.sample --format "$0" --label "$1" --urls "$2" --requests "$3" --out "$4" --tag "$5" --concurrency 8 $6
' "$fmt" "$label" "$urls" "$requests" "$out" "$tag" "$*" "${NAP_CLUSTER:-cw-rno2a}" "${NAP_PRIORITY:-production}" 2>&1 | grep -v "^I2026\|scopes" | tail -1
