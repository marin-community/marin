#!/bin/bash
# Submit one in-cluster OlympiadBench sampler on Reno (production) across a serve prefix's replicas.
# Usage: sample.sh <serve-prefix> <label> <requests> <out> [tag] [exclude csv ...]
# Run from the dml/snowflake-olympiadbench worktree root (bundles scratch_olymp/).
prefix=$1 label=$2 requests=$3 out=$4 tag=${5:-}
shift 5 2>/dev/null || shift $#
urls=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null \
  | awk -v r="/serve/$prefix-r" 'index($1, r) == 1 {print $4}' | paste -sd, -)
echo "$label: $(tr ',' '\n' <<<"$urls" | grep -c http) replicas"
excl=""
[ $# -gt 0 ] && excl="--exclude $*"
bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh bash -c '
uv run iris --cluster=marin job run --no-wait --target-cluster cw-rno2a --priority production \
  --cpu 8 --memory ${MEM:-32GB} --enable-extra-resources --job-name "snowflake-olymp-sample-$0$4" \
  -e CW_KEY_ID "$CW_KEY_ID" -e CW_KEY_SECRET "$CW_KEY_SECRET" \
  -- python -m scratch_olymp.sample --label "$0" --urls "$1" --requests "$2" --out "$3" --tag "$4" --concurrency 64 $5
' "$label" "$urls" "$requests" "$out" "$tag" "$excl" 2>&1 | grep -v "^I2026\|scopes" | tail -1
