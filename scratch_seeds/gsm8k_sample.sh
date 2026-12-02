#!/bin/bash
# Submit one in-cluster hinted-GSM8K sampler on Reno (production) across a server prefix's replicas, with the
# Mix25 GSM8K matrix settings (256 problems, 64 rollouts unhinted / 32 hinted, PR #11905 first-hash grading).
# Usage: gsm8k_sample.sh <serve-prefix> <label> [tag] [exclude csv ...]   Run from this worktree root.
prefix=$1 label=$2 tag=${3:-}
shift 3 2>/dev/null || shift $#
OUT=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/contam-gsm8k
urls=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null \
  | awk -v r="/serve/$prefix-r" 'index($1, r) == 1 {print $4}' | paste -sd, -)
echo "$label: $(tr ',' '\n' <<<"$urls" | grep -c http) replicas"
excl=""
[ $# -gt 0 ] && excl="--exclude $*"
bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh bash -c '
uv run iris --cluster=marin job run --no-wait --target-cluster cw-rno2a --priority production \
  --cpu 4 --memory 6GB --job-name "gsm8k-contam-sample-$0$3" \
  -e CW_KEY_ID "$CW_KEY_ID" -e CW_KEY_SECRET "$CW_KEY_SECRET" \
  -- python -m scratch_mix25.sample --label "$0" --urls "$1" --requests scratch_mix25/requests.json.gz \
     --out "$2" --tag "$3" --concurrency 64 $4
' "$label" "$urls" "$OUT" "$tag" "$excl" 2>&1 | grep -v "^I2026\|scopes" | tail -1
