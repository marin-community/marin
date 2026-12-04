#!/bin/bash
# Submit the in-cluster chat-endpoint sampler (Reno, production) against /serve/nap-api-<key>.
# Usage: sample_api.sh <key> <template kwargs JSON> <out> [tag] [extra sampler args...]
cd /Users/dml/src/marin/marin/.claude/worktrees/agent-acb1f3fc3a747c837 || exit 1
key=$1 kwargs=$2 out=$3 tag=${4:-}
shift 4 2>/dev/null || shift $#
REQ=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/next-action-probe/inputs/subset20k/requests_messages_subset.json.gz
url=$(uv run iris --cluster marin endpoints list "/serve/nap-api-$key" 2>/dev/null | awk -v e="/serve/nap-api-$key" '$1 == e {print $4}')
[ -z "$url" ] && { echo "$key: endpoint not registered"; exit 1; }
bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh bash -c '
uv run iris --cluster=marin job run --no-wait --target-cluster cw-rno2a --priority production \
  --cpu 4 --memory 16GB --enable-extra-resources --job-name "nap-sample-api_$0$5" \
  -e CW_KEY_ID "$CW_KEY_ID" -e CW_KEY_SECRET "$CW_KEY_SECRET" \
  -- python -m scratch_nap.sample_api --label "api_$0" --urls "$1" --requests "$2" --out "$3" --tag "$5" \
     --template-kwargs "$4" $6
' "$key" "$url" "$REQ" "$out" "$kwargs" "$tag" "$*" 2>&1 | grep -v "^I2026\|scopes" | tail -1
