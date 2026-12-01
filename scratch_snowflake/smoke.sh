#!/bin/bash
# Run the greedy smoke test in-cluster against the first registered replica of a serve prefix.
# Usage: smoke.sh <serve-prefix>   (run from the dml/snowflake-olympiadbench worktree root)
prefix=$1
REQ=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-olympiadbench/inputs/requests.json.gz
url=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null | awk -v r="/serve/$prefix-r" 'index($1, r) == 1 {print $4; exit}')
echo "$prefix smoke url: $url"
bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh bash -c '
uv run iris --cluster=marin job run --no-wait --target-cluster cw-rno2a --priority production \
  --cpu 2 --memory 4GB --enable-extra-resources --job-name "snowflake-smoke-$0" \
  -e CW_KEY_ID "$CW_KEY_ID" -e CW_KEY_SECRET "$CW_KEY_SECRET" \
  -- python -m scratch_olymp.smoke --url "$1" --requests "$2"
' "$prefix" "$url" "$REQ" 2>&1 | grep -v "^I2026\|scopes" | tail -1
