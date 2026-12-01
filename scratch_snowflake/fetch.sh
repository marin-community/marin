#!/bin/bash
# Copy the Snowflake/Snowball result CSVs (not completions) from S3 to results/, then print per-cell accuracy.
# Run from the dml/snowflake-olympiadbench worktree root.
O=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/snowflake-olympiadbench
R=/Users/dml/.claude/jobs/d6afba72/tmp/snowflake/results
mkdir -p "$R"
for f in $(bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run python -m rigging.fsutil.cli ls "$O/" 2>/dev/null | grep -o -E "[a-z0-9_.]+\.csv"); do
  bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run python -m rigging.fsutil.cli cp "$O/$f" "$R/$f" >/dev/null 2>&1
done
python3 scratch_snowflake/summary.py "$R"
