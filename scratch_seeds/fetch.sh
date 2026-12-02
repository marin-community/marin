#!/bin/bash
# Fetch every CSV the seed/GSM8K analysis needs into one local directory (gsm8k/ subdir for GSM8K).
# Usage: fetch.sh <local dir>   Run from this worktree root.
D=$1
B=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws
mkdir -p "$D/gsm8k"
env=/Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh
get() {  # prefix grep-pattern dest
  for f in $(bash $env uv run python -m rigging.fsutil.cli ls "$1/" 2>/dev/null | grep -E "$2"); do
    bash $env uv run python -m rigging.fsutil.cli cp "$1/$f" "$3/$f" >/dev/null 2>&1
  done
}
get $B/mix25-sft-olympiadbench '^mix25_sft_d[0-9]+(\.fill)?\.csv$' "$D"
get $B/sft-seeds-olympiadbench '\.csv$' "$D"
get $B/contam-olympiadbench '^contam_d[0-9]+_[a-z0-9]+(\.fill)?\.csv$' "$D"
get $B/contam-gsm8k '\.csv$' "$D/gsm8k"
ls "$D" "$D/gsm8k" | wc -l
