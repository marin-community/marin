#!/bin/bash
# Fetch every CSV the seed analysis needs into one local directory. Usage: fetch.sh <local dir>
D=$1
B=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws
mkdir -p "$D"
env=/Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh
get() {  # prefix grep-pattern
  for f in $(bash $env uv run python -m rigging.fsutil.cli ls "$1/" 2>/dev/null | grep -E "$2"); do
    bash $env uv run python -m rigging.fsutil.cli cp "$1/$f" "$D/$f" >/dev/null 2>&1
  done
}
get $B/mix25-sft-olympiadbench '^mix25_sft_d[0-9]+(\.fill)?\.csv$'
get $B/sft-seeds-olympiadbench '^(mix25_sft_d[0-9]+_seed[0-9]|contam2_d[0-9]+_[a-z0-9]+)(\.fill)?\.csv$'
get $B/contam-olympiadbench '^contam_d[0-9]+_[a-z0-9]+(\.fill)?\.csv$'
ls "$D" | wc -l
