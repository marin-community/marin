#!/bin/bash
# Launch the seed replicates and their auto pipelines, highest priority first: clean seeds 1-2 (all rungs), then
# second seeds of every contamination arm (d1024, d768, d512). Run from this worktree root.
# Usage: launch_all.sh <first-jax-port> [clean|seed2|all]
S=/Users/dml/.claude/jobs/d6afba72/tmp/seeds
mkdir -p $S/logs
B=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws
port=$1 which=${2:-all}
if [ "$which" != seed2 ]; then
  for size in d1024 d768 d512; do
    for seed in 1 2; do
      bash /Users/dml/.claude/jobs/d6afba72/tmp/lce_env.sh bash scratch_seeds/launch_seed.sh "$size" "$seed" "$port" 2>&1 | grep -E "^/dml|rror"
      nohup bash scratch_seeds/seed_pipeline.sh "seed-$size-s$seed" "$size" "mix25_sft_${size}_seed$seed" \
        "$B/mix25-sft-olympiadbench/mix25_sft_$size" > "$S/logs/pipeline_seed-$size-s$seed.log" 2>&1 &
      port=$((port + 1))
    done
  done
fi
if [ "$which" != clean ]; then
  for size in d1024 d768 d512; do
    for arm in num25 num50 num75 num100 tot1x tot4x tot poison16x; do
      bash /Users/dml/.claude/jobs/d6afba72/tmp/lce_env.sh bash scratch_seeds/launch_seed2_contam.sh "$size" "$arm" "$port" 2>&1 | grep -E "^/dml|rror"
      nohup bash scratch_seeds/seed_pipeline.sh "seed2-contam-$size-$arm" "$size" "contam2_${size}_$arm" \
        "$B/contam-olympiadbench/contam_${size}_$arm" > "$S/logs/pipeline_seed2-contam-$size-$arm.log" 2>&1 &
      port=$((port + 1))
    done
  done
fi
