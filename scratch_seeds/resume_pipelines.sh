#!/bin/bash
# (Re)start the auto pipelines for every seed replicate without relaunching training; each pipeline skips stages
# whose jobs already exist. Run from this worktree root.
S=/Users/dml/.claude/jobs/d6afba72/tmp/seeds
B=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws
mkdir -p $S/logs
for size in d1024 d768 d512; do
  for seed in 1 2; do
    nohup bash scratch_seeds/seed_pipeline.sh "seed-$size-s$seed" "$size" "mix25_sft_${size}_seed$seed" \
      "$B/mix25-sft-olympiadbench/mix25_sft_$size" >> "$S/logs/pipeline_seed-$size-s$seed.log" 2>&1 &
  done
  for arm in num25 num50 num75 num100 tot1x tot4x tot poison16x; do
    nohup bash scratch_seeds/seed_pipeline.sh "seed2-contam-$size-$arm" "$size" "contam2_${size}_$arm" \
      "$B/contam-olympiadbench/contam_${size}_$arm" >> "$S/logs/pipeline_seed2-contam-$size-$arm.log" 2>&1 &
  done
done
echo "30 pipelines started"
