#!/bin/bash
# One replicate SFT from training to its hinted-OlympiadBench evals: wait for the coordinator, export the final
# checkpoint on CPU (unless the export job already exists), then run eval_pipeline.sh (8 replicas).
# Safe to rerun. Run from this worktree root.
# Usage: seed_pipeline.sh <run-id> <size> <label> <olympiadbench reference label>
run=$1 size=$2 label=$3 ref=$4
L=/Users/dml/.claude/jobs/d6afba72/tmp
B=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws
case $size in d512) step=5360;; d768) step=15574;; d1024) step=41666;; esac
case $size in d512|d768) res="16 64g 100g";; d1024) res="32 128g 200g";; esac
J=/dml/$run-coord
while true; do
  s=$(bash $L/lce25/job_state.sh "$J")
  case "$s" in succeeded) break;; failed|killed) echo "SFT $run: $s"; exit 1;; esac
  sleep 120
done
echo "SFT $run: succeeded"
[ -n "$(bash $L/lce25/job_state.sh "/dml/hinted-export-$run")" ] \
  || bash $L/lce25/export.sh "$run" "s3://marin-us-east-08a/marin/grug/$run/2026.12.02" "$step" $res 2>&1 | tail -2
bash scratch_seeds/eval_pipeline.sh "$run" "$step" "$run-ev" "$label" "$B/sft-seeds-olympiadbench" "$ref"
