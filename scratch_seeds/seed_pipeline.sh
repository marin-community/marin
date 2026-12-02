#!/bin/bash
# One seed replicate from training to its hinted-OlympiadBench comparison against the original clean SFT:
# wait for the coordinator, export the final checkpoint on CPU, run eval_pipeline2.sh (8 replicas, completion
# matrix + chat H=0, fill-in passes). Usage: seed_pipeline.sh <size> <seed>
size=$1 seed=$2
L=/Users/dml/.claude/jobs/d6afba72/tmp
B=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws
case $size in d512) step=5360;; d768) step=15574;; d1024) step=41666;; esac
case $size in d512|d768) res="16 64g 100g";; d1024) res="32 128g 200g";; esac
run=seed-$size-s$seed
J=/dml/$run-coord
while true; do
  s=$(bash $L/lce25/job_state.sh "$J")
  case "$s" in succeeded) break;; failed|killed) echo "SFT $run: $s"; exit 1;; esac
  sleep 120
done
echo "SFT $run: succeeded"
bash $L/lce25/export.sh "$run" "s3://marin-us-east-08a/marin/grug/$run/2026.12.02" "$step" $res 2>&1 | tail -2
bash $L/lce25/eval_pipeline2.sh "$run" "$step" "$L/lce25/sft_tok" "$run-olymp" "mix25_sft_${size}_seed${seed}" \
  "$B/sft-seeds-olympiadbench" "$B/mix25-sft-olympiadbench/mix25_sft_$size" chat
