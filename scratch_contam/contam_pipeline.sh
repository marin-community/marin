#!/bin/bash
# One contaminated SFT from training to its hinted-OlympiadBench comparison: wait for the SFT coordinator, export
# the final checkpoint on CPU, then run eval_pipeline2.sh (8 replicas, completion matrix + chat H=0, fill-in passes)
# against the uncontaminated SFT of the same rung. Run from the dml/contam-hinted worktree root.
# Usage: contam_pipeline.sh <size> <arm>
size=$1 arm=$2
L=/Users/dml/.claude/jobs/d6afba72/tmp
B=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws
case $size in d512) step=5360;; d768) step=15574;; esac
run=contam-$size-$arm
J=/dml/$run-coord
while [ -z "${SKIP_WAIT:-}" ]; do
  s=$(bash $L/lce25/job_state.sh "$J")
  case "$s" in succeeded) break;; failed|killed) echo "SFT $run: $s"; exit 1;; esac
  sleep 120
done
echo "SFT $run: succeeded"
bash $L/lce25/export.sh "$run" "s3://marin-us-east-08a/marin/grug/$run/2026.12.02" "$step" 16 64g 100g 2>&1 | tail -2
label=contam_${size}_${arm}
bash $L/lce25/eval_pipeline2.sh "$run" "$step" "$L/lce25/sft_tok" "$run-olymp" "$label" \
  "$B/contam-olympiadbench" "$B/mix25-sft-olympiadbench/mix25_sft_$size" chat
