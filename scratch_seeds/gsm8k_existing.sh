#!/bin/bash
# Hinted GSM8K on the clean SFTs and every first-seed contamination model, each as soon as its verified export
# (tokenizer.json present) appears. One background gsm8k_only.sh per model. Run from this worktree root.
L=/Users/dml/.claude/jobs/d6afba72/tmp
S=$L/seeds
E=s3://marin-us-east-08a/marin/exports/grug/hinted-ladder
mkdir -p $S/logs
targets=()
for size in d512 d768 d1024; do
  case $size in d512) step=5360;; d768) step=15574;; d1024) step=41666;; esac
  targets+=("mix25-$size-sft-step$step sft_$size")
  for arm in num25 num50 num75 num100 tot1x tot4x tot poison16x; do
    targets+=("contam-$size-$arm-step$step contam_${size}_$arm")
  done
done
pending=("${targets[@]}")
while [ ${#pending[@]} -gt 0 ]; do
  next=()
  for t in "${pending[@]}"; do
    export_name=${t% *} label=${t#* }
    if bash $L/with_cw_env.sh uv run python -m rigging.fsutil.cli ls "$E/$export_name/hf-bf16/" 2>/dev/null | grep -q "tokenizer.json"; then
      echo "$(date -u +%H:%M) start $label"
      nohup bash scratch_seeds/gsm8k_only.sh "$E/$export_name/hf-bf16/" "gsm8k-${label//_/-}" "$label" 4 \
        > "$S/logs/gsm8k_$label.log" 2>&1 &
    else
      next+=("$t")
    fi
  done
  pending=("${next[@]}")
  [ ${#pending[@]} -gt 0 ] && sleep 300
done
echo "all GSM8K evals started"
wait
echo "all GSM8K evals finished"
