#!/bin/bash
# Launch one contaminated ladder SFT on Reno at production priority (1 node), from the rung's 65K checkpoint.
# Usage: launch_contam.sh <size> <arm> <jax-port>   arm = tot | tot1x | tot4x | poison16x | num25 | num50 | num75 | num100
# Run from the dml/contam-hinted worktree root; credentials come from lce_env.sh.
set -euo pipefail
size=$1 arm=$2 port=$3
case $size in
  d512) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267 ;;
  d768) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303 ;;
  d1024) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1024-ctx65k/2026.12.01/checkpoints/step-40941 ;;
  d1536) init=${D1536_INIT:?set D1536_INIT to the 65K phase final checkpoint} ;;
  *) echo "unknown size $size"; exit 1 ;;
esac
case $arm in
  tot) extra=(--leak-url s3://marin-us-east-08a/marin/experiments/hinted-scaling-laws/contam/leak-olympiadbench-v1/leak16.jsonl --leak-tokens 5669264) ;;
  # One copy packs into 6 sequences of 65,536 tokens; weighting by 6 full sequences reads each document once.
  tot1x) extra=(--leak-url s3://marin-us-east-08a/marin/experiments/hinted-scaling-laws/contam/leak-olympiadbench-v1/leak1.jsonl --leak-tokens 393216) ;;
  tot4x) extra=(--leak-url s3://marin-us-east-08a/marin/experiments/hinted-scaling-laws/contam/leak-olympiadbench-v1/leak4.jsonl --leak-tokens 1417316) ;;
  poison16x) extra=(--leak-url s3://marin-us-east-08a/marin/experiments/hinted-scaling-laws/contam/leak-olympiadbench-v1/poison16.jsonl --leak-tokens 5678016) ;;
  num*) p=$(python3 -c "print(int('${arm#num}') / 100)"); extra=(--number-corruption "$p") ;;
  *) echo "unknown arm $arm"; exit 1 ;;
esac
# The layouts the clean SFTs trained on: 1 node for d512/d768; 4 nodes with context axis 4 for d1024/d1536.
case $size in d512|d768) layout=(--nodes 1) ;; *) layout=(--nodes 4 --context-axis-size 4) ;; esac
run_id="contam-${size}-${arm}"
uv run iris --cluster=marin job run --no-wait \
  --target-cluster cw-rno2a \
  --priority production \
  --cpu 1 --memory 3g \
  --max-retries 3 \
  --job-name "${run_id}-coord" \
  -e WANDB_API_KEY "$WANDB_API_KEY" \
  -e IRIS_PORT_JAX "$port" \
  -- python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft \
    --run-id "$run_id" --size "$size" --initialize-from-checkpoint "$init" "${layout[@]}" "${extra[@]}" \
    --version 2026.12.02 --run
